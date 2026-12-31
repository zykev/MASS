#!/usr/bin/env python3
"""Offline 2D class-agnostic auto-mask generation using SAM-HQ (`segment_anything_hq`).

Reads full intraoral images from the shared case-level split JSON (train partition
by default), runs `SamAutomaticMaskGenerator`, applies area filtering + IoU NMS
deduplication (mirroring MASS `postprocess_masks.py`), and saves bit-packed binary
mask stacks as compressed `.npz` files (no `h5py` dependency; fork/worker safe).

Supports multi-GPU sharding via `multiprocessing` across `--gpus` or
`CUDA_VISIBLE_DEVICES`, and resumable execution (existing `.npz` files are skipped).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
MAE_UTIL_DIR = REPO_ROOT / "baselines" / "mae" / "util"
if str(MAE_UTIL_DIR) not in sys.path:
    sys.path.insert(0, str(MAE_UTIL_DIR))

from dental_records import (  # noqa: E402
    full_image_path,
    load_annotation,
    load_split,
    make_sample_key,
    resolve_compatible_path,
    split_annotation_paths,
)


def _load_full_records(data_root: str, split_json: str, partition: str, max_images: int = 0) -> List[Dict]:
    """Load full-image records from `split_json` (slicing before JSON I/O when `max_images > 0`)."""
    split_data = dict(load_split(split_json))
    resolved_root = str(resolve_compatible_path(Path(data_root)).resolve())
    if not split_data.get("data_root"):
        split_data["data_root"] = resolved_root

    ann_paths = split_annotation_paths(split_data, partition)
    if max_images > 0:
        ann_paths = ann_paths[:max_images]

    records: List[Dict] = []
    for raw_p in ann_paths:
        jp = Path(raw_p)
        if not jp.is_absolute():
            jp = Path(resolved_root) / jp
        jp = resolve_compatible_path(jp)
        ann = load_annotation(jp)
        case_id = str(ann.get("case_id") or jp.parent.name)
        view = str(ann.get("view") or jp.stem)
        records.append({
            "case_id": case_id,
            "view": view,
            "crop_type": "full",
            "label": view,
            "sample_key": make_sample_key(case_id, view, "full", view),
            "source_image_path": str(full_image_path(jp, ann)),
            "annotation_path": str(jp),
            "partition": partition,
        })
    return records


def _default_sam_checkpoint() -> Tuple[str, str]:
    """Locate an official SAM-HQ checkpoint on disk (must support point-grid AMG)."""
    candidates = [
        ("vit_b", REPO_ROOT / ".checkpoints" / "intraoral" / "sam_hq_vit_b.pth"),
        ("vit_l", REPO_ROOT / ".checkpoints" / "intraoral" / "sam_hq_vit_l.pth"),
        ("vit_h", REPO_ROOT / ".checkpoints" / "intraoral" / "sam_hq_vit_h.pth"),
        ("vit_tiny", REPO_ROOT / ".checkpoints" / "intraoral" / "sam_hq_vit_tiny.pth"),
    ]
    for model_type, path in candidates:
        resolved = resolve_compatible_path(path)
        if resolved.exists():
            return model_type, str(resolved)
    return "vit_b", str(REPO_ROOT / ".checkpoints" / "intraoral" / "sam_hq_vit_b.pth")


def _mask_rel_path(sample_key: str) -> str:
    digest = hashlib.sha1(sample_key.encode("utf-8")).hexdigest()
    return f"masks/{digest[:2]}/{digest}.npz"


def _resize_longest(img_rgb: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    longest = max(h, w)
    if max_side <= 0 or longest <= max_side:
        return img_rgb
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _nms_and_filter_masks(
    raw_anns: List[Dict],
    target_hw: Tuple[int, int],
    min_area_ratio: float,
    max_area_ratio: float,
    nms_iou_thresh: float,
    max_masks: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Filter masks by area ratio, resize to `target_hw`, and deduplicate via IoU NMS."""
    th, tw = target_hw
    total_px = float(th * tw)

    scored = []
    fallback = []
    for ann in raw_anns:
        seg = ann["segmentation"]
        if seg.dtype != np.bool_:
            seg = seg > 0
        if seg.shape != (th, tw):
            seg_u8 = cv2.resize(seg.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST)
            seg = seg_u8 > 0
        area = int(seg.sum())
        if area <= 0:
            continue
        score = float(ann.get("predicted_iou", 0.5)) * float(ann.get("stability_score", 0.5))
        ratio = area / total_px
        fallback.append((score, area, seg))
        if min_area_ratio <= ratio <= max_area_ratio:
            scored.append((score, area, seg))

    pool = scored if scored else fallback
    if not pool:
        # Extreme fallback: single all-ones mask so the sample remains valid
        return np.ones((1, th, tw), dtype=np.uint8), np.array([th * tw], dtype=np.int32)

    pool.sort(key=lambda item: item[0], reverse=True)

    kept_masks: List[np.ndarray] = []
    kept_areas: List[int] = []
    kept_flat: List[np.ndarray] = []

    for _, area, seg in pool:
        flat = seg.reshape(-1)
        duplicate = False
        for prev_flat, prev_area in zip(kept_flat, kept_areas):
            inter = int(np.logical_and(flat, prev_flat).sum())
            if inter == 0:
                continue
            union = area + prev_area - inter
            if union > 0 and (inter / float(union)) >= nms_iou_thresh:
                duplicate = True
                break
        if duplicate:
            continue
        kept_masks.append(seg.astype(np.uint8))
        kept_areas.append(area)
        kept_flat.append(flat)
        if len(kept_masks) >= max_masks:
            break

    return np.stack(kept_masks, axis=0), np.asarray(kept_areas, dtype=np.int32)


def pack_masks(masks: np.ndarray) -> np.ndarray:
    """Bit-pack binary masks [M, H, W] -> uint8 [M, ceil(H*W/8)]."""
    m = masks.shape[0]
    return np.packbits(masks.reshape(m, -1), axis=1)


def unpack_masks(packed: np.ndarray, shape: Tuple[int, int, int]) -> np.ndarray:
    """Unpack bit-packed masks -> uint8 [M, H, W]."""
    m, h, w = int(shape[0]), int(shape[1]), int(shape[2])
    bits = np.unpackbits(packed, axis=1)[:, : h * w]
    return bits.reshape(m, h, w)


def _save_vis(img_rgb: np.ndarray, masks: np.ndarray, out_path: Path) -> None:
    """Save an alpha-blended overlay of all masks for quick visual QA."""
    th, tw = masks.shape[1], masks.shape[2]
    vis = cv2.resize(img_rgb, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    rng = np.random.RandomState(42)
    order = np.argsort(masks.reshape(masks.shape[0], -1).sum(axis=1))[::-1]
    overlay = vis.copy()
    for idx in order:
        color = rng.randint(40, 255, size=3).astype(np.float32)
        m = masks[idx] > 0
        overlay[m] = overlay[m] * 0.55 + color * 0.45
    canvas = np.concatenate([vis, overlay], axis=1).clip(0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)


def _worker(
    rank: int,
    gpu_id: int,
    records: List[Dict],
    args: argparse.Namespace,
    out_dir: Path,
) -> List[Dict]:
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    from segment_anything_hq import SamAutomaticMaskGenerator, sam_model_registry

    sam = sam_model_registry[args.sam_model_type](checkpoint=args.sam_checkpoint)
    sam.to(device=device)
    sam.eval()

    generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=args.points_per_side,
        points_per_batch=args.points_per_batch,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        box_nms_thresh=args.box_nms_thresh,
        crop_n_layers=args.crop_n_layers,
        crop_nms_thresh=args.crop_nms_thresh,
        min_mask_region_area=args.min_mask_region_area,
        output_mode="binary_mask",
    )

    manifest_entries: List[Dict] = []
    t0 = time.time()
    skipped = 0
    processed = 0

    for idx, rec in enumerate(records):
        sample_key = rec["sample_key"]
        src_path = resolve_compatible_path(Path(rec["source_image_path"]))
        rel_mask = _mask_rel_path(sample_key)
        mask_file = out_dir / rel_mask

        if mask_file.exists() and not args.overwrite:
            try:
                with np.load(mask_file) as data:
                    shape = tuple(int(v) for v in data["shape"])
                    orig_size = tuple(int(v) for v in data["orig_size"])
                if shape[0] > 0:
                    manifest_entries.append({
                        "sample_key": sample_key,
                        "case_id": rec["case_id"],
                        "view": rec["view"],
                        "partition": rec["partition"],
                        "source_image_path": str(src_path),
                        "mask_rel_path": rel_mask,
                        "num_masks": shape[0],
                        "orig_size": list(orig_size),
                        "mask_size": [shape[1], shape[2]],
                    })
                    skipped += 1
                    continue
            except Exception:
                pass

        with Image.open(src_path) as pil_img:
            img_rgb = np.array(pil_img.convert("RGB"))
        orig_h, orig_w = img_rgb.shape[:2]

        sam_img = _resize_longest(img_rgb, args.sam_img_size)
        store_img = _resize_longest(img_rgb, args.mask_max_side)
        store_h, store_w = store_img.shape[:2]

        with torch.no_grad():
            raw_anns = generator.generate(sam_img)

        masks, areas = _nms_and_filter_masks(
            raw_anns=raw_anns,
            target_hw=(store_h, store_w),
            min_area_ratio=args.min_area_ratio,
            max_area_ratio=args.max_area_ratio,
            nms_iou_thresh=args.nms_iou_thresh,
            max_masks=args.max_masks,
        )

        mask_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = mask_file.with_name(mask_file.stem + f".tmp.{os.getpid()}.npz")
        np.savez_compressed(
            tmp_file,
            packed=pack_masks(masks),
            shape=np.asarray(masks.shape, dtype=np.int32),
            areas=areas,
            orig_size=np.asarray([orig_w, orig_h], dtype=np.int32),
        )
        os.replace(tmp_file, mask_file)

        if rank == 0 and processed < args.num_vis:
            vis_name = f"{processed:03d}_{rec['case_id']}_{rec['view']}_m{masks.shape[0]}.png"
            _save_vis(store_img, masks, out_dir / "vis" / vis_name)

        manifest_entries.append({
            "sample_key": sample_key,
            "case_id": rec["case_id"],
            "view": rec["view"],
            "partition": rec["partition"],
            "source_image_path": str(src_path),
            "mask_rel_path": rel_mask,
            "num_masks": int(masks.shape[0]),
            "orig_size": [orig_w, orig_h],
            "mask_size": [store_h, store_w],
        })
        processed += 1

        if (idx + 1) % 50 == 0 or (idx + 1) == len(records):
            elapsed = time.time() - t0
            rate = processed / max(elapsed, 1e-6)
            print(
                f"[gpu {gpu_id} | rank {rank}] {idx + 1}/{len(records)} "
                f"(new={processed}, skip={skipped}, {rate:.2f} img/s, "
                f"last_masks={masks.shape[0]})",
                flush=True,
            )

    return manifest_entries


def _worker_star(payload):
    rank, gpu_id, records, args, out_dir, shard_path = payload
    entries = _worker(rank, gpu_id, records, args, out_dir)
    with open(shard_path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    default_type, default_ckpt = _default_sam_checkpoint()
    p = argparse.ArgumentParser(description="Generate 2D SAM-HQ auto-masks for MASS pretraining")
    p.add_argument("--data_root", type=str, default=str(REPO_ROOT / ".datasets" / "intraoral"))
    p.add_argument(
        "--split_json",
        type=str,
        default=str(REPO_ROOT / ".datasets" / "intraoral" / "train_test_seed0_test0p2_own_aidc_metadent.json"),
    )
    p.add_argument("--partition", type=str, default="train", choices=["train", "test"])
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--sam_model_type", type=str, default=default_type, choices=["vit_tiny", "vit_b", "vit_l", "vit_h"])
    p.add_argument("--sam_checkpoint", type=str, default=default_ckpt)

    # SAM-HQ AutomaticMaskGenerator parameters
    p.add_argument("--sam_img_size", type=int, default=1024, help="Longest side fed into SAM-HQ")
    p.add_argument("--mask_max_side", type=int, default=640, help="Longest side for stored binary masks")
    p.add_argument("--points_per_side", type=int, default=32)
    p.add_argument("--points_per_batch", type=int, default=32)
    p.add_argument("--pred_iou_thresh", type=float, default=0.70)
    p.add_argument("--stability_score_thresh", type=float, default=0.80)
    p.add_argument("--box_nms_thresh", type=float, default=0.70)
    p.add_argument("--crop_n_layers", type=int, default=0)
    p.add_argument("--crop_nms_thresh", type=float, default=0.70)
    p.add_argument("--min_mask_region_area", type=int, default=100)

    # Post-processing / NMS
    p.add_argument("--min_area_ratio", type=float, default=0.002)
    p.add_argument("--max_area_ratio", type=float, default=0.85)
    p.add_argument("--nms_iou_thresh", type=float, default=0.80)
    p.add_argument("--max_masks", type=int, default=48)

    # Execution
    p.add_argument("--gpus", type=str, default="", help="Comma-separated GPU IDs (default: all visible CUDA GPUs)")
    p.add_argument("--max_images", type=int, default=0, help="If >0, process only the first N images (for smoke/QA)")
    p.add_argument("--num_vis", type=int, default=12, help="Number of visual QA overlays to save")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sam_ckpt = resolve_compatible_path(Path(args.sam_checkpoint))
    if not sam_ckpt.exists():
        raise FileNotFoundError(f"SAM-HQ checkpoint not found: {sam_ckpt}")
    args.sam_checkpoint = str(sam_ckpt)

    records = _load_full_records(
        data_root=args.data_root,
        split_json=args.split_json,
        partition=args.partition,
        max_images=args.max_images,
    )

    if args.gpus.strip():
        gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    else:
        n_gpu = torch.cuda.device_count()
        if n_gpu == 0:
            raise RuntimeError("No CUDA GPUs visible for SAM-HQ mask generation")
        gpu_ids = list(range(n_gpu))

    split_path = resolve_compatible_path(Path(args.split_json))
    split_sha256 = hashlib.sha256(split_path.read_bytes()).hexdigest()

    print(
        f"[generate_samhq_masks] images={len(records)} partition={args.partition} "
        f"model={args.sam_model_type} ckpt={args.sam_checkpoint} gpus={gpu_ids}",
        flush=True,
    )

    t_start = time.time()
    if len(gpu_ids) == 1:
        entries = _worker(0, gpu_ids[0], records, args, out_dir)
    else:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        shards = [records[i :: len(gpu_ids)] for i in range(len(gpu_ids))]
        shard_paths = [out_dir / f".manifest_shard_{i}.jsonl" for i in range(len(gpu_ids))]
        payloads = [
            (i, gpu_ids[i], shards[i], args, out_dir, shard_paths[i])
            for i in range(len(gpu_ids))
            if shards[i]
        ]
        with ctx.Pool(processes=len(payloads)) as pool:
            pool.map(_worker_star, payloads)
        entries = []
        for sp in shard_paths:
            if sp.exists():
                with open(sp, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            entries.append(json.loads(line))
                sp.unlink()

    # Preserve original record order in manifest
    by_key = {e["sample_key"]: e for e in entries}
    ordered = [by_key[r["sample_key"]] for r in records if r["sample_key"] in by_key]

    manifest_path = out_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for e in ordered:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    mask_counts = [e["num_masks"] for e in ordered]
    meta = {
        "split_json": str(split_path),
        "split_sha256": split_sha256,
        "partition": args.partition,
        "num_images": len(ordered),
        "sam_model_type": args.sam_model_type,
        "sam_checkpoint": args.sam_checkpoint,
        "sam_img_size": args.sam_img_size,
        "mask_max_side": args.mask_max_side,
        "points_per_side": args.points_per_side,
        "pred_iou_thresh": args.pred_iou_thresh,
        "stability_score_thresh": args.stability_score_thresh,
        "min_area_ratio": args.min_area_ratio,
        "max_area_ratio": args.max_area_ratio,
        "nms_iou_thresh": args.nms_iou_thresh,
        "max_masks": args.max_masks,
        "mean_masks_per_image": float(np.mean(mask_counts)) if mask_counts else 0.0,
        "min_masks_per_image": int(np.min(mask_counts)) if mask_counts else 0,
        "max_masks_per_image": int(np.max(mask_counts)) if mask_counts else 0,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"[generate_samhq_masks] DONE {len(ordered)} images in {meta['elapsed_sec']:.1f}s "
        f"(masks/img: mean={meta['mean_masks_per_image']:.1f}, "
        f"min={meta['min_masks_per_image']}, max={meta['max_masks_per_image']}). "
        f"Manifest: {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
