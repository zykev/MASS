"""2D Mask-Guided Self-Supervised Dataset for intraoral MASS pretraining.

Reads full intraoral images + offline SAM-HQ bit-packed binary mask stacks
produced by `preprocessing_2d/generate_samhq_masks.py`, builds two overlapping
448x448 views (weakly augmented reference + strongly augmented target), and
returns `(tgt_img, tgt_mask, ref_img, ref_mask, valid_mask)`.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
MAE_UTIL_DIR = REPO_ROOT / "baselines" / "mae" / "util"
if str(MAE_UTIL_DIR) not in sys.path:
    sys.path.insert(0, str(MAE_UTIL_DIR))

from dental_records import resolve_compatible_path  # noqa: E402
from preprocessing_2d.generate_samhq_masks import unpack_masks  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _letterbox_img_and_masks(
    img: np.ndarray, masks: np.ndarray, target_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aspect-preserving resize + center zero-pad onto `(target_size, target_size)`."""
    h, w = img.shape[:2]
    scale = target_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    img_r = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2

    canvas_img = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    canvas_img[top : top + new_h, left : left + new_w] = img_r

    k = masks.shape[0]
    canvas_masks = np.zeros((k, target_size, target_size), dtype=np.uint8)
    for i in range(k):
        if masks[i].any():
            m_r = cv2.resize(masks[i], (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            canvas_masks[i, top : top + new_h, left : left + new_w] = m_r

    content_mask = np.zeros((target_size, target_size), dtype=np.uint8)
    content_mask[top : top + new_h, left : left + new_w] = 1
    return canvas_img, canvas_masks, content_mask


def _resize_shortest_img_and_masks(
    img: np.ndarray, masks: np.ndarray, min_side: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aspect-preserving resize so shortest side equals `min_side`."""
    h, w = img.shape[:2]
    scale = min_side / float(min(h, w))
    new_w = max(min_side, int(round(w * scale)))
    new_h = max(min_side, int(round(h * scale)))

    img_r = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    k = masks.shape[0]
    masks_r = np.zeros((k, new_h, new_w), dtype=np.uint8)
    for i in range(k):
        if masks[i].any():
            masks_r[i] = cv2.resize(masks[i], (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    content_mask = np.ones((new_h, new_w), dtype=np.uint8)
    return img_r, masks_r, content_mask


def _two_overlapping_crops_2d(
    img: np.ndarray,
    masks: np.ndarray,
    crop_h: int,
    crop_w: int,
    overlap_ratio: float = 0.67,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """2D counterpart of MASS `np_crop_around_coordinate_two_views_3d`.

    Samples one anchor point and extracts two crops of `(crop_h, crop_w)` whose
    center offsets guarantee at least `overlap_ratio` linear overlap along each axis.
    """
    img_h, img_w = img.shape[:2]
    ch = min(crop_h, img_h)
    cw = min(crop_w, img_w)

    y_min = ch // 2
    x_min = cw // 2
    y_max = max(y_min, img_h - (ch - y_min))
    x_max = max(x_min, img_w - (cw - x_min))

    cy = random.randint(y_min, y_max)
    cx = random.randint(x_min, x_max)

    max_dy = max(0, int((1.0 - overlap_ratio) * ch))
    max_dx = max(0, int((1.0 - overlap_ratio) * cw))

    def _slice_around(ay: int, ax: int):
        y1 = max(0, min(ay - ch // 2, img_h - ch))
        x1 = max(0, min(ax - cw // 2, img_w - cw))
        return img[y1 : y1 + ch, x1 : x1 + cw], masks[:, y1 : y1 + ch, x1 : x1 + cw]

    cy1 = cy + random.randint(-max_dy // 2, max_dy // 2)
    cx1 = cx + random.randint(-max_dx // 2, max_dx // 2)
    cy2 = cy + random.randint(-max_dy // 2, max_dy // 2)
    cx2 = cx + random.randint(-max_dx // 2, max_dx // 2)

    img1, mask1 = _slice_around(cy1, cx1)
    img2, mask2 = _slice_around(cy2, cx2)
    return img1, mask1, img2, mask2


def _apply_affine_and_crop_2d(
    img: np.ndarray,
    masks: np.ndarray,
    out_size: int,
    affine_prob: float,
    scale_range: Tuple[float, float],
    max_rotate_deg: float,
    max_shear_deg: float,
    translate_frac: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synchronized 2D affine transform (NO horizontal flip) + crop/resize to `(out_size, out_size)`."""
    h, w = img.shape[:2]
    if random.random() < affine_prob:
        scale = random.uniform(scale_range[0], scale_range[1])
        angle = random.uniform(-max_rotate_deg, max_rotate_deg)
        shear = random.uniform(-max_shear_deg, max_shear_deg)
        tx = random.uniform(-translate_frac, translate_frac) * w
        ty = random.uniform(-translate_frac, translate_frac) * h

        cx, cy = w * 0.5, h * 0.5
        rad_a = math.radians(angle)
        rad_s = math.radians(shear)

        cos_a, sin_a = math.cos(rad_a), math.sin(rad_a)
        tan_s = math.tan(rad_s)
        # M = T_center * R * S_shear * Scale * T_-center + translate
        a00 = scale * (cos_a - sin_a * tan_s)
        a01 = scale * (-sin_a)
        a10 = scale * (sin_a + cos_a * tan_s)
        a11 = scale * cos_a

        m = np.array(
            [
                [a00, a01, (1.0 - a00) * cx - a01 * cy + tx],
                [a10, a11, -a10 * cx + (1.0 - a11) * cy + ty],
            ],
            dtype=np.float32,
        )
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        warped_masks = np.zeros_like(masks)
        for i in range(masks.shape[0]):
            if masks[i].any():
                warped_masks[i] = cv2.warpAffine(
                    masks[i], m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                )
        masks = warped_masks

    # Center or random crop to (out_size, out_size)
    if h >= out_size and w >= out_size:
        y0 = (h - out_size) // 2 if random.random() < 0.5 else random.randint(0, h - out_size)
        x0 = (w - out_size) // 2 if random.random() < 0.5 else random.randint(0, w - out_size)
        img = img[y0 : y0 + out_size, x0 : x0 + out_size]
        masks = masks[:, y0 : y0 + out_size, x0 : x0 + out_size]
    else:
        img = cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
        out_m = np.zeros((masks.shape[0], out_size, out_size), dtype=np.uint8)
        for i in range(masks.shape[0]):
            if masks[i].any():
                out_m[i] = cv2.resize(masks[i], (out_size, out_size), interpolation=cv2.INTER_NEAREST)
        masks = out_m

    return img, masks


def _apply_photometric_2d(img_u8: np.ndarray, strong: bool) -> np.ndarray:
    """RGB-safe photometric perturbations matching MASS weak/strong intensity profiles."""
    img = img_u8.astype(np.float32) / 255.0
    prob = 0.30 if strong else 0.20

    # Brightness multiply
    if random.random() < prob:
        lo, hi = (0.80, 1.30) if strong else (0.90, 1.10)
        img = img * random.uniform(lo, hi)

    # Brightness additive
    if random.random() < prob:
        std = 0.08 if strong else 0.04
        img = img + random.gauss(0.0, std)

    # Contrast
    if random.random() < prob:
        lo, hi = (0.80, 1.30) if strong else (0.90, 1.10)
        factor = random.uniform(lo, hi)
        mean = img.mean(axis=(0, 1), keepdims=True)
        img = (img - mean) * factor + mean

    # Gamma
    if random.random() < prob:
        lo, hi = (0.75, 1.35) if strong else (0.85, 1.15)
        gamma = random.uniform(lo, hi)
        img = np.clip(img, 0.0, 1.0) ** gamma

    # Saturation jitter (RGB-specific)
    if random.random() < prob:
        lo, hi = (0.80, 1.25) if strong else (0.90, 1.10)
        sat = random.uniform(lo, hi)
        gray = img.mean(axis=2, keepdims=True)
        img = gray + (img - gray) * sat

    # Gaussian blur
    if random.random() < prob:
        sigma = random.uniform(0.5, 1.4) if strong else random.uniform(0.4, 0.9)
        ksize = max(3, int(round(sigma * 4)) | 1)
        img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma)

    # Gaussian noise
    if random.random() < prob:
        std = 0.03 if strong else 0.015
        img = img + np.random.normal(0.0, std, size=img.shape).astype(np.float32)

    return np.clip(img, 0.0, 1.0)


class DentalMASSDataset(Dataset):
    """2D full-image mask-guided self-supervised dataset for MASS pretraining."""

    def __init__(
        self,
        mask_dir: str,
        split_json: Optional[str] = None,
        input_size: int = 448,
        max_in_batch: int = 13,
        overlap_ratio: float = 0.67,
        ones_mask_prob: float = 1.0,
        letterbox_prob: float = 0.7,
        crop_margin: int = 40,
    ):
        super().__init__()
        self.mask_dir = Path(mask_dir)
        self.input_size = int(input_size)
        self.max_in_batch = int(max_in_batch)
        self.overlap_ratio = float(overlap_ratio)
        self.ones_mask_prob = float(ones_mask_prob)
        self.letterbox_prob = float(letterbox_prob)
        self.crop_margin = int(crop_margin)

        manifest_path = self.mask_dir / "manifest.jsonl"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"SAM-HQ mask manifest not found: {manifest_path}. "
                f"Run ./baselines/MASS/scripts/gen_samhq_masks.sh first."
            )

        meta_path = self.mask_dir / "meta.json"
        self.meta: Dict = {}
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)

        if split_json is not None and self.meta.get("split_sha256"):
            resolved_split = resolve_compatible_path(Path(split_json))
            if resolved_split.exists():
                cur_sha = hashlib.sha256(resolved_split.read_bytes()).hexdigest()
                if cur_sha != self.meta["split_sha256"]:
                    raise ValueError(
                        f"Split SHA-256 mismatch between --split_json ({cur_sha[:12]}) "
                        f"and mask_dir/meta.json ({self.meta['split_sha256'][:12]}). "
                        f"Regenerate masks for the target split to prevent leakage."
                    )

        self.entries: List[Dict] = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("num_masks", 0) > 0:
                    self.entries.append(rec)

        if not self.entries:
            raise RuntimeError(f"No valid mask entries found in {manifest_path}")

    def __len__(self) -> int:
        return len(self.entries)

    def _load_image_and_masks(self, rec: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        img_path = resolve_compatible_path(Path(rec["source_image_path"]))
        mask_path = self.mask_dir / rec["mask_rel_path"]

        with np.load(mask_path) as data:
            packed = data["packed"]
            shape = tuple(int(v) for v in data["shape"])

        num_avail = shape[0]
        h_m, w_m = shape[1], shape[2]

        # Select up to max_in_batch masks before unpacking to save CPU time
        k = self.max_in_batch
        n_sel = min(k, num_avail)
        sel_idx = np.sort(np.random.choice(num_avail, size=n_sel, replace=False))
        packed_sel = packed[sel_idx]
        masks_sel = unpack_masks(packed_sel, (n_sel, h_m, w_m))  # [n_sel, h_m, w_m]

        # Pad to fixed K channels for uniform batching
        masks = np.zeros((k, h_m, w_m), dtype=np.uint8)
        masks[:n_sel] = masks_sel
        slot_active = np.zeros((k,), dtype=bool)
        slot_active[:n_sel] = True

        with Image.open(img_path) as pil_img:
            img_rgb = np.array(pil_img.convert("RGB"))
        if img_rgb.shape[:2] != (h_m, w_m):
            img_rgb = cv2.resize(img_rgb, (w_m, h_m), interpolation=cv2.INTER_AREA)

        return img_rgb, masks, slot_active

    def __getitem__(self, idx: int):
        rec = self.entries[idx]
        img_rgb, masks, slot_active = self._load_image_and_masks(rec)

        canvas_size = self.input_size + self.crop_margin
        if random.random() < self.letterbox_prob:
            canvas_img, canvas_masks, content_mask = _letterbox_img_and_masks(img_rgb, masks, canvas_size)
        else:
            canvas_img, canvas_masks, content_mask = _resize_shortest_img_and_masks(img_rgb, masks, canvas_size)

        # Global-context all-foreground channel (matching MASS ones_mask_prob=1.0)
        if random.random() < self.ones_mask_prob:
            active_indices = np.flatnonzero(slot_active)
            ch_idx = int(random.choice(active_indices)) if len(active_indices) > 0 else 0
            canvas_masks[ch_idx] = content_mask
            slot_active[ch_idx] = True

        crop_size = self.input_size + self.crop_margin // 2
        img1, mask1, img2, mask2 = _two_overlapping_crops_2d(
            canvas_img,
            canvas_masks,
            crop_h=crop_size,
            crop_w=crop_size,
            overlap_ratio=self.overlap_ratio,
        )

        # Weak augmentation for reference view, strong augmentation for target view
        ref_img_u8, ref_masks = _apply_affine_and_crop_2d(
            img1,
            mask1,
            out_size=self.input_size,
            affine_prob=0.5,
            scale_range=(0.80, 1.25),
            max_rotate_deg=15.0,
            max_shear_deg=0.0,
            translate_frac=0.08,
        )
        tgt_img_u8, tgt_masks = _apply_affine_and_crop_2d(
            img2,
            mask2,
            out_size=self.input_size,
            affine_prob=0.8,
            scale_range=(0.75, 1.30),
            max_rotate_deg=20.0,
            max_shear_deg=6.0,
            translate_frac=0.10,
        )

        ref_img = _apply_photometric_2d(ref_img_u8, strong=False)
        tgt_img = _apply_photometric_2d(tgt_img_u8, strong=True)

        # Normalize to ImageNet mean/std, CHW float32
        ref_t = torch.from_numpy((ref_img.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD)
        tgt_t = torch.from_numpy((tgt_img.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD)

        ref_m = torch.from_numpy((ref_masks > 0).astype(np.float32))
        tgt_m = torch.from_numpy((tgt_masks > 0).astype(np.float32))

        # A task slot is valid iff it was an active mask AND has foreground in the reference view
        ref_has_fg = ref_m.reshape(self.max_in_batch, -1).sum(dim=1) > 0
        valid_mask = torch.from_numpy(slot_active) & ref_has_fg

        # Safeguard: ensure at least 1 valid task slot per sample
        if not valid_mask.any():
            ref_m[0].fill_(1.0)
            tgt_m[0].fill_(1.0)
            valid_mask[0] = True

        return tgt_t, tgt_m, ref_t, ref_m, valid_mask.float()
