#!/usr/bin/env python3
"""2D MASS mask-guided self-supervised pretraining on intraoral full images.

Direct 2D adaptation of `Stanford-AIMI/MASS` pretraining (`trainer_ss.py`):
  - Model: `Iris2D` with original channel hierarchy `[32, 64, 128, 256, 512]`
  - Input: `448x448` RGB full intraoral images + SAM-HQ auto-generated masks
  - Loss: `BinaryDiceLoss + BinaryCrossEntropyLoss` (masked by valid reference slots)
  - Optimizer / Scheduler: `Lamb` (lr=2e-3, wd=1e-5) + `OneCycleLR` + EMA (decay=0.99)
  - Checkpointing: `checkpoint-<epoch>.pth` (plus `checkpoint-latest.pth`) matching
    `baselines/mae`, `baselines/Swin-MAE`, and `baselines/VoCo`, auto-discovered by
    `compare/adapters/mass.py` and `application/models/backbones.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
MAE_UTIL_DIR = REPO_ROOT / "baselines" / "mae" / "util"
if str(MAE_UTIL_DIR) not in sys.path:
    sys.path.insert(0, str(MAE_UTIL_DIR))

from dental_dataset import DentalMASSDataset  # noqa: E402
from dental_records import resolve_compatible_path  # noqa: E402
from models_2d.iris_2d import Iris2D  # noqa: E402
from models_2d.lamb import Lamb  # noqa: E402
from models_2d.losses_2d import BinaryCrossEntropyLoss, BinaryDiceLoss  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D MASS mask-guided SSL pretraining on intraoral images")
    # Data
    p.add_argument("--mask_dir", type=str, required=True, help="Output directory of generate_samhq_masks.py")
    p.add_argument("--split_json", type=str, default="", help="Optional split JSON for SHA-256 verification")
    p.add_argument("--input_size", type=int, default=448)
    p.add_argument("--max_in_batch", type=int, default=13, help="Number of in-context mask slots per image")
    p.add_argument("--overlap_ratio", type=float, default=0.67)
    p.add_argument("--ones_mask_prob", type=float, default=1.0)
    p.add_argument("--letterbox_prob", type=float, default=0.7)

    # Model (original MASS channel hierarchy)
    p.add_argument("--channels", type=str, default="32,64,128,256,512")
    p.add_argument("--block", type=str, default="BasicBlock", choices=["BasicBlock", "Bottleneck", "SingleConv"])
    p.add_argument("--norm", type=str, default="in", choices=["in", "bn", "ln"])
    p.add_argument("--num_prior_stage", type=int, default=3)
    p.add_argument("--task_query_num", type=int, default=10)
    p.add_argument("--use_checkpoint", action="store_true", help="Enable gradient checkpointing in attention/task blocks")

    # Optimization (matching MASS mask_guided_self_supervised.yaml)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--max_steps", type=int, default=0, help="If >0, stop early after this many optimizer steps")
    p.add_argument("--batch_size", type=int, default=4, help="Per-GPU batch size")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--optimizer", type=str, default="lamb", choices=["lamb", "adamw"])
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--pct_start", type=float, default=0.05)
    p.add_argument("--div_factor", type=float, default=25.0)
    p.add_argument("--final_div_factor", type=float, default=1000.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.99)
    p.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])

    # Logging & Checkpointing
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--save_epochs", type=int, default=20)
    p.add_argument("--log_freq", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default="")
    return p.parse_args()


def init_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return True, rank, local_rank, world_size
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    return False, 0, 0, 1


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def update_ema(model: nn.Module, ema_model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p, p_ema in zip(model.parameters(), ema_model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for (name, buf), (_, buf_ema) in zip(model.named_buffers(), ema_model.named_buffers()):
            if "num_batches_tracked" in name:
                continue
            buf_ema.data.mul_(decay).add_(buf.data, alpha=1.0 - decay)


def save_ckpt(
    path: Path,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    global_step: int,
    args_dict: Dict,
) -> None:
    raw_model = model.module if isinstance(model, DDP) else model
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "model": raw_model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "args": args_dict,
    }
    tmp_path = path.with_suffix(".tmp.pth")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def main() -> None:
    args = parse_args()
    is_dist, rank, local_rank, world_size = init_distributed()
    is_master = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    seed_everything(args.seed + rank)

    out_dir = Path(args.output_dir)
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_dist:
        dist.barrier()

    channels = [int(c.strip()) for c in args.channels.split(",") if c.strip()]
    assert len(channels) == 5, f"--channels must specify 5 integers, got {channels}"

    split_json = args.split_json.strip() or None
    split_sha256 = ""
    if split_json:
        sp = resolve_compatible_path(Path(split_json))
        if sp.exists():
            split_sha256 = hashlib.sha256(sp.read_bytes()).hexdigest()

    dataset = DentalMASSDataset(
        mask_dir=args.mask_dir,
        split_json=split_json,
        input_size=args.input_size,
        max_in_batch=args.max_in_batch,
        overlap_ratio=args.overlap_ratio,
        ones_mask_prob=args.ones_mask_prob,
        letterbox_prob=args.letterbox_prob,
    )
    if not split_sha256:
        split_sha256 = dataset.meta.get("split_sha256", "")

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True) if is_dist else None
    drop_last = len(dataset) >= args.batch_size * world_size
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(args.num_workers > 0),
    )

    steps_per_epoch = max(1, len(loader))
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch

    model_kwargs = dict(
        in_ch=3,
        channels=channels,
        block=args.block,
        norm=args.norm,
        num_prior_stage=args.num_prior_stage,
        task_query_num=args.task_query_num,
        input_size=args.input_size,
        ema_moment=args.ema_decay,
        use_checkpoint=args.use_checkpoint,
    )
    model = Iris2D(**model_kwargs).to(device)
    ema_model = deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    if is_dist:
        if args.norm == "bn":
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
            ema_model = nn.SyncBatchNorm.convert_sync_batchnorm(ema_model)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    if args.optimizer == "lamb":
        optimizer = Lamb(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=args.pct_start,
        div_factor=args.div_factor,
        final_div_factor=args.final_div_factor,
    )

    use_amp = args.amp_dtype in ("bf16", "fp16") and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda") if (use_amp and args.amp_dtype == "fp16") else None

    dice_loss_fn = BinaryDiceLoss()
    bce_loss_fn = BinaryCrossEntropyLoss()

    args_dict = {
        **vars(args),
        "channels_list": channels,
        "split_sha256": split_sha256,
        "world_size": world_size,
        "num_train_images": len(dataset),
        "preprocessing": "letterbox",
        "in_ch": 3,
    }

    start_epoch = 0
    global_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        ckpt_args = ckpt.get("args", {})
        if split_sha256 and ckpt_args.get("split_sha256") and ckpt_args["split_sha256"] != split_sha256:
            raise ValueError("Resume checkpoint split_sha256 does not match current dataset split!")
        if ckpt_args.get("channels_list") and list(ckpt_args["channels_list"]) != channels:
            raise ValueError(f"Resume channels {ckpt_args['channels_list']} != {channels}")
        raw_model = model.module if isinstance(model, DDP) else model
        raw_model.load_state_dict(ckpt["model"], strict=True)
        if "ema_model" in ckpt:
            ema_model.load_state_dict(ckpt["ema_model"], strict=True)
        if "optimizer" in ckpt and ckpt["optimizer"] is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt and ckpt["scheduler"] is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        if is_master:
            print(f"[MASS-2D] Resumed from {args.resume} (epoch={start_epoch}, step={global_step})", flush=True)

    if is_master:
        raw_m = model.module if isinstance(model, DDP) else model
        enc_p = sum(p.numel() for p in raw_m.encoder.parameters()) / 1e6
        tot_p = sum(p.numel() for p in raw_m.parameters()) / 1e6
        print(
            f"[MASS-2D] images={len(dataset)} world_size={world_size} bs/gpu={args.batch_size} "
            f"epochs={args.epochs} steps/ep={steps_per_epoch} total_steps={total_steps} "
            f"input={args.input_size} channels={channels} enc={enc_p:.2f}M total={tot_p:.2f}M "
            f"amp={args.amp_dtype} opt={args.optimizer}",
            flush=True,
        )
        with open(out_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(args_dict, f, indent=2, ensure_ascii=False)

    log_file = (out_dir / "train_log.jsonl") if is_master else None
    stop_early = False

    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        ep_t0 = time.time()
        loss_sum = 0.0
        dice_sum = 0.0
        bce_sum = 0.0
        n_steps = 0

        for step_idx, (tgt_img, tgt_mask, ref_img, ref_mask, valid_mask) in enumerate(loader):
            tgt_img = tgt_img.to(device, non_blocking=True)
            tgt_mask = tgt_mask.to(device, non_blocking=True)
            ref_img = ref_img.to(device, non_blocking=True)
            ref_mask = ref_mask.to(device, non_blocking=True)
            valid_mask = valid_mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(tgt_img, ref_img, ref_mask, update_buffer=False)
                    l_dice = dice_loss_fn(logits, tgt_mask, valid_mask=valid_mask)
                    l_bce = bce_loss_fn(logits, tgt_mask, valid_mask=valid_mask)
                    loss = l_dice + l_bce
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                    optimizer.step()
            else:
                logits = model(tgt_img, ref_img, ref_mask, update_buffer=False)
                l_dice = dice_loss_fn(logits, tgt_mask, valid_mask=valid_mask)
                l_bce = bce_loss_fn(logits, tgt_mask, valid_mask=valid_mask)
                loss = l_dice + l_bce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                optimizer.step()

            if global_step < total_steps:
                scheduler.step()
            raw_m = model.module if isinstance(model, DDP) else model
            update_ema(raw_m, ema_model, args.ema_decay)

            global_step += 1
            n_steps += 1
            loss_sum += float(loss.item())
            dice_sum += float(l_dice.item())
            bce_sum += float(l_bce.item())

            if is_master and (step_idx % args.log_freq == 0 or step_idx + 1 == len(loader)):
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch [{epoch + 1}/{args.epochs}] Step [{step_idx + 1}/{len(loader)}] "
                    f"(global {global_step}/{total_steps}) "
                    f"loss={loss.item():.4f} (dice={l_dice.item():.4f}, bce={l_bce.item():.4f}) "
                    f"lr={lr_now:.6f}",
                    flush=True,
                )

            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_early = True
                break

        ep_sec = time.time() - ep_t0
        avg_loss = loss_sum / max(1, n_steps)
        avg_dice = dice_sum / max(1, n_steps)
        avg_bce = bce_sum / max(1, n_steps)

        if is_dist:
            stats = torch.tensor([avg_loss, avg_dice, avg_bce], device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.AVG)
            avg_loss, avg_dice, avg_bce = stats.tolist()

        epoch_num = epoch + 1
        if is_master:
            rec = {
                "epoch": epoch_num,
                "global_step": global_step,
                "loss": round(avg_loss, 5),
                "dice_loss": round(avg_dice, 5),
                "bce_loss": round(avg_bce, 5),
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_sec": round(ep_sec, 1),
            }
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[MASS-2D] Epoch {epoch_num}/{args.epochs} done in {ep_sec:.1f}s: "
                f"loss={avg_loss:.4f} dice={avg_dice:.4f} bce={avg_bce:.4f}",
                flush=True,
            )

            save_ckpt(
                out_dir / "checkpoint-latest.pth",
                model,
                ema_model,
                optimizer,
                scheduler,
                scaler,
                epoch_num,
                global_step,
                args_dict,
            )
            if (epoch_num % args.save_epochs == 0) or (epoch_num == args.epochs) or stop_early:
                numbered = out_dir / f"checkpoint-{epoch_num}.pth"
                save_ckpt(
                    numbered,
                    model,
                    ema_model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch_num,
                    global_step,
                    args_dict,
                )
                print(f"[MASS-2D] Saved {numbered}", flush=True)

        if stop_early:
            break

    if is_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
