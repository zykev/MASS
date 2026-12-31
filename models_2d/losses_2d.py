"""Dimension-agnostic BinaryDiceLoss and BinaryCrossEntropyLoss from MASS."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class BinaryDiceLoss(nn.Module):
    """Adaptive alpha-beta Dice loss from MASS `metrics/losses.py`."""

    def __init__(self, reduction: bool = True):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        preds: torch.Tensor,
        class_mask: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n, c = preds.shape[0], preds.shape[1]
        p = torch.sigmoid(preds.float())
        target = class_mask.float()
        smooth = 1e-6

        p_ = 1.0 - p
        target_ = 1.0 - target

        tp = (p * target).reshape(n * c, -1).sum(dim=1)
        fp = (p * target_).reshape(n * c, -1).sum(dim=1)
        fn = (p_ * target).reshape(n * c, -1).sum(dim=1)

        alpha = (fp / (fp + fn + smooth)).clamp(min=0.2, max=0.8)
        beta = 1.0 - alpha
        dice = tp / (tp + alpha * fp + beta * fn + smooth)
        loss = 1.0 - dice

        if valid_mask is not None:
            weights = valid_mask.reshape(n * c).float()
            loss = loss * weights
            num_valid = weights.sum()
            return loss.sum() / num_valid if num_valid > 0 else preds.new_tensor(0.0)
        if not self.reduction:
            return loss
        return loss.mean()


class BinaryCrossEntropyLoss(nn.Module):
    """Per-channel BCEWithLogitsLoss from MASS `metrics/losses.py`."""

    def __init__(self):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss(reduction="none")

    def forward(
        self,
        preds: torch.Tensor,
        class_mask: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n, c = preds.shape[0], preds.shape[1]
        loss = self.loss(preds.float(), class_mask.float())
        loss = loss.reshape(n * c, -1).mean(dim=1)

        if valid_mask is not None:
            weights = valid_mask.reshape(n * c).float()
            loss = loss * weights
            num_valid = weights.sum()
            return loss.sum() / num_valid if num_valid > 0 else preds.new_tensor(0.0)
        return loss.mean()
