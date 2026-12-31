"""2D Task-encoding layers for in-context segmentation in 2D MASS/Iris."""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .attention_blocks_2d import TaskQueryAttentionBlock


class LearnablePositionalEncoding2D(nn.Module):
    """Learnable 2D spatial positional encoding with bilinear fallback for arbitrary sizes."""

    def __init__(self, channels: int, max_h: int = 448, max_w: int = 448):
        super().__init__()
        self.channels = channels
        self.max_h = max_h
        self.max_w = max_w
        self.embedding = nn.Parameter(torch.randn(1, channels, max_h, max_w) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        if h == self.max_h and w == self.max_w:
            pos = self.embedding
        else:
            pos = F.interpolate(
                self.embedding.float(),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            ).to(x.dtype)
        return x + pos


class TaskEncodingLayer_SubPixel2D(nn.Module):
    """2D port of MASS `TaskEncodingLayer_SubPixel`.

    Uses `nn.PixelShuffle(scale)` / `nn.PixelUnshuffle(scale)` to fuse high-resolution
    binary reference masks with multi-scale encoder features, then summarizes each class
    into `task_query_num + 1` visual prior tokens via attention.
    """

    def __init__(
        self,
        feat_dim: int,
        prior_dim: int,
        block_num: int = 2,
        task_query_num: int = 10,
        scale: int = 16,
        input_size: int = 448,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.prior_dim = prior_dim
        self.scale = scale
        self.use_checkpoint = use_checkpoint

        self.task_query = nn.Parameter(nn.init.xavier_uniform_(torch.zeros(task_query_num, prior_dim)))

        self.attn_layers = nn.ModuleList(
            [
                TaskQueryAttentionBlock(
                    feat_dim,
                    heads=max(1, feat_dim // 32),
                    dim_head=32,
                    attn_drop=0.0,
                    proj_drop=0.0,
                )
                for _ in range(block_num)
            ]
        )

        self.mask_dim = 1
        scale_sq = scale * scale
        # In 2D, scale^2 is (256, 64, 16) for strides (16, 8, 4) vs feat_dim (512, 256, 128).
        # Keeping shuffled_ch = max(1, feat_dim // scale^2) preserves capacity cleanly:
        #   scale=16, C=512 -> shuffled_ch=2, expanded_ch=512
        #   scale=8,  C=256 -> shuffled_ch=4, expanded_ch=256
        #   scale=4,  C=128 -> shuffled_ch=8, expanded_ch=128
        shuffled_ch = max(1, feat_dim // scale_sq)
        expanded_ch = shuffled_ch * scale_sq

        self.norm_foreground = nn.LayerNorm(feat_dim)
        self.norm_query = nn.LayerNorm(prior_dim)
        self.norm_combined = nn.LayerNorm(feat_dim)
        self.norm_post = nn.LayerNorm(feat_dim)

        self.expand = nn.Sequential(
            nn.InstanceNorm2d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim, expanded_ch, kernel_size=1, padding=0),
        )
        self.pixel_shuffle = nn.PixelShuffle(scale)

        self.merge = nn.Sequential(
            nn.InstanceNorm2d(shuffled_ch + self.mask_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(shuffled_ch + self.mask_dim, shuffled_ch, kernel_size=3, padding=1),
        )

        self.pixel_unshuffle = nn.PixelUnshuffle(scale)
        self.squeeze = nn.Sequential(
            nn.InstanceNorm2d(expanded_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(expanded_ch, feat_dim, kernel_size=1, padding=0),
        )

        self.pos_embed = LearnablePositionalEncoding2D(shuffled_ch, input_size, input_size)

    def _subpixel_fuse(
        self,
        origin_x: torch.Tensor,
        x_shuffled: torch.Tensor,
        ref_lab_reshaped: torch.Tensor,
        batch_size: int,
        num_classes: int,
    ) -> torch.Tensor:
        x_expanded = x_shuffled.unsqueeze(1).expand(-1, num_classes, -1, -1, -1)
        x_expanded = x_expanded.reshape(batch_size * num_classes, *x_shuffled.shape[1:])

        merged_x = torch.cat([x_expanded, ref_lab_reshaped], dim=1)
        merged_x = self.merge(merged_x)
        merged_x = self.pos_embed(merged_x)
        merged_x = self.pixel_unshuffle(merged_x)

        origin_x_expanded = origin_x.unsqueeze(1).expand(-1, num_classes, -1, -1, -1)
        origin_x_expanded = origin_x_expanded.reshape(batch_size * num_classes, *origin_x.shape[1:])

        merged_x = self.squeeze(merged_x) + origin_x_expanded
        return merged_x

    def forward(
        self,
        ref_feat: torch.Tensor,
        ref_lab: torch.Tensor,
        output_debug: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        """
        Args:
            ref_feat: Reference feature map `[B, C, H_s, W_s]`.
            ref_lab: Reference binary masks `[B, K, H, W]`.
        Returns:
            Visual prior tokens `[B, K, M + 1, C]`.
        """
        te_details = [] if output_debug else None
        ref_lab_f = ref_lab.to(dtype=ref_feat.dtype)

        upsampled_ref_feat = F.interpolate(
            ref_feat.float(),
            size=ref_lab.shape[-2:],
            mode="bilinear",
            align_corners=True,
        ).to(ref_feat.dtype)

        batch_size, dim, _, _ = upsampled_ref_feat.shape
        _, num_classes, _, _ = ref_lab.shape

        # Masked-average foreground summary token per class
        foreground_visual_prior_token = torch.matmul(
            upsampled_ref_feat.view(batch_size, dim, -1),
            ref_lab_f.view(batch_size, num_classes, -1).permute(0, 2, 1),
        )
        den = (
            ref_lab_f.sum(dim=(2, 3), keepdim=True)
            .view(batch_size, num_classes, 1)
            .permute(0, 2, 1)
            .clamp(min=1.0)
        )
        foreground_visual_prior_token = foreground_visual_prior_token / den

        if output_debug:
            te_details.append(torch.norm(foreground_visual_prior_token[0, :, 0]))

        origin_x = ref_feat
        x_shuffled = self.pixel_shuffle(self.expand(ref_feat))
        ref_lab_reshaped = ref_lab_f.reshape(batch_size * num_classes, 1, *ref_lab.shape[2:])

        if self.use_checkpoint and self.training:
            merged_x = grad_checkpoint(
                self._subpixel_fuse,
                origin_x,
                x_shuffled,
                ref_lab_reshaped,
                batch_size,
                num_classes,
                use_reentrant=False,
            )
        else:
            merged_x = self._subpixel_fuse(origin_x, x_shuffled, ref_lab_reshaped, batch_size, num_classes)

        merged_x = merged_x.view(batch_size * num_classes, dim, -1).permute(0, 2, 1).contiguous()

        task_query = self.task_query.unsqueeze(0).expand(batch_size * num_classes, -1, -1)
        foreground_token = foreground_visual_prior_token.permute(0, 2, 1).reshape(batch_size * num_classes, 1, dim)

        if output_debug:
            te_details.append(torch.norm(self.task_query[0, :]))

        task_query = self.norm_query(task_query)
        foreground_token = self.norm_foreground(foreground_token)

        combined_query = torch.cat([task_query, foreground_token], dim=1)
        combined_query = self.norm_combined(combined_query)

        for layer in self.attn_layers:
            if self.use_checkpoint and self.training:
                combined_query = grad_checkpoint(layer, merged_x, combined_query, use_reentrant=False)
            else:
                combined_query = layer(merged_x, combined_query)

        combined_query = self.norm_post(combined_query)
        if output_debug:
            te_details.append(torch.norm(combined_query[0, 0, :]))

        combined_query = combined_query.view(batch_size, num_classes, *combined_query.shape[1:])
        if output_debug:
            return combined_query, te_details
        return combined_query
