"""2D UNet-style decoder with multi-stage visual prior fusion for 2D MASS/Iris."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv_blocks_2d import BasicBlock2D, get_block_2d, get_norm_2d
from .fusion_2d import MultiPriorFusionLayer2D


class up_block2d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_block: int,
        block=BasicBlock2D,
        kernel_size: int = 3,
        up_scale: int = 2,
        norm=nn.InstanceNorm2d,
    ):
        super().__init__()
        self.up_scale = up_scale
        layers = [block(in_ch + out_ch, out_ch, kernel_size=kernel_size, norm=norm)]
        for _ in range(num_block - 1):
            layers.append(block(out_ch, out_ch, kernel_size=kernel_size, norm=norm))
        self.conv = nn.Sequential(*layers)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        input_dtype = x1.dtype
        x1 = F.interpolate(x1.float(), size=x2.shape[2:], mode="bilinear", align_corners=True)
        x1 = x1.to(input_dtype)
        return self.conv(torch.cat([x2, x1], dim=1))


class UNet_Decoder2D(nn.Module):
    """2D UNet decoder with optional prior fusion at the 3 deepest scales `(x5, x4, x3)`."""

    def __init__(
        self,
        in_ch: int = 3,
        base_ch: Optional[int] = None,
        block: str = "BasicBlock",
        scale: List[int] = (2, 2, 2, 2),
        num_block: List[int] = (2, 2, 2, 2),
        norm: str = "in",
        kernel_size: List[int] = (3, 3, 3, 3, 3),
        num_prior_stage: int = 3,
        channels: Optional[List[int]] = (32, 64, 128, 256, 512),
        use_checkpoint: bool = False,
    ):
        super().__init__()
        block_cls = get_block_2d(block)
        norm_cls = get_norm_2d(norm)
        self.num_prior_stage = num_prior_stage

        if channels is not None:
            ch = list(channels)
            assert len(ch) == 5, f"Expected 5 channel values, got {len(ch)}"
        else:
            assert base_ch is not None, "Either channels or base_ch must be provided"
            ch = [base_ch, 2 * base_ch, 4 * base_ch, 8 * base_ch, 16 * base_ch]
        self.channels = ch

        self.prior_fuse = nn.ModuleList()
        for i in range(num_prior_stage):
            stage_idx = 4 - i  # 4 -> x5, 3 -> x4, 2 -> x3
            self.prior_fuse.append(
                MultiPriorFusionLayer2D(ch[stage_idx], ch[stage_idx], block_num=2, use_checkpoint=use_checkpoint)
            )

        self.up1 = up_block2d(ch[4], ch[3], num_block=num_block[3], block=block_cls, up_scale=scale[3], kernel_size=kernel_size[3], norm=norm_cls)
        self.up2 = up_block2d(ch[3], ch[2], num_block=num_block[2], block=block_cls, up_scale=scale[2], kernel_size=kernel_size[2], norm=norm_cls)
        self.up3 = up_block2d(ch[2], ch[1], num_block=num_block[1], block=block_cls, up_scale=scale[1], kernel_size=kernel_size[1], norm=norm_cls)
        self.up4 = up_block2d(ch[1], ch[0], num_block=num_block[0], block=block_cls, up_scale=scale[0], kernel_size=kernel_size[0], norm=norm_cls)

    def forward(self, feat_list: Tuple[torch.Tensor, ...], prior_list: Optional[List[torch.Tensor]] = None):
        x5, x4, x3, x2, x1 = feat_list
        posterior_list: List[torch.Tensor] = []

        if prior_list is not None and self.num_prior_stage >= 1:
            out, posterior5 = self.prior_fuse[0](x5, prior_list[0])
            posterior_list.append(posterior5[:, :, 0, :])
        else:
            out = x5

        out = self.up1(out, x4)

        if prior_list is not None and self.num_prior_stage >= 2:
            out, posterior4 = self.prior_fuse[1](out, prior_list[1])
            posterior_list.append(posterior4[:, :, 0, :])

        out = self.up2(out, x3)

        if prior_list is not None and self.num_prior_stage >= 3:
            out, posterior3 = self.prior_fuse[2](out, prior_list[2])
            posterior_list.append(posterior3[:, :, 0, :])

        out = self.up3(out, x2)
        out = self.up4(out, x1)
        return out, posterior_list
