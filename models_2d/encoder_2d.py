"""2D UNet-style encoder for 2D MASS/Iris.

Direct 2D port of `models/modules/encoder.py` keeping the original 5-stage
channel hierarchy `[32, 64, 128, 256, 512]` and strides `(1, 2, 4, 8, 16)`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from .conv_blocks_2d import BasicBlock2D, get_block_2d, get_norm_2d


class inconv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, block=BasicBlock2D, norm=nn.InstanceNorm2d):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False)
        self.conv2 = block(out_ch, out_ch, kernel_size=kernel_size, norm=norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


class down_block2d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_block: int,
        block=BasicBlock2D,
        kernel_size: int = 3,
        down_scale: int = 2,
        pool: bool = True,
        norm=nn.InstanceNorm2d,
    ):
        super().__init__()
        layers = []
        if pool:
            layers.append(nn.MaxPool2d(down_scale))
            layers.append(block(in_ch, out_ch, kernel_size=kernel_size, norm=norm))
        else:
            layers.append(block(in_ch, out_ch, stride=down_scale, kernel_size=kernel_size, norm=norm))
        for _ in range(num_block - 1):
            layers.append(block(out_ch, out_ch, stride=1, kernel_size=kernel_size, norm=norm))
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet_Encoder2D(nn.Module):
    """2D ResUNet encoder returning features from deepest to shallowest `(x5, x4, x3, x2, x1)`."""

    def __init__(
        self,
        in_ch: int = 3,
        base_ch: Optional[int] = None,
        block: str = "BasicBlock",
        scale: List[int] = (2, 2, 2, 2),
        num_block: List[int] = (2, 2, 2, 2),
        pool: bool = True,
        norm: str = "in",
        kernel_size: List[int] = (3, 3, 3, 3, 3),
        channels: Optional[List[int]] = (32, 64, 128, 256, 512),
    ):
        super().__init__()
        block_cls = get_block_2d(block)
        norm_cls = get_norm_2d(norm)

        if channels is not None:
            ch = list(channels)
            assert len(ch) == 5, f"Expected 5 channel values, got {len(ch)}"
        else:
            assert base_ch is not None, "Either channels or base_ch must be provided"
            ch = [base_ch, 2 * base_ch, 4 * base_ch, 8 * base_ch, 16 * base_ch]

        self.in_ch = in_ch
        self.channels = ch
        self.strides = (1, scale[0], scale[0] * scale[1], scale[0] * scale[1] * scale[2],
                        scale[0] * scale[1] * scale[2] * scale[3])

        self.inc = inconv2d(in_ch, ch[0], block=block_cls, kernel_size=kernel_size[0], norm=norm_cls)
        self.down1 = down_block2d(ch[0], ch[1], num_block=num_block[0], block=block_cls, pool=pool, down_scale=scale[0], kernel_size=kernel_size[1], norm=norm_cls)
        self.down2 = down_block2d(ch[1], ch[2], num_block=num_block[1], block=block_cls, pool=pool, down_scale=scale[1], kernel_size=kernel_size[2], norm=norm_cls)
        self.down3 = down_block2d(ch[2], ch[3], num_block=num_block[2], block=block_cls, pool=pool, down_scale=scale[2], kernel_size=kernel_size[3], norm=norm_cls)
        self.down4 = down_block2d(ch[3], ch[4], num_block=num_block[3], block=block_cls, pool=pool, down_scale=scale[3], kernel_size=kernel_size[4], norm=norm_cls)

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x1 = self.inc(img)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        # Deep-to-shallow ordering matches original MASS UNet_Encoder
        return (x5, x4, x3, x2, x1)
