"""2D convolutional building blocks ported from MASS/Iris 3D conv_blocks.py."""

from __future__ import annotations

import torch
import torch.nn as nn


class LayerNorm2D(nn.Module):
    """LayerNorm supporting channels_first [B, C, H, W] and channels_last [B, ..., C]."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6, data_format: str = "channels_first"):
        super().__init__()
        self.data_format = data_format
        if self.data_format == "channels_last":
            self.norm = nn.LayerNorm(normalized_shape, eps=eps)
        else:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
            self.bias = nn.Parameter(torch.zeros(normalized_shape))
            self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return self.norm(x)
        u = x.mean(dim=(2, 3), keepdim=True)
        s = (x - u).pow(2).mean(dim=(2, 3), keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight.view(1, -1, 1, 1) * x + self.bias.view(1, -1, 1, 1)


def _pair(val):
    if isinstance(val, int):
        return (val, val)
    if len(val) == 2:
        return tuple(val)
    raise ValueError(f"Expected int or 2-tuple, got {val}")


class ConvNormAct2D(nn.Module):
    """2D Conv + Norm + Act block (matching MASS preact/postact semantics)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size=3,
        stride=1,
        padding=1,
        groups: int = 1,
        dilation: int = 1,
        bias: bool = False,
        norm=nn.InstanceNorm2d,
        act=nn.ReLU,
        preact: bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            dilation=dilation,
            bias=bias,
        )
        norm_ch = in_ch if preact else out_ch
        if norm is False or norm is None:
            self.norm = nn.Identity()
        elif norm is nn.InstanceNorm2d:
            # Match original MASS InstanceNorm(eps=1e-4, affine=False default in PyTorch)
            self.norm = nn.InstanceNorm2d(norm_ch, eps=1e-4)
        else:
            self.norm = norm(norm_ch, eps=1e-4)
        self.act = act() if (act is not False and act is not None) else nn.Identity()
        self.preact = preact

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.preact:
            return self.conv(self.act(self.norm(x)))
        return self.act(self.norm(self.conv(x)))


class SingleConv2D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, norm=nn.InstanceNorm2d, act=nn.ReLU, preact=False):
        super().__init__()
        ks = _pair(kernel_size)
        pad = (ks[0] // 2, ks[1] // 2)
        self.conv = ConvNormAct2D(in_ch, out_ch, ks, stride=stride, padding=pad, norm=norm, act=act, preact=preact)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class BasicBlock2D(nn.Module):
    """Pre-activation residual block, direct 2D port of MASS BasicBlock."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, norm=nn.InstanceNorm2d, act=nn.ReLU, preact=True):
        super().__init__()
        ks = _pair(kernel_size)
        st = _pair(stride)
        pad = (ks[0] // 2, ks[1] // 2)

        self.conv1 = ConvNormAct2D(in_ch, out_ch, ks, stride=st, padding=pad, norm=norm, act=act, preact=preact)
        self.conv2 = ConvNormAct2D(out_ch, out_ch, ks, stride=1, padding=pad, norm=norm, act=act, preact=preact)

        if st != (1, 1) or in_ch != out_ch:
            self.shortcut = ConvNormAct2D(in_ch, out_ch, ks, stride=st, padding=pad, norm=norm, act=act, preact=preact)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x)) + self.shortcut(x)


class Bottleneck2D(nn.Module):
    """Pre-activation bottleneck block, direct 2D port of MASS Bottleneck."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, norm=nn.InstanceNorm2d, act=nn.ReLU, preact=True):
        super().__init__()
        ks = _pair(kernel_size)
        st = _pair(stride)
        pad = (ks[0] // 2, ks[1] // 2)
        mid_ch = max(1, out_ch // 4)

        self.conv1 = ConvNormAct2D(in_ch, mid_ch, 1, stride=1, padding=0, norm=norm, act=act, preact=preact)
        self.conv2 = ConvNormAct2D(mid_ch, mid_ch, ks, stride=st, padding=pad, norm=norm, act=act, preact=preact)
        self.conv3 = ConvNormAct2D(mid_ch, out_ch, 1, stride=1, padding=0, norm=norm, act=act, preact=preact)
        if st != (1, 1) or in_ch != out_ch:
            self.shortcut = ConvNormAct2D(in_ch, out_ch, ks, stride=st, padding=pad, norm=norm, act=act, preact=preact)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3(self.conv2(self.conv1(x))) + self.shortcut(x)


def get_block_2d(name: str):
    block_map = {
        "SingleConv": SingleConv2D,
        "BasicBlock": BasicBlock2D,
        "Bottleneck": Bottleneck2D,
    }
    if name not in block_map:
        raise ValueError(f"Unknown block type {name!r}; expected one of {list(block_map)}")
    return block_map[name]


def get_norm_2d(name: str):
    norm_map = {
        "bn": nn.BatchNorm2d,
        "in": nn.InstanceNorm2d,
        "ln": LayerNorm2D,
    }
    if name not in norm_map:
        raise ValueError(f"Unknown norm type {name!r}; expected one of {list(norm_map)}")
    return norm_map[name]
