"""Attention blocks used by 2D MASS/Iris (verbatim math from MASS attention_blocks.py)."""

from __future__ import annotations

import torch
import torch.nn as nn


class Mlp(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int | None = None, out_dim: int | None = None, act=nn.GELU, drop: float = 0.0):
        super().__init__()
        out_dim = out_dim or in_dim
        hid_dim = hid_dim or in_dim
        self.fc1 = nn.Linear(in_dim, hid_dim)
        self.act = act()
        self.fc2 = nn.Linear(hid_dim, out_dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-4)
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.fn(self.norm(x), **kwargs)


class DualPreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.fn(self.norm1(x1), self.norm2(x2), **kwargs)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int = 32, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, dropout=attn_drop, batch_first=True)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.mha(x, x, x, need_weights=False)
        return self.proj_drop(out)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int = 32, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, dropout=attn_drop, batch_first=True)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        out, _ = self.mha(x1, x2, x2, need_weights=False)
        return self.proj_drop(out)


class MultiPriorAttentionBlock(nn.Module):
    """Bidirectional attention block fusing image features and K*M task priors."""

    def __init__(self, feat_dim: int, heads: int = 4, dim_head: int = 32, attn_drop: float = 0.0, proj_drop: float = 0.0, expansion: int = 4):
        super().__init__()
        mlp_dim = int(feat_dim * expansion)
        self.prior_aggregate_block = DualPreNorm(feat_dim, CrossAttention(feat_dim, heads, dim_head, attn_drop, proj_drop))
        self.feat_aggregate_block = DualPreNorm(feat_dim, CrossAttention(feat_dim, heads, dim_head, attn_drop, proj_drop))
        self.prior_attn_block = PreNorm(feat_dim, Attention(feat_dim, heads, dim_head, attn_drop, proj_drop))

        self.prior_ffn = PreNorm(feat_dim, Mlp(feat_dim, mlp_dim, feat_dim, drop=proj_drop))
        self.feat_ffn = PreNorm(feat_dim, Mlp(feat_dim, mlp_dim, feat_dim, drop=proj_drop))
        self.prior_ffn_2 = PreNorm(feat_dim, Mlp(feat_dim, mlp_dim, feat_dim, drop=proj_drop))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        # x1: [B, H*W, C] image features; x2: [B, K*M, C] prior tokens
        x2 = self.prior_aggregate_block(x2, x1) + x2
        x2 = self.prior_ffn(x2) + x2
        x1 = self.feat_aggregate_block(x1, x2) + x1
        x1 = self.feat_ffn(x1) + x1
        x2 = self.prior_attn_block(x2) + x2
        x2 = self.prior_ffn_2(x2) + x2
        return x1, x2


class TaskQueryAttentionBlock(nn.Module):
    """Self/cross-attention block encoding reference features + mask into task tokens."""

    def __init__(self, feat_dim: int, heads: int = 4, dim_head: int = 32, attn_drop: float = 0.0, proj_drop: float = 0.0, expansion: int = 4):
        super().__init__()
        mlp_dim = int(feat_dim * expansion)
        self.query_attn_block_1 = PreNorm(feat_dim, Attention(feat_dim, heads, dim_head, attn_drop, proj_drop))
        self.query_aggregate_block = DualPreNorm(feat_dim, CrossAttention(feat_dim, heads, dim_head, attn_drop, proj_drop))
        self.query_attn_block_2 = PreNorm(feat_dim, Attention(feat_dim, heads, dim_head, attn_drop, proj_drop))

        self.query_ffn_1 = PreNorm(feat_dim, Mlp(feat_dim, mlp_dim, feat_dim, drop=proj_drop))
        self.query_aggregate_ffn = PreNorm(feat_dim, Mlp(feat_dim, mlp_dim, feat_dim, drop=proj_drop))
        self.query_ffn_2 = PreNorm(feat_dim, Mlp(feat_dim, mlp_dim, feat_dim, drop=proj_drop))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # x1: [B*K, H_s*W_s, C] mask-conditioned reference features; x2: [B*K, M+1, C]
        x2 = self.query_attn_block_1(x2) + x2
        x2 = self.query_ffn_1(x2) + x2
        x2 = self.query_aggregate_block(x2, x1) + x2
        x2 = self.query_aggregate_ffn(x2) + x2
        x2 = self.query_attn_block_2(x2) + x2
        x2 = self.query_ffn_2(x2) + x2
        return x2
