"""2D Prior-feature fusion and dynamic classifier modules for 2D MASS/Iris."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .attention_blocks_2d import Mlp, MultiPriorAttentionBlock


class MultiPriorFusionLayer2D(nn.Module):
    """Bidirectional attention fusion between 2D feature map [B, C, H, W] and K priors [B, K, M, C]."""

    def __init__(self, feat_dim: int, prior_dim: int, block_num: int = 2, expansion: int = 4, use_checkpoint: bool = False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.attn_layers = nn.ModuleList(
            [
                MultiPriorAttentionBlock(
                    feat_dim,
                    heads=max(1, feat_dim // 32),
                    dim_head=32,
                    attn_drop=0.0,
                    proj_drop=0.0,
                    expansion=expansion,
                )
                for _ in range(block_num)
            ]
        )

    def forward(self, x: torch.Tensor, priors: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        x_flat = x.view(b, c, -1).permute(0, 2, 1).contiguous()  # [B, H*W, C]

        bsz, n_cls, m_tok, p_dim = priors.shape
        priors_flat = priors.view(bsz, n_cls * m_tok, p_dim)

        x_attn = x_flat
        priors_attn = priors_flat
        for layer in self.attn_layers:
            if self.use_checkpoint and self.training:
                x_attn, priors_attn = grad_checkpoint(layer, x_attn, priors_attn, use_reentrant=False)
            else:
                x_attn, priors_attn = layer(x_attn, priors_attn)

        x_out = x_attn.permute(0, 2, 1).contiguous().view(b, c, h, w)
        priors_out = priors_attn.view(bsz, n_cls, m_tok, p_dim).contiguous()
        return x_out, priors_out


class HierarchyPriorClassifier2D(nn.Module):
    """Dynamic per-class 1x1 classifier generated from multi-stage posterior tokens."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.classifier_pred = nn.Sequential(
            Mlp(in_dim=in_dim, out_dim=out_dim),
            Mlp(in_dim=out_dim, out_dim=out_dim),
        )
        self.classifier_pred.apply(self.init_weights)

    @staticmethod
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                m.bias.data.fill_(0)

    def forward(self, x: torch.Tensor, prior_list: List[torch.Tensor]) -> torch.Tensor:
        # prior_list: list of [B, K, C_i] -> concat -> [B, K, sum(C_i)]
        priors = torch.cat(prior_list, dim=2)
        priors = self.norm(priors)
        weights = self.classifier_pred(priors)  # [B, K, C_out]

        b, c, h, w = x.shape
        x_flat = x.view(b, c, -1).permute(0, 2, 1).contiguous()  # [B, H*W, C]
        weights_t = weights.permute(0, 2, 1)  # [B, C, K]
        output = torch.bmm(x_flat, weights_t)  # [B, H*W, K]
        n_cls = weights_t.shape[2]
        return output.permute(0, 2, 1).contiguous().view(b, n_cls, h, w)
