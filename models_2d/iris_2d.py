"""2D MASS/Iris in-context segmentation model for 2D RGB intraoral images.

Direct 2D adaptation of `Stanford-AIMI/MASS` `models/iris.py`, keeping the
original channel hierarchy `[32, 64, 128, 256, 512]`, 4 downsampling stages
(strides 1, 2, 4, 8, 16), 3 prior fusion stages (`x5, x4, x3`), and the
sub-pixel task encoding + dynamic classifier pipeline.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from .decoder_2d import UNet_Decoder2D
from .encoder_2d import UNet_Encoder2D
from .fusion_2d import HierarchyPriorClassifier2D
from .task_encoding_2d import TaskEncodingLayer_SubPixel2D


class Iris2D(nn.Module):
    """2D Iris model for mask-guided self-supervised pretraining on 2D RGB images."""

    def __init__(
        self,
        in_ch: int = 3,
        base_ch: Optional[int] = None,
        channels: Optional[List[int]] = (32, 64, 128, 256, 512),
        scale: List[int] = (2, 2, 2, 2),
        kernel_size: List[int] = (3, 3, 3, 3, 3),
        block: str = "BasicBlock",
        num_block: List[int] = (2, 2, 2, 2),
        pool: bool = True,
        norm: str = "in",
        tn: int = 73,
        num_prior_stage: int = 3,
        task_query_num: int = 10,
        input_size: int = 448,
        ema_moment: float = 0.99,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.ema_moment = ema_moment
        self.num_prior_stage = num_prior_stage
        self.input_size = input_size

        if channels is None:
            if base_ch is None:
                raise ValueError("Either 'channels' or 'base_ch' must be provided")
            channels = [base_ch, 2 * base_ch, 4 * base_ch, 8 * base_ch, 16 * base_ch]
        else:
            channels = list(channels)
            if len(channels) != 5:
                raise ValueError(f"'channels' must have 5 values, got {len(channels)}")
        self.channels = channels

        self.encoder = UNet_Encoder2D(
            in_ch=in_ch,
            block=block,
            scale=scale,
            num_block=num_block,
            pool=pool,
            norm=norm,
            kernel_size=kernel_size,
            channels=channels,
        )

        self.decoder = UNet_Decoder2D(
            in_ch=in_ch,
            block=block,
            scale=scale,
            num_block=num_block,
            norm=norm,
            kernel_size=kernel_size,
            num_prior_stage=num_prior_stage,
            channels=channels,
            use_checkpoint=use_checkpoint,
        )

        self.task_embedding = nn.ModuleList()
        for i in range(num_prior_stage):
            dim = channels[4 - i]
            self.register_buffer(
                f"task_prior_{i}",
                nn.init.xavier_uniform_(torch.zeros(tn, task_query_num + 1, dim)),
            )
            self.task_embedding.append(
                TaskEncodingLayer_SubPixel2D(
                    dim,
                    dim,
                    block_num=2,
                    task_query_num=task_query_num,
                    scale=2 ** (4 - i),
                    input_size=input_size,
                    use_checkpoint=use_checkpoint,
                )
            )

        self.out = HierarchyPriorClassifier2D(
            sum(channels[4 - i] for i in range(num_prior_stage)),
            channels[0],
        )

    def forward(
        self,
        tgt_img: torch.Tensor,
        ref_img: Optional[torch.Tensor] = None,
        ref_lab: Optional[torch.Tensor] = None,
        tgt_idx: Optional[torch.Tensor] = None,
        update_buffer: bool = False,
        output_prior: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor], List]]:
        tgt_feat_list = self.encoder(tgt_img)

        if ref_img is not None and ref_lab is not None:
            ref_feat_list = self.encoder(ref_img)
            if output_prior:
                prior_list, te_details = self.encode_visual_prior(
                    ref_feat_list[: self.num_prior_stage], ref_lab, output_debug=True
                )
            else:
                prior_list = self.encode_visual_prior(ref_feat_list[: self.num_prior_stage], ref_lab)
        else:
            prior_list = self.get_visual_prior_from_buffer(tgt_idx)

        if update_buffer and tgt_idx is not None:
            self.ema_update_prior_token(prior_list, tgt_idx)

        output, posterior_list = self.decoder(tgt_feat_list, prior_list)
        output = self.out(output, posterior_list)

        if output_prior:
            return output, prior_list, te_details
        return output

    def forward_with_encoded_prior(
        self, tgt_img: torch.Tensor, encoded_prior_list: List[torch.Tensor]
    ) -> torch.Tensor:
        tgt_feat_list = self.encoder(tgt_img)
        output, posterior_list = self.decoder(tgt_feat_list, encoded_prior_list)
        return self.out(output, posterior_list)

    def get_visual_prior_from_buffer(self, tgt_idx: torch.Tensor) -> List[torch.Tensor]:
        return [getattr(self, f"task_prior_{i}")[tgt_idx] for i in range(self.num_prior_stage)]

    def ema_update_prior_token(self, prior_list: List[torch.Tensor], tgt_idx: torch.Tensor) -> None:
        for i, prior in enumerate(prior_list):
            current_prior = getattr(self, f"task_prior_{i}")
            for j, tgt in enumerate(tgt_idx):
                valid_idx = tgt >= 0
                valid_tgt = tgt[valid_idx]
                current_prior[valid_tgt] = (
                    current_prior[valid_tgt] * self.ema_moment
                    + (1 - self.ema_moment) * prior[j, valid_idx, :].detach()
                )
            self.register_buffer(f"task_prior_{i}", current_prior)

    def encode_image_feature(self, image: torch.Tensor) -> List[torch.Tensor]:
        feat_list = self.encoder(image)
        return list(feat_list[: self.num_prior_stage])

    def encode_visual_prior(
        self,
        ref_feat_list: List[torch.Tensor],
        ref_lab: torch.Tensor,
        output_debug: bool = False,
    ):
        visual_prior_token_list = []
        te_details = None
        for i, ref_feat in enumerate(ref_feat_list):
            if output_debug:
                token, te_details = self.task_embedding[i](ref_feat, ref_lab, output_debug=True)
            else:
                token = self.task_embedding[i](ref_feat, ref_lab)
            visual_prior_token_list.append(token)
        if output_debug:
            return visual_prior_token_list, te_details
        return visual_prior_token_list

    def encode_dense_feature(self, img: torch.Tensor, ref_lab: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat_list = self.encoder(img)
        if ref_lab is None:
            b, _, h, w = img.shape
            ref_lab = torch.ones(b, 1, h, w, device=img.device, dtype=img.dtype)
        else:
            ref_lab = ref_lab.contiguous()
        prior_list = self.encode_visual_prior(feat_list[: self.num_prior_stage], ref_lab)
        dense_feature, _ = self.decoder(feat_list, prior_list)
        return dense_feature
