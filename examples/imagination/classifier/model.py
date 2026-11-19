# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Transformer head over cached DINOv3 clip tokens and one CLIP instruction token."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class HeadConfig:
    frames: int = 8
    tokens_per_frame: int = 65
    feature_dim: int = 384
    text_dim: int = 512
    width: int = 384
    depth: int = 4
    heads: int = 6
    mlp_ratio: int = 4
    dropout: float = 0.1


class SuccessHead(nn.Module):
    """Success logit of a clip ``[B, frames, tokens, feature_dim]`` and its instruction ``[B, text_dim]``.

    Frame tokens get a learned frame embedding and a learned within-frame position
    embedding; the text token gets its own type embedding. A CLS token reads all of
    them through pre-LN transformer blocks.
    """

    def __init__(self, cfg: HeadConfig):
        super().__init__()
        self.cfg = cfg
        self.frame_in = nn.Sequential(
            nn.LayerNorm(cfg.feature_dim), nn.Linear(cfg.feature_dim, cfg.width)
        )
        self.text_in = nn.Sequential(
            nn.LayerNorm(cfg.text_dim), nn.Linear(cfg.text_dim, cfg.width)
        )
        self.frame_embed = nn.Parameter(torch.zeros(cfg.frames, 1, cfg.width))
        self.position_embed = nn.Parameter(
            torch.zeros(1, cfg.tokens_per_frame, cfg.width)
        )
        self.text_embed = nn.Parameter(torch.zeros(1, 1, cfg.width))
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.width))
        for p in (self.frame_embed, self.position_embed, self.text_embed, self.cls):
            nn.init.trunc_normal_(p, std=0.02)
        layer = nn.TransformerEncoderLayer(
            cfg.width,
            cfg.heads,
            cfg.width * cfg.mlp_ratio,
            cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, cfg.depth, norm=nn.LayerNorm(cfg.width), enable_nested_tensor=False
        )
        self.out = nn.Linear(cfg.width, 1)

    def forward(self, clips: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        b, f, t, _ = clips.shape
        if (f, t) != (self.cfg.frames, self.cfg.tokens_per_frame):
            raise ValueError(
                f"Expected clips of {self.cfg.frames} frames x "
                f"{self.cfg.tokens_per_frame} tokens, got {f} x {t}."
            )
        x = self.frame_in(clips) + self.frame_embed + self.position_embed
        text_token = self.text_in(text).unsqueeze(1) + self.text_embed
        x = torch.cat([self.cls.expand(b, -1, -1), text_token, x.flatten(1, 2)], dim=1)
        return self.out(self.blocks(x)[:, 0]).squeeze(-1)
