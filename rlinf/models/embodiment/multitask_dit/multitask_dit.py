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

from dataclasses import dataclass

import torch
import torch.nn as nn

from rlinf.models.embodiment.diffusion_policy.base import (
    FrameDiffusionConfig,
    FrameDiffusionPolicy,
)
from rlinf.models.embodiment.multitask_dit import modules
from rlinf.models.embodiment.multitask_dit.modules import DiffusionTransformer

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class MultitaskDiTConfig(FrameDiffusionConfig):
    """Language-conditioned diffusion transformer, following LeRobot's ``MultiTaskDiTPolicy``.

    It has no proprio state, so it runs unchanged in LIBERO and in the world model.
    """

    horizon: int = 32

    vision_encoder_name: str = "openai/clip-vit-base-patch16"
    text_encoder_name: str = "openai/clip-vit-base-patch16"
    vision_encoder_lr_multiplier: float = 0.1

    hidden_dim: int = 768
    num_layers: int = 8
    num_heads: int = 12
    dropout: float = 0.1
    timestep_embed_dim: int = 256
    rope_base: float = 10000.0

    def validate(self) -> None:
        super().validate()
        if self.hidden_dim % self.num_heads != 0 or (
            self.hidden_dim // self.num_heads % 2 != 0
        ):
            raise ValueError(
                f"Expected hidden_dim divisible by num_heads into an even head size "
                f"for RoPE, got hidden_dim={self.hidden_dim}, "
                f"num_heads={self.num_heads}."
            )


class MultitaskDiTPolicy(FrameDiffusionPolicy):
    """A diffusion transformer on CLIP features of the frames and the instruction.

    The CLIP vision encoder trains at ``vision_encoder_lr_multiplier`` times the base
    learning rate; the CLIP text encoder is frozen and only its projection trains.
    """

    def __init__(self, cfg: MultitaskDiTConfig):
        super().__init__(cfg, _CLIP_MEAN, _CLIP_STD)
        self.vision_encoder, self.text_encoder, self.tokenizer = (
            modules.load_clip_encoders(cfg.vision_encoder_name, cfg.text_encoder_name)
        )
        image_size = self.vision_encoder.config.image_size
        if list(cfg.crop_shape) != [image_size, image_size]:
            raise ValueError(
                f"Expected crop_shape [{image_size}, {image_size}], the input size of "
                f"{cfg.vision_encoder_name}, got {list(cfg.crop_shape)}."
            )
        self.text_encoder.requires_grad_(False)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, cfg.hidden_dim)
        vision_dim = self.vision_encoder.config.hidden_size
        self.dit = DiffusionTransformer(
            action_dim=cfg.action_dim,
            horizon=cfg.horizon,
            cond_dim=vision_dim * cfg.n_obs_steps + cfg.hidden_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            timestep_embed_dim=cfg.timestep_embed_dim,
            rope_base=cfg.rope_base,
        )
        # Read by the FSDP optimizer builder; matched against parameter names.
        self.lr_multipliers = {"vision_encoder.": cfg.vision_encoder_lr_multiplier}

    def _encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """``[B, S, H, W, 3]`` uint8 to the CLS features ``[B, S * D]``."""
        x = self._preprocess(images, antialias=True)
        # LeRobot conditions on the CLS token before the final layer norm.
        cls = self.vision_encoder(pixel_values=x).last_hidden_state[:, 0]
        return cls.reshape(images.shape[0], -1)

    def _encode_tasks(self, tasks: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            list(tasks), padding=True, truncation=True, return_tensors="pt"
        ).to(self.action_min.device)
        with torch.no_grad():
            features = self.text_encoder(**tokens).pooler_output
        return self.text_proj(features)

    def encode_obs(self, images: torch.Tensor, tasks: list[str]) -> torch.Tensor:
        """The frames' CLS features and the instruction features, ``[B, S * D + hidden_dim]``."""
        if len(tasks) != images.shape[0]:
            raise ValueError(
                f"Expected one instruction per sample, got {len(tasks)} for "
                f"{images.shape[0]} samples."
            )
        image_features = self._encode_images(images)
        task_features = self._encode_tasks(tasks).to(image_features.dtype)
        return torch.cat([image_features, task_features], dim=-1)

    def denoise(
        self, sample: torch.Tensor, timesteps: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        return self.dit(sample, timesteps, cond)
