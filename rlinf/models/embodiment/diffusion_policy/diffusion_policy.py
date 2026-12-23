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

from dataclasses import dataclass, field
from typing import Optional

import torch

from rlinf.models.embodiment.diffusion_policy.base import (
    FrameDiffusionConfig,
    FrameDiffusionPolicy,
)
from rlinf.models.embodiment.diffusion_policy.modules import (
    ConditionalUnet1d,
    RgbEncoder,
)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DiffusionPolicyConfig(FrameDiffusionConfig):
    """Image-only diffusion policy, following LeRobot's ``DiffusionPolicy``."""

    resize_shape: Optional[list[int]] = field(default_factory=lambda: [128, 128])
    crop_shape: list[int] = field(default_factory=lambda: [116, 116])
    spatial_softmax_num_keypoints: int = 32

    down_dims: list[int] = field(default_factory=lambda: [512, 1024, 2048])
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True

    def validate(self) -> None:
        super().validate()
        downsample = 2 ** (len(self.down_dims) - 1)
        if self.horizon % downsample != 0:
            raise ValueError(
                f"Expected horizon divisible by {downsample} for down_dims "
                f"{self.down_dims}, got {self.horizon}."
            )


class DiffusionPolicy(FrameDiffusionPolicy):
    """A 1D UNet denoiser on ResNet features of the frames; it ignores instructions."""

    def __init__(self, cfg: DiffusionPolicyConfig):
        super().__init__(cfg, _IMAGENET_MEAN, _IMAGENET_STD)
        self.encoder = RgbEncoder(cfg.crop_shape, cfg.spatial_softmax_num_keypoints)
        self.unet = ConditionalUnet1d(
            action_dim=cfg.action_dim,
            global_cond_dim=self.encoder.feature_dim * cfg.n_obs_steps,
            down_dims=cfg.down_dims,
            kernel_size=cfg.kernel_size,
            n_groups=cfg.n_groups,
            diffusion_step_embed_dim=cfg.diffusion_step_embed_dim,
            use_film_scale_modulation=cfg.use_film_scale_modulation,
        )

    def encode_obs(
        self, images: torch.Tensor, tasks: Optional[list[str]] = None
    ) -> torch.Tensor:
        """The UNet's global condition ``[B, S * D]`` of the frames."""
        del tasks
        x = self._preprocess(images, antialias=False)
        return self.encoder(x).reshape(images.shape[0], -1)

    def denoise(
        self, sample: torch.Tensor, timesteps: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        return self.unet(sample, timesteps, cond)
