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

import dataclasses
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.diffusion_policy.frame_history import FrameHistory
from rlinf.models.embodiment.diffusion_policy.scheduler import DDPMScheduler


@dataclass
class FrameDiffusionConfig:
    """Fields of every ``FrameDiffusionPolicy``.

    The policy sees ``n_obs_steps`` main-camera frames spaced ``num_action_chunks``
    env steps apart, predicts ``horizon`` actions and executes the first
    ``num_action_chunks`` of them.
    """

    action_dim: int = 7
    num_action_chunks: int = 8
    horizon: int = 16
    n_obs_steps: int = 2
    action_min: list[float] = field(default_factory=lambda: [-1.0] * 7)
    action_max: list[float] = field(default_factory=lambda: [1.0] * 7)

    resize_shape: Optional[list[int]] = None
    crop_shape: list[int] = field(default_factory=lambda: [224, 224])

    num_train_timesteps: int = 100
    num_inference_steps: int = 100
    clip_sample_range: float = 1.0

    # Derived by rlinf.config for evaluation: rollout calls per episode.
    obs_history_reset_interval: Optional[int] = None

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "FrameDiffusionConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        config = cls(**{k: v for k, v in cfg.items() if k in names})
        config.validate()
        return config

    def validate(self) -> None:
        if self.num_action_chunks > self.horizon:
            raise ValueError(
                f"Expected num_action_chunks <= horizon, got {self.num_action_chunks} "
                f"> {self.horizon}."
            )
        for name in ("action_min", "action_max"):
            if len(getattr(self, name)) != self.action_dim:
                raise ValueError(
                    f"Expected {name} of length action_dim={self.action_dim}, "
                    f"got {len(getattr(self, name))}."
                )
        if self.resize_shape is not None and any(
            c > s for c, s in zip(self.crop_shape, self.resize_shape)
        ):
            raise ValueError(
                f"Expected crop_shape {self.crop_shape} to fit in resize_shape "
                f"{self.resize_shape}."
            )


class FrameDiffusionPolicy(nn.Module, BasePolicy):
    """DDPM action diffusion conditioned on a short history of main-camera frames.

    Subclasses build their networks and implement ``encode_obs`` and ``denoise``.
    Training batches carry ``images`` (uint8 ``[B, n_obs_steps, H, W, 3]``), ``task``
    (``B`` instruction strings) and raw ``actions`` (``[B, horizon, action_dim]``).
    For rollout the policy keeps the previous chunk's frames per batch slot itself,
    because the env worker only returns the last frame of each chunk. Slots must
    therefore map to the same env across calls, and episodes must start every
    ``obs_history_reset_interval`` calls; ``rlinf.config`` enforces both for
    evaluation.
    """

    def __init__(
        self,
        cfg: FrameDiffusionConfig,
        image_mean: tuple[float, ...],
        image_std: tuple[float, ...],
    ):
        super().__init__()
        self.cfg = cfg
        self.noise_scheduler = DDPMScheduler(
            cfg.num_train_timesteps, cfg.clip_sample_range
        )
        self.register_buffer("action_min", torch.tensor(cfg.action_min))
        self.register_buffer("action_max", torch.tensor(cfg.action_max))
        for name, value in (("image_mean", image_mean), ("image_std", image_std)):
            self.register_buffer(
                name, torch.tensor(value).view(1, 3, 1, 1), persistent=False
            )
        self._history = FrameHistory(cfg.n_obs_steps, cfg.obs_history_reset_interval)

    @abstractmethod
    def encode_obs(
        self, images: torch.Tensor, tasks: Optional[list[str]]
    ) -> torch.Tensor:
        """The denoiser condition ``[B, D]`` of ``[B, S, H, W, 3]`` uint8 frames and
        their instructions."""

    @abstractmethod
    def denoise(
        self, sample: torch.Tensor, timesteps: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """The noise predicted in the normalized actions ``[B, horizon, action_dim]``."""

    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        scale = (self.action_max - self.action_min).clamp(min=1e-8)
        return (actions - self.action_min) / scale * 2 - 1

    def unnormalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return (actions + 1) / 2 * (self.action_max - self.action_min) + self.action_min

    def _preprocess(self, images: torch.Tensor, antialias: bool) -> torch.Tensor:
        """``[B, S, H, W, 3]`` uint8 to resized, cropped, normalized ``[B * S, 3, h, w]``."""
        batch_size, num_steps = images.shape[:2]
        x = images.to(self.action_min.device).permute(0, 1, 4, 2, 3).float() / 255.0
        if self.cfg.resize_shape is not None:
            x = F.interpolate(
                x.flatten(0, 1),
                size=tuple(self.cfg.resize_shape),
                mode="bilinear",
                align_corners=False,
                antialias=antialias,
            ).unflatten(0, (batch_size, num_steps))
        return (self._crop(x).flatten(0, 1) - self.image_mean) / self.image_std

    def _crop(self, x: torch.Tensor) -> torch.Tensor:
        """Crop ``[B, S, C, H, W]``, one random window per sample in training."""
        crop_h, crop_w = self.cfg.crop_shape
        height, width = x.shape[-2:]
        if not self.training:
            top, left = (height - crop_h) // 2, (width - crop_w) // 2
            return x[..., top : top + crop_h, left : left + crop_w]
        tops = torch.randint(0, height - crop_h + 1, (x.shape[0],)).tolist()
        lefts = torch.randint(0, width - crop_w + 1, (x.shape[0],)).tolist()
        return torch.stack(
            [
                sample[..., top : top + crop_h, left : left + crop_w]
                for sample, top, left in zip(x, tops, lefts)
            ]
        )

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.SFT:
            return self.sft_forward(**kwargs)
        return super().forward(forward_type=forward_type, **kwargs)

    def sft_forward(self, data: dict[str, Any]) -> dict[str, torch.Tensor]:
        cond = self.encode_obs(data["images"], data.get("task"))
        actions = self.normalize_actions(data["actions"].to(cond.device).float())
        noise = torch.randn_like(actions)
        timesteps = torch.randint(
            0,
            self.cfg.num_train_timesteps,
            (actions.shape[0],),
            device=actions.device,
        )
        noisy_actions = self.noise_scheduler.add_noise(actions, noise, timesteps)
        eps = self.denoise(noisy_actions, timesteps, cond)
        return {"loss": F.mse_loss(eps.float(), noise)}

    def default_forward(self, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__} has no RL training forward; train it with "
            "ForwardType.SFT."
        )

    @torch.no_grad()
    def sample_actions(
        self,
        images: torch.Tensor,
        tasks: Optional[list[str]] = None,
        generator: Optional[torch.Generator] = None,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """Denoise full ``horizon``s of raw actions from frames and instructions.

        Returns ``[B * num_samples, horizon, action_dim]``; the ``num_samples``
        draws for one input are adjacent, and the observation is encoded once.
        """
        cond = self.encode_obs(images, tasks).repeat_interleave(num_samples, dim=0)
        sample = torch.randn(
            (cond.shape[0], self.cfg.horizon, self.cfg.action_dim),
            generator=generator,
            device=cond.device,
        )
        num_steps = self.cfg.num_inference_steps
        for t in self.noise_scheduler.timesteps(num_steps):
            timesteps = torch.full(
                (sample.shape[0],), t, device=sample.device, dtype=torch.long
            )
            eps = self.denoise(sample, timesteps, cond).float()
            sample = self.noise_scheduler.step(eps, t, sample, num_steps, generator)
        return self.unnormalize_actions(sample)

    def reset(self, past_frames: Optional[torch.Tensor] = None) -> None:
        """Forget the frame history of every batch slot.

        Args:
            past_frames: uint8 ``[B, n_obs_steps - 1, H, W, 3]`` frames observed
                before the next call, oldest first, spaced ``num_action_chunks``
                env steps apart; the next call's history then starts from them.
        """
        self._history.reset(past_frames)

    def predict_action_batch(
        self, env_obs: dict[str, Any], mode: str = "eval", **kwargs
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Return ``[B, num_action_chunks, action_dim]`` actions for env observations.

        Args:
            env_obs: RLinf env observations; ``main_images`` (uint8
                ``[B, H, W, 3]``) and ``task_descriptions`` (``B`` strings) are read.
            mode: Rollout mode. Only ``"eval"`` is supported.
            **kwargs: Ignored sampling parameters passed by the rollout worker.
        """
        del kwargs
        if mode != "eval":
            raise NotImplementedError(
                f"{type(self).__name__} rollout supports mode='eval' only, got {mode!r}."
            )
        images = self._history.update(torch.as_tensor(env_obs["main_images"]))
        actions = self.sample_actions(images, env_obs.get("task_descriptions"))
        actions = actions[:, : self.cfg.num_action_chunks].cpu()
        placeholder = torch.zeros(actions.shape[:2])
        result = {
            "prev_logprobs": placeholder,
            "prev_values": placeholder.clone(),
            "forward_inputs": {"action": actions},
        }
        return actions, result
