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

from typing import Optional

import torch


class FrameHistory:
    """Per-slot history of the last ``n_obs_steps`` frames across rollout calls.

    The env worker returns only the last frame of each action chunk, so a policy
    that conditions on several frames keeps them itself, keyed by batch slot. A
    slot must map to the same env across calls, and a new episode must start every
    ``reset_interval`` calls (``None`` never resets): a fresh history repeats the
    current frame, unless ``reset`` was given the frames before it.
    """

    def __init__(self, n_obs_steps: int, reset_interval: Optional[int] = None):
        self.n_obs_steps = n_obs_steps
        self.reset_interval = reset_interval
        self.reset()

    def reset(self, past: Optional[torch.Tensor] = None) -> None:
        """Forget the frames of every slot.

        Args:
            past: ``[B, n_obs_steps - 1, H, W, 3]`` frames, oldest first, that the
                next update's frames follow, for an episode that starts mid-way.
        """
        if past is not None and past.shape[1] != self.n_obs_steps - 1:
            raise ValueError(
                f"Expected {self.n_obs_steps - 1} past frames per slot, got "
                f"{past.shape[1]}."
            )
        self._frames: Optional[torch.Tensor] = None
        self._past = past
        self._num_calls = 0

    def update(self, frames: torch.Tensor) -> torch.Tensor:
        """Append ``[B, H, W, 3]`` frames and return the ``[B, S, H, W, 3]`` history."""
        if self._past is not None:
            if self._past.shape[0] != frames.shape[0]:
                raise ValueError(
                    f"Expected frames for the {self._past.shape[0]} slots given to "
                    f"reset, got {frames.shape[0]}."
                )
            past = self._past.to(device=frames.device, dtype=frames.dtype)
            self._frames = torch.cat([past, frames.unsqueeze(1)], dim=1)
            self._past = None
        elif (
            self._frames is None
            or self._frames.shape[0] != frames.shape[0]
            or (
                self.reset_interval is not None
                and self._num_calls % self.reset_interval == 0
            )
        ):
            self._frames = frames.unsqueeze(1).repeat(1, self.n_obs_steps, 1, 1, 1)
        else:
            self._frames = torch.cat([self._frames[:, 1:], frames.unsqueeze(1)], dim=1)
        self._num_calls += 1
        return self._frames
