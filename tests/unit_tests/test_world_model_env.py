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

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.envs.sim.world_model import WorldModelEnv, register_backend

SIZE = 8


@register_backend("condition_window_probe")
class ConditionWindowProbe:
    """A backend that records the condition window each reset opens."""

    supports_kir = False
    chunk = 2
    condition_frame_length = 4
    image_size = (SIZE, SIZE)
    opened: dict[int, torch.Tensor] = {}

    def __init__(self, cfg, device):
        del cfg, device

    @staticmethod
    def load_reward_model(cfg):
        return torch.nn.Identity()

    def reward_instructions(self, env):
        return None

    def open_session(self, env_ids, init_frames, init_actions, seeds):
        for env_id, frames in zip(env_ids, init_frames):
            self.opened[int(env_id)] = torch.cat(list(frames), dim=1).cpu()

    def close_session(self, env_ids):
        pass


@register_backend("kir_condition_window_probe")
class KirConditionWindowProbe(ConditionWindowProbe):
    supports_kir = True


def pixel(k: int) -> int:
    return 20 * k + 10


def write_trajectory(path, num_frames: int) -> None:
    frames = [
        {
            "image": np.full((SIZE, SIZE, 3), pixel(k), np.uint8),
            "instruction": "put the bowl on the plate",
            "delta_action": np.zeros(7),
        }
        for k in range(num_frames)
    ]
    np.save(path, np.array(frames, dtype=object), allow_pickle=True)


def condition_window(
    tmp_path, num_frames: int, backend: str = "condition_window_probe", **cfg
) -> tuple[list[int], int]:
    """Pixel value of each condition frame, and of the observed frame, after a reset."""
    write_trajectory(tmp_path / "trajectory.npy", num_frames)
    env = WorldModelEnv(
        OmegaConf.create(
            {
                "backend": backend,
                "initial_image_path": str(tmp_path),
                "seed": 0,
                "auto_reset": False,
                "ignore_terminations": True,
                "use_fixed_reset_state_ids": False,
                "group_size": 1,
                "video_cfg": {"save_video": False},
                **cfg,
            }
        ),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
    )
    obs, _ = env.reset(episode_indices=np.array([0]))
    window = ConditionWindowProbe.opened[0]
    values = ((window[0, :, 0, 0] + 1) / 2 * 255).round().int().tolist()
    return values, int(obs["main_images"][0, 0, 0, 0])


def test_condition_window_repeats_the_first_frame_by_default(tmp_path):
    values, observed = condition_window(tmp_path, num_frames=6)
    assert values == [pixel(0)] * 4
    assert abs(observed - pixel(0)) <= 1


def test_init_history_fills_the_window_with_the_frames_before_the_start(tmp_path):
    values, observed = condition_window(
        tmp_path, num_frames=6, condition_on_init_history=True
    )
    assert values == [pixel(2), pixel(3), pixel(4), pixel(5)]
    assert abs(observed - pixel(5)) <= 1


@pytest.mark.parametrize("start_step", [0, 1, 2, 3])
def test_a_start_near_the_reset_repeats_the_reset_frame(tmp_path, start_step):
    values, observed = condition_window(
        tmp_path, num_frames=start_step + 1, condition_on_init_history=True
    )
    window = [max(k, 0) for k in range(start_step - 3, start_step + 1)]
    assert values == [pixel(k) for k in window]
    assert abs(observed - pixel(start_step)) <= 1


def test_init_history_rejects_kir_condition_frames(tmp_path):
    with pytest.raises(ValueError, match="condition_on_init_history"):
        condition_window(
            tmp_path,
            num_frames=2,
            backend="kir_condition_window_probe",
            condition_on_init_history=True,
        )
