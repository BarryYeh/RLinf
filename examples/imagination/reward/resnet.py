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

"""The OpenSora world model's ResNet reward model: one success probability per frame.

The world-model env calls a step a success when its frame scores above 0.5; judge
with ``--consecutive 1`` to match it. Needs ``opensora`` (the OpenSora venv).
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from examples.imagination.reward.model import BaseRewardModel


class ResnetRewardModel(BaseRewardModel):
    name = "resnet"

    def __init__(
        self,
        weights: str,
        device: str = "cuda",
        stride: int = 1,
        batch_size: int = 256,
    ):
        """``weights`` is the world model's ``resnet_rm.pth``."""
        from opensora.models.reward_model.resnet_rm import RewModel

        if not weights:
            raise ValueError("Expected --weights, a resnet_rm.pth, for resnet.")
        self.weights = str(Path(weights).resolve())
        self.device, self.stride, self.batch_size = device, stride, batch_size
        self.net = RewModel(from_pretrained=self.weights).net.to(device).eval()

    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--stride", type=int, default=1)
        parser.add_argument("--batch-size", type=int, default=256)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ResnetRewardModel":
        return cls(args.weights, args.device, args.stride, args.batch_size)

    def describe(self) -> dict:
        return {"weights": self.weights, "stride": self.stride}

    @torch.no_grad()
    def score(self, paths: list[Path]) -> list[dict]:
        out = []
        for path in paths:
            with np.load(path) as episode:
                frames = episode["frames"]
            steps = list(range(self.stride, len(frames), self.stride))
            frames = torch.from_numpy(frames[steps])
            probs = []
            for batch in frames.split(self.batch_size):
                x = batch.to(self.device).permute(0, 3, 1, 2).float() / 127.5 - 1.0
                probs.append(self.net(x).squeeze(1).float().cpu())
            out.append(
                {
                    "steps": steps,
                    "success_prob": torch.cat(probs).numpy().astype(np.float64),
                }
            )
        return out
