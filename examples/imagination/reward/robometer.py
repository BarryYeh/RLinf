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

"""Robometer-4B: one query per episode over frames 0, ``stride``, ..., the last step.

Needs ``lerobot[robometer]`` (the Robometer venv).
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from examples.imagination.reward import logger
from examples.imagination.reward.model import BaseRewardModel

ROBOMETER = "lerobot/Robometer-4B"


class RobometerRewardModel(BaseRewardModel):
    name = "robometer"
    skip = 1  # the reset frame never shows a success

    def __init__(
        self,
        weights: str | None = None,
        device: str = "cuda",
        stride: int = 8,
        batch_size: int = 4,
    ):
        from lerobot.rewards.robometer import RobometerConfig
        from lerobot.rewards.robometer import RobometerRewardModel as Robometer
        from lerobot.rewards.robometer.modeling_robometer import (
            decode_progress_outputs,
        )
        from lerobot.rewards.robometer.processor_robometer import (
            RobometerEncoderProcessorStep,
        )

        self.weights = weights or ROBOMETER
        self.device, self.stride, self.batch_size = device, stride, batch_size
        self.cfg = RobometerConfig(pretrained_path=self.weights, device=device)
        self.model = Robometer.from_pretrained(self.weights, config=self.cfg)
        self.model = self.model.to(device).eval()
        self.encoder = RobometerEncoderProcessorStep(
            base_model_id=self.cfg.base_model_id,
            use_multi_image=self.cfg.use_multi_image,
            use_per_frame_progress_token=self.cfg.use_per_frame_progress_token,
            max_frames=None,
        )
        self.decode = decode_progress_outputs

    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--stride", type=int, default=8)
        parser.add_argument("--batch-size", type=int, default=4)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "RobometerRewardModel":
        return cls(args.weights, args.device, args.stride, args.batch_size)

    def describe(self) -> dict:
        return {"weights": self.weights, "stride": self.stride}

    @torch.no_grad()
    def score(self, paths: list[Path]) -> list[dict]:
        # A query batches episodes of one length; failure-anchor episodes are shorter.
        by_length = defaultdict(list)
        for i, path in enumerate(paths):
            with np.load(path) as episode:
                by_length[len(episode["actions"])].append(i)
        out: list[dict | None] = [None] * len(paths)
        for _, group in sorted(by_length.items()):
            for start in range(0, len(group), self.batch_size):
                batch = group[start : start + self.batch_size]
                samples, steps = [], []
                for i in batch:
                    with np.load(paths[i]) as episode:
                        num_frames = len(episode["frames"])
                        if (num_frames - 1) % self.stride != 0:
                            raise ValueError(
                                f"Expected {paths[i].name} to have a multiple of "
                                f"stride={self.stride} steps, got {num_frames - 1}."
                            )
                        steps.append(list(range(0, num_frames, self.stride)))
                        samples.append(
                            (episode["frames"][steps[-1]], str(episode["task"].item()))
                        )
                inputs = self.encoder.encode_samples(samples)
                inputs = {
                    k: v.to(self.device) if hasattr(v, "to") else v
                    for k, v in inputs.items()
                }
                progress_logits, success_logits = self.model._compute_rbm_logits(inputs)
                decoded = self.decode(
                    progress_logits,
                    success_logits,
                    is_discrete_mode=self.cfg.use_discrete_progress,
                )
                for i, step, progress, success_prob in zip(
                    batch, steps, decoded["progress_pred"], decoded["success_probs"]
                ):
                    out[i] = {
                        "steps": step,
                        "success_prob": np.asarray(success_prob, dtype=np.float64),
                        "progress": [float(np.clip(p, 0.0, 1.0)) for p in progress],
                    }
                done = sum(o is not None for o in out)
                logger.info(f"{done}/{len(paths)} episodes scored")
        return out
