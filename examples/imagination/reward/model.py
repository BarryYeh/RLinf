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

"""Interface every reward model implements."""

import argparse
from abc import ABC, abstractmethod
from pathlib import Path


class BaseRewardModel(ABC):
    """Scores episodes (``episodes/*.npz``) with success probabilities at env steps.

    ``name`` names the verdict file ``<name>_judge.jsonl``; the first ``skip``
    scores of an episode are outside its success window; ``consecutive`` is the
    default number of scores in a row above the threshold that make a success.
    """

    name: str
    skip: int = 0
    consecutive: int = 3

    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser) -> None:
        """Options of ``from_args`` beyond ``--weights`` and ``--device``."""

    @classmethod
    @abstractmethod
    def from_args(cls, args: argparse.Namespace) -> "BaseRewardModel":
        pass

    @abstractmethod
    def describe(self) -> dict:
        """What a verdict summary records about the model."""

    @abstractmethod
    def score(self, paths: list[Path]) -> list[dict]:
        """One ``{"steps", "success_prob", ...}`` per episode, in order of ``paths``."""

    @classmethod
    def add_train_args(cls, parser: argparse.ArgumentParser) -> None:
        raise NotImplementedError(f"{cls.name} has no training entry point.")

    @classmethod
    def train(cls, args: argparse.Namespace) -> None:
        raise NotImplementedError(f"{cls.name} has no training entry point.")
