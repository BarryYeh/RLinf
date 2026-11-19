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

"""Reward models that judge real and imagined LIBERO-Spatial episodes.

Run the entry points from the repository root, e.g.
``python -m examples.imagination.reward.judge --model dino --weights <run> --rollouts <dir>``.
"""

import argparse
import logging
from importlib import import_module
from typing import Any

# The Robometer venv cannot import rlinf.
logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

_REWARD_MODEL_IMPORTS = {
    "robometer": ("examples.imagination.reward.robometer", "RobometerRewardModel"),
    "dino": ("examples.imagination.reward.dino", "DinoRewardModel"),
    "resnet": ("examples.imagination.reward.resnet", "ResnetRewardModel"),
}
MODELS = tuple(_REWARD_MODEL_IMPORTS)


def get_model_class(model_type: str) -> Any:
    if model_type not in _REWARD_MODEL_IMPORTS:
        raise ValueError(f"Expected a reward model in {MODELS}, got {model_type!r}.")
    module_name, class_name = _REWARD_MODEL_IMPORTS[model_type]
    return getattr(import_module(module_name), class_name)


def get_model(model_type: str, **cfg: Any) -> Any:
    return get_model_class(model_type)(**cfg)


def chosen_model() -> str | None:
    """The command line's ``--model``, read before the model adds its own options."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", choices=MODELS)
    return parser.parse_known_args()[0].model
