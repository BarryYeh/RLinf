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

"""Run upstream ``train.py`` (from the upstream repo root) without autograd anomaly mode.

Upstream ``train.py`` turns on ``torch.autograd.set_detect_anomaly(True)`` at import.
Anomaly mode only adds debugging checks; it changes neither the loss nor the
gradients, and turning it off cut a step from 18.3 s to 16.0 s on an RTX PRO 6000.
The Hydra overrides pass through.
"""

import runpy
import sys

import torch

torch.autograd.set_detect_anomaly = lambda *args, **kwargs: None
sys.argv[0] = "train.py"
runpy.run_path("train.py", run_name="__main__")
