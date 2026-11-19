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

"""Train a reward model; ``--model`` picks the model and its options."""

import argparse

from examples.imagination.reward import MODELS, chosen_model, get_model_class


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", default="cuda")
    if model_type := chosen_model():
        get_model_class(model_type).add_train_args(parser)
    args = parser.parse_args()
    get_model_class(args.model).train(args)


if __name__ == "__main__":
    main()
