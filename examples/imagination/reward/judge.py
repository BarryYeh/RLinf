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

"""Judge every episode of a rollout run with one reward model.

An episode succeeds when ``--consecutive`` scores in a row (default: the model's
``consecutive``) are above ``--threshold``;
``success_step`` is the step of the first of them and ``mean_score`` ranks the
successes of a state. Writes ``<model>_judge.jsonl``, which ``export_imagined.py
--labels`` reads, and ``<model>_judge_summary.json`` to ``--rollouts``.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from examples.imagination.reward import MODELS, chosen_model, get_model_class, logger
from examples.imagination.reward.model import BaseRewardModel

from ..common import EPISODE_KEYS, write_jsonl

RECORD_KEYS = ("state_id", "task_id", "trial_id", "task")


def parse_model_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Adds ``--model``, ``--weights``, ``--device`` and the model's own options."""
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument(
        "--weights",
        default=None,
        help="robometer: model id or merged weights (default lerobot/Robometer-4B); "
        "dino: a training output directory; resnet: the world model's resnet_rm.pth.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--consecutive", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    if model_type := chosen_model():
        get_model_class(model_type).add_args(parser)
    args = parser.parse_args()
    if args.consecutive is None:
        args.consecutive = get_model_class(args.model).consecutive
    return args


def success_window(probs: np.ndarray, threshold: float, consecutive: int) -> int:
    """Index of the first score of the first run of ``consecutive`` scores above threshold, or -1."""
    run = 0
    for i, p in enumerate(probs):
        run = run + 1 if p > threshold else 0
        if run == consecutive:
            return i - consecutive + 1
    return -1


def verdict(
    steps: list[int], probs: np.ndarray, threshold: float, consecutive: int, skip: int
) -> dict:
    start = success_window(probs[skip:], threshold, consecutive)
    return {
        "success": start >= 0,
        "success_step": steps[start + skip] if start >= 0 else -1,
        "mean_score": float(probs[skip:].mean()),
    }


def judge_episodes(
    model: BaseRewardModel, paths: list[Path], threshold: float, consecutive: int
) -> list[dict]:
    rows = []
    for path, scores in zip(paths, model.score(paths)):
        with np.load(path) as episode:
            keys = [*RECORD_KEYS, *(k for k in EPISODE_KEYS if k in episode)]
            record = {k: episode[k].item() for k in keys}
        steps, probs = scores.pop("steps"), scores.pop("success_prob")
        rows.append(
            {
                "episode": path.stem,
                **record,
                "steps": steps,
                "success_prob": [float(p) for p in probs],
                **scores,
                **verdict(steps, probs, threshold, consecutive, model.skip),
            }
        )
    return rows


def success_summary(rows: list[dict]) -> dict:
    """Success rate of verdict ``rows``, overall and per task."""
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task_id"]].append(row["success"])
    return {
        "episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "per_task": {
            task: {"episodes": len(v), "success_rate": float(np.mean(v))}
            for task, v in sorted(by_task.items())
        },
    }


def summarize(
    rows: list[dict], model: BaseRewardModel, threshold: float, consecutive: int
) -> dict:
    return {
        "model": model.name,
        **model.describe(),
        "threshold": threshold,
        "consecutive": consecutive,
        **success_summary(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True, help="Directory with episodes/.")
    args = parse_model_args(parser)
    model = get_model_class(args.model).from_args(args)
    rollouts = Path(args.rollouts)
    paths = sorted((rollouts / "episodes").glob("*.npz"))
    logger.info(f"Judging {len(paths)} episodes in {rollouts} with {model.name}")
    rows = judge_episodes(model, paths, args.threshold, args.consecutive)
    write_jsonl(rollouts / f"{model.name}_judge.jsonl", rows)
    summary = summarize(rows, model, args.threshold, args.consecutive)
    (rollouts / f"{model.name}_judge_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
