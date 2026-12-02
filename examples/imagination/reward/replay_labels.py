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

"""Label each imagined episode with the simulator's verdict on its replay.

``--replay`` is a ``collect_rollouts.py --replay-actions <rollouts> --prefix-real``
run (all its parts, or a directory linking their episodes): each replay runs its
source's real actions up to ``anchor_step``, then the imagined ones, from the same
init state. An imagined episode succeeds when the goal check holds at any replayed
step after ``anchor_step``; ``success_step`` is the imagined frame where it first
holds, or -1. The source's own steps don't count, so the label describes only what
the imagined actions did.

Writes ``replay_judge.jsonl`` to ``--rollouts`` in ``reward/judge.py``'s format, so
``export_imagined.py --labels`` reads it like a judge's verdicts, and
``replay_judge_summary.json`` with the success rate overall and per task.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from examples.imagination.reward import logger
from examples.imagination.reward.data import write_jsonl

RECORD_KEYS = ("state_id", "task_id", "trial_id", "task", "sample", "anchor_step")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True, help="imagine_rollouts.py run.")
    parser.add_argument(
        "--replay", required=True, help="Its collect_rollouts.py --prefix-real replay."
    )
    parser.add_argument(
        "--max-prefix-diff",
        type=int,
        default=0,
        help="Largest pixel difference allowed between a replay's prefix and its "
        "real source; a larger one means the replay left the source's trajectory.",
    )
    return parser.parse_args()


def label(imagined: Path, replayed: Path, max_prefix_diff: int) -> dict:
    with np.load(imagined) as episode:
        row = {"episode": imagined.stem}
        row.update({k: episode[k].item() for k in RECORD_KEYS})
        length = len(episode["actions"])
    with np.load(replayed) as replay:
        diff = int(replay["prefix_max_diff"])
        checks = replay["step_success"]
    anchor = row["anchor_step"]
    if diff > max_prefix_diff:
        raise ValueError(
            f"Expected {replayed.name}'s prefix within {max_prefix_diff} grey levels "
            f"of its source, found {diff}."
        )
    if len(checks) != anchor + length:
        raise ValueError(
            f"Expected {anchor} source and {length} imagined steps in "
            f"{replayed.name}, found {len(checks)} in all."
        )
    # checks[t] is the goal check after step t, i.e. at frame t + 1.
    hits = np.flatnonzero(checks[anchor:])
    row["success"] = bool(len(hits))
    row["success_step"] = int(hits[0]) + 1 if len(hits) else -1
    row["prefix_max_diff"] = diff
    return row


def main() -> None:
    args = parse_args()
    rollouts, replay = Path(args.rollouts), Path(args.replay)
    paths = sorted((rollouts / "episodes").glob("*.npz"))
    missing = [p.name for p in paths if not (replay / "episodes" / p.name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Expected a replay of every episode of {rollouts} in {replay}, "
            f"{len(missing)} missing, e.g. {missing[:3]}."
        )
    rows = [label(p, replay / "episodes" / p.name, args.max_prefix_diff) for p in paths]
    write_jsonl(rollouts / "replay_judge.jsonl", rows)
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task_id"]].append(row["success"])
    summary = {
        "model": "replay",
        "replay": str(replay.resolve()),
        "episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "per_task": {
            task: {"episodes": len(v), "success_rate": float(np.mean(v))}
            for task, v in sorted(by_task.items())
        },
    }
    (rollouts / "replay_judge_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
