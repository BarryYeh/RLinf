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

"""The training pool of the focused-task setup: sim-labeled failure-anchored successes.

Each ``--imagined`` run holds ``all/episodes/*.npz`` and ``all/replay_judge.jsonl`` (sim
labels, ``reward/replay_labels.py``). Of ``--task``'s episodes whose source real episode
failed (``source_success`` false), the sim successes are kept, at most ``--cap`` per state
(random, ``--seed``). ``--out`` gets ``episodes/*.npz`` links and ``labels.jsonl``, which
``export_imagined.py --labels`` reads, and ``selection.json`` with each state's pool,
successes and kept count.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagined", nargs="+", required=True, help="Imagined runs.")
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--cap", type=int, default=16, help="Successes kept per state.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="New output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for run in args.imagined:
        root = Path(run) / "all"
        for line in (root / "replay_judge.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["task_id"] != args.task:
                continue
            path = (root / "episodes" / f"{row['episode']}.npz").resolve()
            with np.load(path) as episode:
                if bool(episode["source_success"]):
                    continue
            row["path"] = str(path)
            rows.append(row)
    names = [row["episode"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError(
            f"Expected unique episode names across {args.imagined}, found "
            f"{len(names) - len(set(names))} repeated; give each run its own samples."
        )

    rng = random.Random(args.seed)
    by_state = defaultdict(list)
    for row in rows:
        by_state[row["state_id"]].append(row)
    kept, counts = [], {}
    for state in sorted(by_state):
        successes = sorted(
            (row for row in by_state[state] if row["success"]),
            key=lambda row: row["episode"],
        )
        rng.shuffle(successes)
        kept += successes[: args.cap]
        counts[state] = {
            "pool": len(by_state[state]),
            "successes": len(successes),
            "kept": min(len(successes), args.cap),
        }

    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=False)
    for row in kept:
        (out / "episodes" / f"{row['episode']}.npz").symlink_to(row["path"])
    with open(out / "labels.jsonl", "w") as f:
        for row in sorted(kept, key=lambda row: row["episode"]):
            f.write(json.dumps({k: v for k, v in row.items() if k != "path"}) + "\n")
    (out / "selection.json").write_text(json.dumps(counts, indent=2))
    print(
        f"{len(rows)} failure-anchored task-{args.task} episodes, "
        f"{sum(row['success'] for row in rows)} sim successes; kept {len(kept)} from "
        f"{sum(c['kept'] > 0 for c in counts.values())}/{len(counts)} states, "
        f"{sum(row['success_step'] for row in kept)} frames"
    )


if __name__ == "__main__":
    main()
