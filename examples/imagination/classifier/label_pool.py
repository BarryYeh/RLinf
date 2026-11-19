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

"""Pick imagined episodes for human labeling and render them as mp4.

Each ``--source tag=<imagined run>=<replay run>`` names an imagined run (with
``robometer_judge.jsonl``) and its replay test (``collect_rollouts.py
--replay-actions``). Episodes where Robometer and the replay disagree come first,
then agreements, both taken round-robin over tasks in a seeded random order, until
``--num`` episodes are picked from that source; ``--keys`` picks a given list instead.

Writes to ``--out``: ``videos/<tag>__<episode>.mp4``, ``pool.json`` (what the
labeling page shows: no verdicts, so labels stay blind) and ``pool_meta.jsonl``
(the Robometer and replay verdicts of each picked episode). Rerunning with a new
source appends to the pool and keeps the existing entries and their order.
"""

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio
import numpy as np

from rlinf.utils.logging import get_logger

logger = get_logger()

FPS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="'tag=<imagined run>=<replay run>'; repeat for several runs.",
    )
    parser.add_argument("--num", type=int, default=200, help="Episodes per source.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--keys",
        default=None,
        help="A JSON list of '<tag>/<episode>' keys to pick instead of the "
        "disagreement-first order, e.g. a random evaluation sample.",
    )
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def replay_success(replay_run: Path) -> dict[str, bool]:
    """Sim success of every replayed episode, by episode name."""
    out = {}
    for path in sorted((replay_run / "all" / "episodes").glob("*.npz")) or sorted(
        (replay_run / "episodes").glob("*.npz")
    ):
        with np.load(path) as episode:
            out[path.stem] = bool(episode["success"])
    if not out:
        raise FileNotFoundError(
            f"Expected replayed episodes in {replay_run}, found none."
        )
    return out


def round_robin(rows: list[dict], rng: random.Random) -> list[dict]:
    """Rows interleaved over tasks, each task's rows in a random order."""
    by_task: dict[int, list[dict]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)
    for group in by_task.values():
        rng.shuffle(group)
    ordered = []
    while any(by_task.values()):
        for task in sorted(by_task):
            if by_task[task]:
                ordered.append(by_task[task].pop())
    return ordered


def render(npz: str, video: str) -> None:
    with np.load(npz) as episode:
        frames = episode["frames"]
    imageio.mimwrite(
        video, frames, fps=FPS, codec="libx264", quality=9, pixelformat="yuv420p"
    )


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    pool_path = out / "pool.json"
    pool = json.loads(pool_path.read_text()) if pool_path.exists() else []
    known = {entry["key"] for entry in pool}
    wanted = set(json.loads(Path(args.keys).read_text())) if args.keys else None
    meta = []

    for spec in args.source:
        tag, imagined, replay = spec.split("=")
        imagined, replay = Path(imagined), Path(replay)
        judged = load_jsonl(imagined / "robometer_judge.jsonl")
        replayed = replay_success(replay)
        rows = []
        for row in judged:
            if row["episode"] not in replayed:
                raise KeyError(
                    f"Expected a replay of {row['episode']} in {replay}, found none."
                )
            rows.append(
                {
                    "key": f"{tag}/{row['episode']}",
                    "run": tag,
                    "episode": row["episode"],
                    "task_id": row["task_id"],
                    "task": row["task"],
                    "robometer_success": bool(row["success"]),
                    "robometer_success_step": row["success_step"],
                    "replay_success": replayed[row["episode"]],
                }
            )
        rows = [r for r in rows if r["key"] not in known]
        rng = random.Random(f"{args.seed}-{tag}")
        disagree = [r for r in rows if r["robometer_success"] != r["replay_success"]]
        agree = [r for r in rows if r["robometer_success"] == r["replay_success"]]
        if wanted is not None:
            picked = [r for r in rows if r["key"] in wanted]
        else:
            picked = (round_robin(disagree, rng) + round_robin(agree, rng))[: args.num]
        rng.shuffle(picked)
        logger.info(
            f"{tag}: {len(disagree)} disagreements, {len(agree)} agreements; picked "
            f"{sum(r['robometer_success'] != r['replay_success'] for r in picked)} "
            f"disagreements of {len(picked)}"
        )
        for row in picked:
            npz = imagined / "episodes" / f"{row['episode']}.npz"
            video = f"videos/{tag}__{row['episode']}.mp4"
            with np.load(npz) as episode:
                num_frames = len(episode["frames"])
            pool.append(
                {
                    "key": row["key"],
                    "run": tag,
                    "episode": row["episode"],
                    "npz": str(npz.resolve()),
                    "task_id": row["task_id"],
                    "task": row["task"],
                    "num_frames": num_frames,
                    "fps": FPS,
                    "video": video,
                }
            )
            meta.append(row)

    jobs = [
        (e["npz"], str(out / e["video"]))
        for e in pool
        if not (out / e["video"]).exists()
    ]
    if jobs:
        with ProcessPoolExecutor(args.workers) as executor:
            list(executor.map(render, *zip(*jobs)))
    logger.info(f"Rendered {len(jobs)} videos")
    pool_path.write_text(json.dumps(pool, indent=1))
    with open(out / "pool_meta.jsonl", "a") as f:
        for row in meta:
            f.write(json.dumps(row) + "\n")
    logger.info(f"Pool has {len(pool)} episodes: {pool_path}")


if __name__ == "__main__":
    main()
