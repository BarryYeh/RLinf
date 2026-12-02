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

"""Export real and imagined episodes as Robometer (RBM) training data.

Episodes, labels and the split by init state come from the reward classifier's
table (``classifier.data.build_episodes``). Imagined episodes are the labeled ones:
Robometer and the LIBERO replay agree, or a human labeled them. Train and val each
hold as many real as imagined episodes: per task, the real ones are subsampled to
the imagined count, keeping real's own failure share in that task.

Each episode is stored as ``--frames`` frames spaced evenly over a span, in the
orientation ``robometer_judge.py`` feeds. Failures keep their whole episode. A
success keeps frames after its first success frame (the sim's for real episodes, the
replay's for auto-labeled imagined ones, the marked frame for human-labeled ones),
which lands on stored frame ``success_index``.

Upstream labels a frame success when its progress, ``(i - start) / (int(c * N) - start
- 1)`` capped at 1 over a segment of the stored frames, reaches the dataset's success
cutoff ``c``. With ``c = SUCCESS_CUTOFF`` a segment from stored frame 0 is labeled
success exactly from ``success_index`` on; a segment that starts later is labeled from
up to ``(1 - c) * start`` frames after it, never before. The cutoff file is written
next to the data so training reads the same ``c``. No ``partial_success`` is written,
so the upstream sampler pairs every failure, as the rejected video, with a success of
the same task.

Writes the processed-dataset cache that upstream ``train.py`` reads from
``ROBOMETER_PROCESSED_DATASETS_PATH``: ``<out>/processed/rlinf_libero_<split>/``
with ``processed_dataset/``, ``index_mappings.json``, ``dataset_info.json`` and
``frames/*.npz``. Also writes ``<out>/selection.jsonl`` (one row per exported
episode) and ``<out>/export_summary.json``. Runs in the upstream venv, with the
RLinf repository root on ``PYTHONPATH``.
"""

import argparse
import datetime
import json
import logging
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from examples.imagination.classifier.data import Episode, build_episodes, load_sources

logger = logging.getLogger(__name__)

DATA_SOURCES = {"real": "rlinf_libero_real", "imagined": "rlinf_libero_imagined"}
SPLITS = ("train", "val")
SUCCESS_CUTOFF = 0.8
DEFAULT_SOURCES = (
    "/home/feng-en.yeh/datastorage/runs/imagination/reward_classifier/sources.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", default=DEFAULT_SOURCES)
    parser.add_argument("--out", required=True, help="Run root of the fine-tune.")
    parser.add_argument("--frames", type=int, default=32, help="Frames per episode.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def success_frame(e: Episode, sources: dict) -> int:
    """First success frame of a success; -1 for a failure."""
    if not e.success:
        return -1
    if e.kind == "real" or e.label_source == "human":
        step = e.success_step
    else:
        replay = Path(sources["imagined"][e.tag]["replay"]) / "episodes"
        with np.load(replay / f"{e.episode}.npz") as z:
            step = int(z["first_success_step"])
    if step <= 0:
        raise ValueError(
            f"Expected a success frame > 0 for {e.kind} {e.key}, got {step}."
        )
    return step


def success_index(num_frames: int, cutoff: float = SUCCESS_CUTOFF) -> int:
    """First stored frame upstream labels success in a segment from stored frame 0."""
    denominator = max(1, int(cutoff * num_frames) - 1)
    return next(i for i in range(num_frames) if min(1.0, i / denominator) >= cutoff)


def span(success: int, last: int, num_frames: int) -> tuple[float, float]:
    """First and last episode frame to store; a success lands on ``success_index``.

    The span ends at ``last`` when the episode is too short to hold the frames after
    the success; it then starts later instead.
    """
    if success < 0:
        return 0.0, float(last)
    k, n = success_index(num_frames), num_frames - 1
    end = min(float(last), n * success / k)
    return (n * success - k * end) / (n - k), end


def balance(
    real: list[Episode], imagined: list[Episode], rng: random.Random
) -> list[Episode]:
    """Per task, as many real episodes as imagined ones, at real's failure share."""
    out = []
    for task, n in sorted(Counter(e.task_id for e in imagined).items()):
        pool = [e for e in real if e.task_id == task]
        fails = [e for e in pool if not e.success]
        succs = [e for e in pool if e.success]
        if n > len(pool):
            raise ValueError(
                f"Expected at most {len(pool)} imagined episodes in task {task} to match "
                f"the real ones, found {n}."
            )
        n_fail = min(len(fails), round(n * len(fails) / len(pool)))
        out += rng.sample(fails, n_fail) + rng.sample(succs, n - n_fail)
    return out


def write_frames(job: tuple[str, int, int, str]) -> tuple[tuple[int, ...], list[int]]:
    src, success, num_frames, dst = job
    if Path(dst).exists():
        with np.load(dst) as z:
            return tuple(int(s) for s in z["shape"]), z["steps"].tolist()
    with np.load(src) as z:
        frames = z["frames"]
    start, end = span(success, len(frames) - 1, num_frames)
    idx = np.linspace(start, end, num_frames).round().astype(int)
    clip = np.ascontiguousarray(frames[idx])
    tmp = dst + ".tmp.npz"
    np.savez_compressed(
        tmp, frames=clip, shape=clip.shape, num_frames=len(clip), steps=idx
    )
    Path(tmp).rename(dst)
    return clip.shape, idx.tolist()


def index_mappings(rows: list[dict]) -> dict:
    """The index lists upstream preprocessing writes next to a processed dataset."""
    maps = {
        "robot_trajectories": list(range(len(rows))),
        "human_trajectories": [],
        "optimal_by_task": {},
        "suboptimal_by_task": {},
        "quality_indices": {},
        "task_indices": {},
        "source_indices": {},
        "partial_success_indices": {},
    }
    for i, row in enumerate(rows):
        task, quality = row["task"], row["quality_label"]
        maps["quality_indices"].setdefault(quality, []).append(i)
        maps["task_indices"].setdefault(task, []).append(i)
        maps["source_indices"].setdefault(row["data_source"], []).append(i)
        maps["optimal_by_task"].setdefault(task, [])
        maps["suboptimal_by_task"].setdefault(task, [])
        key = "optimal_by_task" if quality == "successful" else "suboptimal_by_task"
        maps[key][task].append(i)
    return maps


def save_split(name: str, rows: list[dict], root: Path) -> None:
    from datasets import Dataset, Features, Sequence, Value

    features = Features(
        {
            "id": Value("string"),
            "task": Value("string"),
            "lang_vector": Sequence(Value("float32")),
            "data_source": Value("string"),
            "frames": Value("string"),
            "frames_shape": Sequence(Value("int64")),
            "num_frames": Value("int64"),
            "is_robot": Value("bool"),
            "quality_label": Value("string"),
            "frames_processed": Value("bool"),
            "kind": Value("string"),
            "tag": Value("string"),
            "episode": Value("string"),
            "task_id": Value("int64"),
            "label_source": Value("string"),
            "success_frame": Value("int64"),
            "steps": Sequence(Value("int64")),
        }
    )
    Dataset.from_list(rows, features=features).save_to_disk(
        str(root / "processed_dataset")
    )
    (root / "index_mappings.json").write_text(json.dumps(index_mappings(rows)))
    info = {
        "dataset_path": name,
        "subset": name,
        "total_trajectories": len(rows),
        "cache_timestamp": str(datetime.datetime.now()),
        "config_hash": "rlinf_export_rbm",
    }
    (root / "dataset_info.json").write_text(json.dumps(info, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    out = Path(args.out)
    sources = load_sources(args.sources)
    episodes, counts = build_episodes(sources, seed=args.seed, imagined_labels="agree")
    logger.info(f"Imagined label counts per tag: {counts}")
    rng = random.Random(args.seed)

    selection, summary = (
        [],
        {"sources": args.sources, "frames": args.frames, "splits": {}},
    )
    for split in SPLITS:
        real = [e for e in episodes if e.kind == "real" and e.split == split]
        imagined = [
            e
            for e in episodes
            if e.kind == "imagined"
            and e.split == split
            and e.label_source in ("agree", "human")
        ]
        chosen = balance(real, imagined, rng) + imagined
        name = f"rlinf_libero_{split}"
        root = out / "processed" / name
        (root / "frames").mkdir(parents=True, exist_ok=True)
        jobs, rows = [], []
        for e in chosen:
            ident = f"{e.kind}__{e.tag}__{e.episode}"
            success = success_frame(e, sources)
            dst = str((root / "frames" / f"trajectory_{ident}.npz").resolve())
            jobs.append((e.npz, success, args.frames, dst))
            rows.append(
                {
                    "id": ident,
                    "task": e.task,
                    "lang_vector": [],
                    "data_source": DATA_SOURCES[e.kind],
                    "frames": dst,
                    "kind": e.kind,
                    "tag": e.tag,
                    "episode": e.episode,
                    "task_id": e.task_id,
                    "label_source": e.label_source,
                    "success_frame": success,
                    "is_robot": True,
                    "quality_label": "successful" if e.success else "failure",
                    "frames_processed": True,
                }
            )
        with ProcessPoolExecutor(args.workers) as pool:
            for i, (shape, steps) in enumerate(
                pool.map(write_frames, jobs, chunksize=4)
            ):
                rows[i]["frames_shape"] = list(shape)
                rows[i]["steps"] = steps
                rows[i]["num_frames"] = int(shape[0])
                if (i + 1) % 200 == 0:
                    logger.info(f"{split}: {i + 1}/{len(jobs)} episodes written")
        save_split(name, rows, root)
        for row, e in zip(rows, chosen):
            selection.append(
                {"split": split, "npz": e.npz, "success": e.success, **row}
            )
        tally = Counter(
            f"{e.kind}/{e.label_source}/{'success' if e.success else 'failure'}"
            for e in chosen
        )
        share = {
            kind: round(
                sum(not e.success for e in chosen if e.kind == kind)
                / max(1, sum(e.kind == kind for e in chosen)),
                3,
            )
            for kind in ("real", "imagined")
        }
        summary["splits"][split] = {
            "episodes": len(chosen),
            "counts": dict(sorted(tally.items())),
            "failure_share": share,
            "real_pool": len(real),
        }
        logger.info(
            f"{split}: {len(chosen)} episodes, {dict(sorted(tally.items()))}, failure share {share}"
        )

    with open(out / "selection.jsonl", "w") as f:
        for row in selection:
            f.write(json.dumps(row) + "\n")
    summary["imagined_label_counts"] = counts
    summary["success_cutoff"] = SUCCESS_CUTOFF
    summary["success_index"] = success_index(args.frames)
    (out / "dataset_success_cutoff.txt").write_text(
        "".join(f"{source},{SUCCESS_CUTOFF}\n" for source in DATA_SOURCES.values())
    )
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
