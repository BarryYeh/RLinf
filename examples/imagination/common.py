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

"""Rollout files shared by the imagination scripts.

A rollout run is a directory with ``episodes/<episode_name>.npz`` (one per episode,
holding its arrays and its record fields) and ``summary.json`` (success rates and
``episodes_list``, the records).

An episode is identified by its init state and one more field: ``seed`` for a LIBERO
policy rollout (the seed of its pass over the states) and for a world-model replay of
one, ``sample`` for an imagined rollout (its index among the state's samples) and for
a LIBERO replay of one.
"""

import json
from pathlib import Path

import numpy as np


def parse_ids(spec: str) -> list[int]:
    """Ids from ``'a-b'`` (inclusive) or a comma list."""
    if "-" in spec:
        start, end = (int(x) for x in spec.split("-"))
        return list(range(start, end + 1))
    return [int(x) for x in spec.split(",")]


def real_name(state_id: int, seed: int) -> str:
    return f"state_{state_id:03d}_seed_{seed}"


def imagined_name(state_id: int, sample: int) -> str:
    return f"state_{state_id:03d}_sample_{sample}"


def episode_name(record: dict) -> str:
    """The file name of ``record``'s episode, from its ``seed`` or ``sample``."""
    if ("seed" in record) == ("sample" in record):
        raise ValueError(
            f"Expected exactly one of seed and sample in an episode record, got "
            f"{sorted(record)}."
        )
    if "sample" in record:
        return imagined_name(record["state_id"], record["sample"])
    return real_name(record["state_id"], record["seed"])


def load_policy(model_cfg: str, ckpt: str, num_chunks_per_episode: int):
    """The policy of ``model_cfg`` with SFT weights ``ckpt``, on CUDA in eval mode."""
    import torch
    from omegaconf import OmegaConf

    from rlinf.models import get_model

    cfg = OmegaConf.load(model_cfg)
    cfg.obs_history_reset_interval = num_chunks_per_episode
    policy = get_model(cfg)
    policy.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return policy.to("cuda").eval()


def save_episode(out: Path, record: dict, **arrays: np.ndarray) -> None:
    np.savez_compressed(
        out / "episodes" / f"{episode_name(record)}.npz",
        **arrays,
        **{k: np.asarray(v) for k, v in record.items()},
    )


def write_summary(out: Path, records: list[dict], **meta) -> dict:
    """Write ``summary.json``: ``meta``, success rates overall and per task, records."""
    per_task = {}
    for task_id in sorted({r["task_id"] for r in records}):
        rows = [r for r in records if r["task_id"] == task_id]
        per_task[task_id] = {
            "task": rows[0]["task"],
            "episodes": len(rows),
            "success_rate": float(np.mean([r["success"] for r in rows])),
        }
    summary = {
        **meta,
        "episodes": len(records),
        "success_rate": float(np.mean([r["success"] for r in records])),
        "success_at_end_rate": float(np.mean([r["success_at_end"] for r in records])),
        "per_task": per_task,
        "episodes_list": records,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_records(run: Path) -> list[dict]:
    path = Path(run) / "summary.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Expected a finished rollout run with {path}, found none."
        )
    return json.loads(path.read_text())["episodes_list"]


def recorded_num_envs(run: Path) -> int:
    """``num_envs`` of a ``collect_rollouts.py`` run, from its ``summary.json``."""
    summary = json.loads((Path(run) / "summary.json").read_text())
    if "num_envs" not in summary:
        raise ValueError(f"Expected num_envs in {run}/summary.json, found none.")
    return summary["num_envs"]


def run_seeds(run: Path) -> list[int]:
    """The seeds of a ``collect_rollouts.py`` policy run, in the order it ran them."""
    seeds = json.loads((Path(run) / "summary.json").read_text()).get("seeds")
    if not seeds:
        raise ValueError(
            f"Expected the seeds of a seed-based collect_rollouts.py run in "
            f"{run}/summary.json, found none; runs with reruns are not supported."
        )
    return seeds
