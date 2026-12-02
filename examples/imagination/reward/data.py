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

"""Episode table of the trained reward models: runs, splits by init state, window labels.

A sources file names the runs::

    {
        "features": "<feature cache>",
        "real": {"<tag>": "<run>"},
        "imagined": {"<tag>": {"run": "<run>", "replay": "<its replay run>"}},
        "wmreplay": {"<tag>": {"run": "<WM replay run>", "real": "<its real run>"}},
        "human_labels": "<labels.jsonl>",
        "eval": {
            "<tag>": "<run>" | {"run": "<WM replay run>", "real": "<its real run>"}
        },
    }

A WM replay feeds a real episode's actions to a world model from its reset frame;
it takes the split and the labels of that real episode (its twin, same file name).

Each window (a clip ending at ``window_ends(stride)``) is labeled 1, 0 or ``IGNORE``:

- real: the sim's goal check at the clip's last frame;
- WM replay: its twin's sim goal check at that frame;
- imagined with a human label: 1 from the marked frame on;
- imagined, Robometer and the replay both succeed: 1 from Robometer's success frame
  on, ignored within ``ROBOMETER_BAND`` steps of it (that frame is 8 steps coarse
  and a median 27 steps early on imagined episodes);
- imagined, both fail: 0;
- imagined, they disagree without a human label, or the label is unclear: ignored;
- ``imagined_labels="replay"``: the replay's goal check, as for real.

Train, val and test split by init state per task; ``eval`` runs are never trained on.
"""

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CLIP_FRAMES = 8
FRAME_STRIDE = 2  # steps between clip frames unless a head records its own
WINDOW_SPACING = 8
NUM_STEPS = 240
ROBOMETER_BAND = 32
IGNORE = -1
SPLIT_FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}


@dataclass
class Episode:
    """One episode and the labels of its windows (``window_ends(stride)`` order)."""

    key: str
    kind: str  # "real", "imagined", "wmreplay" or "eval"
    tag: str
    episode: str
    npz: str
    task_id: int
    trial_id: int
    state_id: int
    task: str
    split: str
    label_source: str  # "sim", "human", "agree", "dropped", "eval"
    success: bool  # the training label; for "dropped", the replay result
    success_step: int  # first success frame, -1 for failures
    window_labels: list[int] = field(default_factory=list)
    robometer_success: bool | None = None
    replay_success: bool | None = None


def window_ends(stride: int = FRAME_STRIDE, num_steps: int = NUM_STEPS) -> list[int]:
    """Last frames of an episode's clips: every ``WINDOW_SPACING`` steps from the first full clip."""
    first = WINDOW_SPACING * -(-(CLIP_FRAMES - 1) * stride // WINDOW_SPACING)
    return list(range(first, num_steps + 1, WINDOW_SPACING))


def num_feature_frames(stride: int = FRAME_STRIDE) -> int:
    """Frames cached per episode: every ``stride``-th of ``NUM_STEPS + 1``."""
    return NUM_STEPS // stride + 1


def feature_indices(end: int, stride: int = FRAME_STRIDE) -> list[int]:
    """Indices into the cached features (every ``stride``-th frame) of a clip."""
    last = end // stride
    return list(range(last - CLIP_FRAMES + 1, last + 1))


def feature_path(features: Path, kind: str, tag: str, episode: str) -> Path:
    return features / f"{kind}_{tag}" / f"{episode}.npy"


def load_sources(path: str) -> dict:
    return json.loads(Path(path).read_text())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows))


def human_labels(path: str | None) -> dict[str, dict]:
    """The latest label per key; ``label: null`` rows clear a key."""
    labels: dict[str, dict] = {}
    if path and Path(path).exists():
        for row in read_jsonl(Path(path)):
            if row["label"] is None:
                labels.pop(row["key"], None)
            else:
                labels[row["key"]] = row
    return labels


def state_splits(trials_per_task: dict[int, list[int]], seed: int = 0) -> dict:
    """``(task_id, trial_id) -> split``: per task, a seeded 80/10/10 cut of its trials."""
    splits = {}
    for task, trials in sorted(trials_per_task.items()):
        trials = sorted(trials)
        random.Random(f"{seed}-{task}").shuffle(trials)
        num_val = round(len(trials) * SPLIT_FRACTIONS["val"])
        num_test = round(len(trials) * SPLIT_FRACTIONS["test"])
        for i, trial in enumerate(trials):
            split = (
                "val" if i < num_val else "test" if i < num_val + num_test else "train"
            )
            splits[(task, trial)] = split
    return splits


def success_labels(step_success: np.ndarray, ends: list[int]) -> list[int]:
    """Window labels from the sim's per-step goal check (``step_success[t - 1]`` is frame ``t``)."""
    return [int(step_success[end - 1]) for end in ends]


def step_labels(success_step: int, ends: list[int], band: int = 0) -> list[int]:
    """1 for windows ending at or after ``success_step``, 0 before; ignored within ``band`` steps of it."""
    if success_step < 0:
        return [0] * len(ends)
    return [
        IGNORE if band and abs(end - success_step) <= band else int(end >= success_step)
        for end in ends
    ]


def _read_episode(path: Path) -> dict:
    with np.load(path) as episode:
        info = {
            k: episode[k].item()
            for k in ("state_id", "task_id", "trial_id", "task", "success")
        }
        info["first_success_step"] = int(episode["first_success_step"])
        info["num_actions"] = len(episode["actions"])
        info["step_success"] = episode["step_success"]
    return info


def _sim_episodes(
    run: Path, kind: str, tag: str, splits: dict | None, ends: list[int]
) -> list[Episode]:
    judge = run / "robometer_judge.jsonl"
    robometer = (
        {r["episode"]: bool(r["success"]) for r in read_jsonl(judge)}
        if judge.exists()
        else {}
    )
    out = []
    for path in sorted((run / "episodes").glob("*.npz")):
        info = _read_episode(path)
        if info["num_actions"] != NUM_STEPS:
            raise ValueError(
                f"Expected {NUM_STEPS} steps in {path}, got {info['num_actions']}."
            )
        out.append(
            Episode(
                key=f"{tag}/{path.stem}",
                kind=kind,
                tag=tag,
                episode=path.stem,
                npz=str(path.resolve()),
                task_id=info["task_id"],
                trial_id=info["trial_id"],
                state_id=info["state_id"],
                task=str(info["task"]),
                split=splits[(info["task_id"], info["trial_id"])] if splits else "eval",
                label_source="sim" if kind == "real" else "eval",
                success=bool(info["success"]),
                success_step=info["first_success_step"],
                window_labels=success_labels(info["step_success"], ends),
                robometer_success=robometer.get(path.stem),
            )
        )
    return out


def _wmreplay_episodes(
    spec: dict, kind: str, tag: str, splits: dict | None, ends: list[int]
) -> list[Episode]:
    """WM replays of ``spec["real"]``, labeled and split as their twins."""
    twins = {
        e.episode: e for e in _sim_episodes(Path(spec["real"]), kind, tag, splits, ends)
    }
    paths = sorted((Path(spec["run"]) / "episodes").glob("*.npz"))
    missing = sorted({p.stem for p in paths} - twins.keys())
    if missing:
        raise KeyError(
            f"Expected a real twin in {spec['real']} for every replay in "
            f"{spec['run']}, found none for {len(missing)} (e.g. {missing[0]})."
        )
    out = []
    for path in paths:
        twin = twins[path.stem]
        out.append(
            Episode(
                **{
                    **asdict(twin),
                    "npz": str(path.resolve()),
                    "label_source": "sim" if kind == "wmreplay" else "eval",
                    "robometer_success": None,
                }
            )
        )
    return out


def _replay_outcomes(replay: Path) -> dict[str, tuple[bool, int, np.ndarray]]:
    """Per replayed episode: sim success, first success frame, per-step goal check."""
    out = {}
    for path in sorted((replay / "episodes").glob("*.npz")):
        with np.load(path) as episode:
            out[path.stem] = (
                bool(episode["success"]),
                int(episode["first_success_step"]),
                episode["step_success"],
            )
    return out


def _imagined_episodes(
    tag: str,
    spec: dict,
    splits: dict,
    labels: dict[str, dict],
    mode: str,
    ends: list[int],
) -> tuple[list[Episode], dict]:
    run, replay = Path(spec["run"]), Path(spec["replay"])
    judged = {row["episode"]: row for row in read_jsonl(run / "robometer_judge.jsonl")}
    outcomes = _replay_outcomes(replay)
    replayed = {name: o[0] for name, o in outcomes.items()}
    counts = {
        "human": 0,
        "agree_success": 0,
        "agree_failure": 0,
        "dropped": 0,
        "replay": 0,
    }
    out = []
    for path in sorted((run / "episodes").glob("*.npz")):
        name = path.stem
        if name not in judged or name not in replayed:
            raise KeyError(
                f"Expected a Robometer row and a replay of {name} ({tag}), "
                f"found judge={name in judged}, replay={name in replayed}."
            )
        row, key = judged[name], f"{tag}/{name}"
        human = labels.get(key)
        if mode == "replay":
            success, step, step_success = outcomes[name]
            window_labels, source = success_labels(step_success, ends), "replay"
            counts["replay"] += 1
        elif human and human["label"] == "unclear":
            success, step = replayed[name], -1
            window_labels, source = [IGNORE] * len(ends), "dropped"
            counts["dropped"] += 1
        elif human:
            success = human["label"] == "success"
            step = human["success_step"] if success else -1
            window_labels, source = step_labels(step, ends), "human"
            counts["human"] += 1
        elif bool(row["success"]) == replayed[name]:
            success = replayed[name]
            step = row["success_step"] if success else -1
            window_labels, source = step_labels(step, ends, ROBOMETER_BAND), "agree"
            counts["agree_success" if success else "agree_failure"] += 1
        else:
            success, step = replayed[name], -1
            window_labels, source = [IGNORE] * len(ends), "dropped"
            counts["dropped"] += 1
        out.append(
            Episode(
                key=key,
                kind="imagined",
                tag=tag,
                episode=name,
                npz=str(path.resolve()),
                task_id=row["task_id"],
                trial_id=row["trial_id"],
                state_id=row["state_id"],
                task=row["task"],
                split=splits[(row["task_id"], row["trial_id"])],
                label_source=source,
                success=success,
                success_step=step,
                window_labels=window_labels,
                robometer_success=bool(row["success"]),
                replay_success=replayed[name],
            )
        )
    return out, counts


def build_episodes(
    sources: dict,
    seed: int = 0,
    imagined_labels: str = "agree",
    stride: int = FRAME_STRIDE,
) -> tuple[list[Episode], dict]:
    """Every episode of ``sources`` and the imagined label counts per tag.

    ``imagined_labels`` is ``"agree"`` (Robometer-replay agreement and human labels)
    or ``"replay"`` (the sim's goal check of the replayed actions); window labels
    follow the clips of ``stride``.
    """
    if imagined_labels not in ("agree", "replay"):
        raise ValueError(
            f"Expected imagined_labels 'agree' or 'replay', got {imagined_labels!r}."
        )
    real_runs = {tag: Path(run) for tag, run in sources["real"].items()}
    trials: dict[int, set[int]] = {}
    for run in real_runs.values():
        for record in json.loads((run / "summary.json").read_text())["episodes_list"]:
            trials.setdefault(record["task_id"], set()).add(record["trial_id"])
    splits = state_splits({t: list(v) for t, v in trials.items()}, seed)
    labels = human_labels(sources.get("human_labels"))

    ends = window_ends(stride)
    episodes, counts = [], {}
    for tag, run in real_runs.items():
        episodes += _sim_episodes(run, "real", tag, splits, ends)
    for tag, spec in sources.get("imagined", {}).items():
        imagined, counts[tag] = _imagined_episodes(
            tag, spec, splits, labels, imagined_labels, ends
        )
        episodes += imagined
    for tag, spec in sources.get("wmreplay", {}).items():
        episodes += _wmreplay_episodes(spec, "wmreplay", tag, splits, ends)
    for tag, spec in sources.get("eval", {}).items():
        if isinstance(spec, dict):
            episodes += _wmreplay_episodes(spec, "eval", tag, None, ends)
        else:
            episodes += _sim_episodes(Path(spec), "eval", tag, None, ends)
    return episodes, counts


def save_table(episodes: list[Episode], path: Path) -> None:
    path.write_text("\n".join(json.dumps(asdict(e)) for e in episodes) + "\n")


def load_table(path: Path) -> list[Episode]:
    return [Episode(**row) for row in read_jsonl(path)]
