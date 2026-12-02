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

"""Pick where imagined rollouts start: shortly before a real episode starts to fail.

``--detector`` is a ``fit.py`` output and ``--real`` a finished ``collect_rollouts.py``
run of the same policy. Each of the detector's methods scores every chunk boundary of
every episode with its frozen per-task fit; the scores are cached in
``<method>.npz`` in ``--cache-dir``.

As in FIPER, each boundary's score plus 1e-6 is summed over the last ``--window``
boundaries and divided by the task's ``--threshold`` at ``--quantile``, so 1 is at
threshold for every method; ``--combine and`` takes the smallest of the methods'
ratios, ``or`` the largest. An episode's alarm is the first boundary whose ratio
exceeds 1.

An episode with an alarm (a success's only if before its first success) is anchored
``--lead`` steps before it, at most at step ``--max-anchor``; ``--no-anchor-successes``
anchors failures only. Every other episode is abandoned: episodes without an alarm,
and all episodes of a task the detector left uncalibrated. ``sources`` lists each
state's start points for ``imagine_rollouts.py --anchors``, its anchored episodes; a
state without one is abandoned and gets no imagined rollouts.

Writes ``--out`` (``anchors.json``): the detector, the settings, the thresholds used,
FIPER's metrics (TPR, TNR, accuracy, detection time, TWA; a success counts only before
its first success) for these settings overall and per task and for the detector's
whole grid of methods, styles, quantiles and windows, ``sources``, and one row per
episode. When ``--real`` is the detector's calibration run, its calibration episodes
are left out of the metrics.
"""

import argparse
import itertools
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from rlinf.utils.logging import get_logger

from ..common import episode_name
from . import fiper
from .score import SCORES, AnchorScore, RealRun

logger = get_logger()

RECORD_FIELDS = ("state_id", "task_id", "seed", "success", "first_success_step")
SETTINGS = (
    "combine",
    "threshold",
    "quantile",
    "window",
    "lead",
    "max_anchor",
    "anchor_successes",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", required=True, help="fit.py output directory.")
    parser.add_argument("--real", required=True, help="collect_rollouts.py output.")
    parser.add_argument("--out", required=True, help="anchors.json to write.")
    parser.add_argument(
        "--cache-dir",
        help="Where this run's score caches live; default: the detector's own for "
        "its calibration run, else --out's directory.",
    )
    parser.add_argument("--combine", choices=("and", "or"), default="and")
    parser.add_argument(
        "--threshold", choices=fiper.THRESHOLD_STYLES, default="tvt_quantile"
    )
    parser.add_argument("--quantile", type=float, default=0.9)
    parser.add_argument("--window", type=int, default=6, help="Boundaries summed.")
    parser.add_argument("--lead", type=int, default=16, help="Steps before the alarm.")
    parser.add_argument("--max-anchor", type=int, default=160)
    parser.add_argument(
        "--anchor-successes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also anchor successes alarmed before their first success.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=480, help="Sampled chunks per policy call."
    )
    return parser.parse_args()


class Detector:
    """A ``fit.py`` output: its methods, ready to score, and its thresholds."""

    def __init__(self, path: str, batch_size: int):
        self.path = Path(path).resolve()
        self.data = json.loads((self.path / "detector.json").read_text())
        args = argparse.Namespace(**self.data["args"], batch_size=batch_size)
        self.methods: list[AnchorScore] = [
            SCORES[name](args, self.path) for name in self.data["methods"]
        ]
        self.tasks = {int(t) for t in self.data["calibration"]["episodes"]}

    def threshold(
        self, method: str, style: str, quantile: float, window: int, task: int
    ) -> float | list[float]:
        by_quantile = self.data["thresholds"][method][style]
        if (
            str(quantile) not in by_quantile
            or str(window) not in by_quantile[str(quantile)]
        ):
            raise ValueError(
                f"Expected quantile {quantile} and window {window} in {self.path}, "
                f"which has quantiles {self.data['quantiles']} and windows "
                f"{self.data['windows']}."
            )
        return by_quantile[str(quantile)][str(window)][str(task)]

    def is_calibration_run(self, run: RealRun) -> bool:
        return run.path.resolve() == Path(self.data["calibration"]["run"]).resolve()

    def cache_dir(self, run: RealRun) -> Path | None:
        """``fit.py``'s score cache of ``run``, if it is the calibration run."""
        if not self.is_calibration_run(run):
            return None
        return self.path / "calibration"

    def calibration_names(self, run: RealRun) -> set[str]:
        """The calibration episodes of ``run``, if it is the calibration run."""
        if not self.is_calibration_run(run):
            return set()
        return {
            n for names in self.data["calibration"]["episodes"].values() for n in names
        }


def cached_scores(
    method: AnchorScore, run: RealRun, detector: Detector, cache_dir: Path
) -> np.ndarray:
    """``method``'s scores of ``run``, from ``<method>.npz`` in ``cache_dir`` or scored."""
    cache = cache_dir / f"{method.name}.npz"
    meta = {"detector": str(detector.path), "fitted_at": detector.data["fitted_at"]}
    if cache.exists():
        with np.load(cache) as cached:
            found = json.loads(str(cached["meta"]))
            if found != meta or list(cached["names"]) != run.names:
                raise ValueError(
                    f"Expected {cache} scored by {meta} on the episodes of {run.path}, "
                    f"found {found}; delete it to rescore."
                )
            logger.info(f"Loaded {method.name} scores from {cache}")
            return cached["scores"]
    scores = method.score(run, cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, names=np.array(run.names), scores=scores, meta=json.dumps(meta))
    logger.info(f"Wrote {cache}")
    return scores


def ratios(
    scores: dict[str, np.ndarray],
    run: RealRun,
    detector: Detector,
    style: str,
    quantile: float,
    window: int,
    combine: str,
) -> np.ndarray:
    """``[episodes, num_chunks]`` window sums over the threshold, methods combined;
    NaN for episodes of uncalibrated tasks."""
    normalized = []
    for name, raw in scores.items():
        sums = fiper.window_sums(raw + fiper.SMALL_SCORE, window)
        ratio = np.full(sums.shape, np.nan)
        for task, episodes in run.task_episodes().items():
            if task in detector.tasks:
                tau = detector.threshold(name, style, quantile, window, task)
                ratio[episodes] = sums[episodes] / fiper.pad_threshold(
                    tau, run.num_chunks
                )
        normalized.append(ratio)
    return fiper.combine(normalized, combine)


def evaluate(ratio: np.ndarray, run: RealRun, episodes: list[int]) -> dict:
    """FIPER's metrics of ``episodes``, each success up to its first success."""
    return fiper.metrics(
        [ratio[i, : run.length(run.records[i])] for i in episodes],
        [run.records[i]["success"] for i in episodes],
        run.num_chunks,
    )


def first_alarm(ratio: np.ndarray) -> int:
    """The first boundary whose ratio exceeds 1, or -1."""
    hits = np.flatnonzero(ratio > 1)
    return int(hits[0]) if len(hits) else -1


def grid_metrics(
    scores: dict[str, np.ndarray], run: RealRun, detector: Detector, episodes: list[int]
) -> list[dict]:
    """FIPER's metrics for every method and combination, style, quantile and window."""
    names = list(scores)
    combos = [([n], "and") for n in names]
    if len(names) > 1:
        combos += [(names, "and"), (names, "or")]
    rows = []
    for (methods, combine), style, quantile, window in itertools.product(
        combos,
        fiper.THRESHOLD_STYLES,
        detector.data["quantiles"],
        detector.data["windows"],
    ):
        subset = {n: scores[n] for n in methods}
        ratio = ratios(subset, run, detector, style, quantile, window, combine)
        rows.append(
            {
                "methods": f" {combine} ".join(methods),
                "threshold": style,
                "quantile": quantile,
                "window": window,
                **evaluate(ratio, run, episodes),
            }
        )
    return rows


def select(
    ratio: np.ndarray,
    scores: dict[str, np.ndarray],
    run: RealRun,
    args: argparse.Namespace,
    calibration: set[str],
) -> tuple[list[dict], dict]:
    """One row per episode, and each anchored state's start points."""
    rows, sources = [], defaultdict(list)
    for i, record in enumerate(run.records):
        calibrated = not np.isnan(ratio[i]).any()
        alarm = first_alarm(ratio[i, : run.length(record)]) if calibrated else -1
        entry = {
            "episode": episode_name(record),
            **{k: record[k] for k in RECORD_FIELDS},
            "calibration": episode_name(record) in calibration,
            "scores": {
                name: [round(float(v), 5) for v in raw[i]] if calibrated else None
                for name, raw in scores.items()
            },
            "ratio": [round(float(v), 4) for v in ratio[i]] if calibrated else None,
            "alarm_step": alarm * run.chunk if alarm >= 0 else -1,
            "anchor_step": None,
            "anchor_reason": None,
        }
        if not calibrated:
            entry["anchor_reason"] = "uncalibrated"
        elif alarm < 0:
            entry["anchor_reason"] = "no_alarm"
        else:
            entry["anchor_reason"] = "false_alarm" if record["success"] else "alarm"
            if args.anchor_successes or not record["success"]:
                anchor = int(np.clip(alarm * run.chunk - args.lead, 0, args.max_anchor))
                entry["anchor_step"] = anchor
                sources[record["state_id"]].append(
                    {"seed": record["seed"], "anchor_step": anchor}
                )
        rows.append(entry)
    return rows, sources


def log_summary(rows: list[dict], sources: dict, metrics: dict, out: Path) -> None:
    for success, label in ((False, "failed"), (True, "successful")):
        group = [r for r in rows if r["success"] == success]
        reasons = defaultdict(int)
        for r in group:
            reasons[r["anchor_reason"]] += 1
        anchored = sum(r["anchor_step"] is not None for r in group)
        logger.info(
            f"{len(group)} {label} episodes: {anchored} anchored "
            f"({reasons['alarm'] + reasons['false_alarm']} alarmed), "
            f"{reasons['no_alarm']} without an alarm and {reasons['uncalibrated']} in "
            f"uncalibrated tasks"
        )
    m = metrics["all"]
    logger.info(
        f"FIPER metrics ({m['failures']} failures, {m['successes']} successes): "
        f"TPR {m['TPR']:.3f}, TNR {m['TNR']:.3f}, TWA {m['TWA']:.3f}, detection time "
        f"{m['avg_detection_time']:.3f}"
    )
    anchors = [r["anchor_step"] for r in rows if r["anchor_step"] is not None]
    if anchors:
        logger.info(
            f"Anchor steps: median {np.median(anchors):.0f}, quartiles "
            f"{np.percentile(anchors, 25):.0f}-{np.percentile(anchors, 75):.0f}"
        )
    states = {r["state_id"] for r in rows}
    logger.info(
        f"{len(sources)} of {len(states)} states anchored, {len(states) - len(sources)} "
        f"abandoned; wrote {out}"
    )


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    detector = Detector(args.detector, args.batch_size)
    chunk = detector.data["chunk"]
    for name in ("lead", "max_anchor"):
        if getattr(args, name) % chunk:
            raise ValueError(
                f"Expected --{name.replace('_', '-')} a multiple of the chunk {chunk}, "
                f"got {getattr(args, name)}."
            )
    run = RealRun(args.real, chunk)
    cache_dir = Path(args.cache_dir or detector.cache_dir(run) or out.parent)
    scores = {
        m.name: cached_scores(m, run, detector, cache_dir) for m in detector.methods
    }
    ratio = ratios(
        scores, run, detector, args.threshold, args.quantile, args.window, args.combine
    )

    calibration = detector.calibration_names(run)
    evaluated = [
        i
        for i, r in enumerate(run.records)
        if r["task_id"] in detector.tasks and episode_name(r) not in calibration
    ]
    metrics = {"all": evaluate(ratio, run, evaluated), "per_task": {}}
    for task in sorted(detector.tasks):
        ids = [i for i in evaluated if run.records[i]["task_id"] == task]
        if ids:
            metrics["per_task"][str(task)] = evaluate(ratio, run, ids)
    rows, sources = select(ratio, scores, run, args, calibration)

    out.write_text(
        json.dumps(
            {
                "methods": list(scores),
                "real": os.path.abspath(args.real),
                "detector": str(detector.path),
                "ckpt": detector.data["args"]["ckpt"],
                "chunk": chunk,
                "settings": {
                    **{k: getattr(args, k) for k in SETTINGS},
                    **detector.data["settings"],
                },
                "uncalibrated_tasks": detector.data["calibration"]["uncalibrated"],
                "excluded_calibration_episodes": len(calibration),
                "thresholds": {
                    name: {
                        str(t): detector.threshold(
                            name, args.threshold, args.quantile, args.window, t
                        )
                        for t in sorted(detector.tasks)
                    }
                    for name in scores
                },
                "metrics": metrics,
                "grid": grid_metrics(scores, run, detector, evaluated),
                "sources": {str(s): sources[s] for s in sorted(sources)},
                "episodes": rows,
            },
            indent=1,
        )
    )
    log_summary(rows, sources, metrics, out)


if __name__ == "__main__":
    main()
