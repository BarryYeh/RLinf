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

"""Fit a FIPER failure detector on a calibration run, for ``select.py`` to apply.

``--calibration`` is a finished ``collect_rollouts.py`` run of the policy ``--ckpt``.
Its calibration episodes are, per task, every success (``--calibration-subset
successes``: a run collected only to calibrate, like FIPER's calibration rollouts) or
FIPER's in-run split, the first ``min(successes // 2, 20% of episodes)`` successes
(``fiper``). A task with fewer than ``--min-calibration`` of them is uncalibrated: no
model, no threshold, and ``select.py`` gives its episodes no anchor.

Per calibrated task, each ``--method`` (see ``score.py``) is fitted on the
calibration episodes, which then calibrate the thresholds, as in FIPER: each
boundary's score plus 1e-6 is summed over the last ``w`` boundaries for every ``w``
in ``--windows``, and each threshold style of ``fiper.THRESHOLD_STYLES`` is computed
at every ``--quantiles`` value from the successes' sums before their first success.

Writes into ``--out``: ``detector.json`` (methods, settings, calibration episodes,
fit summaries, thresholds as ``[method][style][quantile][window][task]``), each
method's fitted state, and ``calibration/``, the calibration run's scores and cached
intermediates, which ``select.py`` reuses when applied to the calibration run.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from rlinf.utils.logging import get_logger

from . import fiper
from .score import SCORES, RealRun

logger = get_logger()

REPO_PATH = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_CFG = REPO_PATH / "examples/embodiment/config/model/multitask_dit.yaml"
# Options recorded elsewhere in detector.json or not needed to apply it; the rest are
# the methods' arguments, which select.py rebuilds.
DETECTOR_ONLY = (
    "calibration",
    "calibration_subset",
    "out",
    "method",
    "windows",
    "quantiles",
    "min_calibration",
    "batch_size",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, help="collect_rollouts.py run.")
    parser.add_argument(
        "--calibration-subset", choices=("successes", "fiper"), default="successes"
    )
    parser.add_argument("--ckpt", required=True, help="The run's policy weights.")
    parser.add_argument("--model-cfg", default=str(DEFAULT_MODEL_CFG))
    parser.add_argument("--out", required=True, help="Detector directory to write.")
    parser.add_argument("--method", required=True, nargs="+", choices=sorted(SCORES))
    parser.add_argument("--windows", type=int, nargs="+", default=[1, 2, 4, 6])
    parser.add_argument("--quantiles", type=float, nargs="+", default=[0.8, 0.9, 0.95])
    parser.add_argument("--min-calibration", type=int, default=50)
    parser.add_argument(
        "--batch-size", type=int, default=480, help="Sampled chunks per policy call."
    )
    parser.add_argument("--seed", type=int, default=0)
    for name in sorted(SCORES):
        SCORES[name].add_args(parser.add_argument_group(name))
    return parser.parse_args()


def calibration_episodes(run: RealRun, subset: str) -> dict[int, np.ndarray]:
    """Each task's calibration episode indices: its successes, or FIPER's split."""
    episodes = {}
    for task, ids in run.task_episodes().items():
        successful = [run.records[i]["success"] for i in ids]
        if subset == "fiper":
            episodes[task] = ids[fiper.calibration_subset(successful)]
        else:
            episodes[task] = ids[np.asarray(successful, dtype=bool)]
    return episodes


def calibration_sums(
    raw: np.ndarray, run: RealRun, episodes: np.ndarray, window: int
) -> list[np.ndarray]:
    """The calibration successes' window sums before their first success."""
    sums = fiper.window_sums(raw[episodes] + fiper.SMALL_SCORE, window)
    return [s[: run.pre_success_chunks(run.records[i])] for s, i in zip(sums, episodes)]


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    if (out / "detector.json").exists():
        raise FileExistsError(
            f"Expected a new detector directory, found {out}/detector.json."
        )
    out.mkdir(parents=True, exist_ok=True)
    chunk = OmegaConf.load(args.model_cfg).num_action_chunks
    run = RealRun(args.calibration, chunk)

    episodes = calibration_episodes(run, args.calibration_subset)
    counts = {task: len(ids) for task, ids in episodes.items()}
    calibrated = {
        t: ids for t, ids in episodes.items() if counts[t] >= args.min_calibration
    }
    uncalibrated = {str(t): n for t, n in counts.items() if t not in calibrated}
    logger.info(f"Calibration successes per task: {counts}")
    if uncalibrated:
        logger.info(
            f"Tasks under {args.min_calibration} calibration successes, left "
            f"uncalibrated: {uncalibrated}"
        )
    if not calibrated:
        raise ValueError(
            f"Expected a task with {args.min_calibration} calibration successes in "
            f"{run.path}, found at most {max(counts.values())}."
        )

    methods = [SCORES[name](args, out) for name in dict.fromkeys(args.method)]
    fitted_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    # select.py's score cache for this run, so applying the detector to its own
    # calibration run reuses these scores.
    cache_dir = out / "calibration"
    cache_dir.mkdir(exist_ok=True)
    meta = json.dumps({"detector": str(out.resolve()), "fitted_at": fitted_at})
    taus, fits = {}, {}
    for method in methods:
        raw, fits[method.name] = method.fit(run, calibrated, cache_dir)
        np.savez(
            cache_dir / f"{method.name}.npz",
            names=np.array(run.names),
            scores=raw,
            meta=meta,
        )
        taus[method.name] = {
            style: {
                str(q): {
                    str(w): {
                        str(task): np.round(
                            fiper.thresholds(
                                style, q, calibration_sums(raw, run, ids, w)
                            ),
                            6,
                        ).tolist()
                        for task, ids in calibrated.items()
                    }
                    for w in args.windows
                }
                for q in args.quantiles
            }
            for style in fiper.THRESHOLD_STYLES
        }

    detector = {
        "fitted_at": fitted_at,
        "methods": [m.name for m in methods],
        "chunk": chunk,
        "calibration": {
            "run": os.path.abspath(args.calibration),
            "subset": args.calibration_subset,
            "min_calibration": args.min_calibration,
            "successes": {str(t): n for t, n in counts.items()},
            "uncalibrated": uncalibrated,
            "episodes": {
                str(t): [run.names[i] for i in ids] for t, ids in calibrated.items()
            },
        },
        "args": {
            k: os.path.abspath(v) if k in ("ckpt", "model_cfg") else v
            for k, v in vars(args).items()
            if k not in DETECTOR_ONLY
        },
        "settings": {m.name: m.settings() for m in methods},
        "windows": args.windows,
        "quantiles": args.quantiles,
        "fits": fits,
        "thresholds": taus,
    }
    (out / "detector.json").write_text(json.dumps(detector, indent=1))
    logger.info(f"Wrote {out / 'detector.json'}")


if __name__ == "__main__":
    main()
