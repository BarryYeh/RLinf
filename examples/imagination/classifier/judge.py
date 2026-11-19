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

"""Judge episodes with a trained head and score the verdicts against a reference.

An episode succeeds when ``--consecutive`` windows in a row have a success
probability above ``--threshold`` (the ``robometer_judge.py`` rule, on windows
ending every 8 steps); ``success_step`` is the last frame of the first of them.

Evaluation sets, all from the episode table of the training run:

- ``eval`` runs (e.g. ``val_ep1``), against the sim's success;
- ``real_test_<tag>``: test-split real episodes of each policy, against the sim's
  success;
- the replay test: test-split imagined episodes, against the LIBERO replay of their
  actions. Every imagined test episode counts, also those without a training label.
  It is reported, not held to the bar: the replay often ends otherwise than the
  world model's video, so even a perfect judge of the video fails it;
- ``human_test``: test-split imagined episodes a human labeled, against that label.
  The labeled pool holds only Robometer-vs-replay disagreements, so this set is small
  and hard; it is reported, not held to the bar;
- ``human_eval`` (with ``--eval-labels``): a random sample of test-split imagined
  episodes, against human labels, held to the bar.

For each set it reports the head's and Robometer's TPR and TNR overall and per task,
and writes ``classifier_judge.jsonl`` per set (``robometer_judge.jsonl`` fields, so
``export_imagined.py --labels`` reads it) and ``report.json`` to ``<run>/judge``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from examples.imagination.classifier.data import WINDOW_ENDS, load_table
from examples.imagination.classifier.model import HeadConfig, SuccessHead
from examples.imagination.classifier.train import FeatureBank, window_probs
from examples.imagination.robometer_judge import success_window
from rlinf.utils.logging import get_logger

logger = get_logger()

BAR = {"tpr": 0.95, "tnr": 0.70}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="A train.py output directory.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--consecutive", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--eval-labels",
        default=None,
        help="import_labels.py output for a random sample of test-split imagined "
        "episodes; adds the human_eval set, held to the bar.",
    )
    return parser.parse_args()


def rates(pred: list[bool], ref: list[bool]) -> dict:
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    pos, neg = ref.sum(), (~ref).sum()
    return {
        "tpr": float((pred & ref).sum() / pos) if pos else None,
        "tnr": float((~pred & ~ref).sum() / neg) if neg else None,
        "successes": int(pos),
        "failures": int(neg),
    }


def passes(r: dict) -> bool:
    return (
        r["tpr"] is not None
        and r["tnr"] is not None
        and all(r[k] >= v for k, v in BAR.items())
    )


def main() -> None:
    args = parse_args()
    run = Path(args.run)
    config = json.loads((run / "config.json").read_text())
    episodes = load_table(run / "episodes.jsonl")
    sets = {
        f"eval_{tag}": (
            [e for e in episodes if e.kind == "eval" and e.tag == tag],
            "sim",
        )
        for tag in sorted({e.tag for e in episodes if e.kind == "eval"})
    }
    for tag in sorted({e.tag for e in episodes if e.kind == "real"}):
        sets[f"real_test_{tag}"] = (
            [
                e
                for e in episodes
                if e.kind == "real" and e.tag == tag and e.split == "test"
            ],
            "sim",
        )
    sets["replay_test"] = (
        [e for e in episodes if e.kind == "imagined" and e.split == "test"],
        "replay",
    )
    sets["human_test"] = (
        [
            e
            for e in episodes
            if e.kind == "imagined" and e.split == "test" and e.label_source == "human"
        ],
        "human",
    )
    eval_labels = {}
    if args.eval_labels:
        from examples.imagination.classifier.data import human_labels

        eval_labels = {
            k: v["label"] == "success"
            for k, v in human_labels(args.eval_labels).items()
            if v["label"] != "unclear"
        }
        sets["human_eval"] = (
            [e for e in episodes if e.kind == "imagined" and e.key in eval_labels],
            "human_eval",
        )

    checkpoint = torch.load(run / "best.pt", map_location=args.device)
    model = SuccessHead(HeadConfig(**checkpoint["head"])).to(args.device)
    model.load_state_dict(checkpoint["model"])
    logger.info(
        f"Head from step {checkpoint['step']}, val {checkpoint['val']['score']:.4f}"
    )
    features = Path(config["sources"]["features"])
    (run / "judge").mkdir(exist_ok=True)

    report = {"checkpoint_step": checkpoint["step"], "bar": BAR, "sets": {}}
    for name, (subset, reference) in sets.items():
        if not subset:
            continue
        bank = FeatureBank(subset, features, args.device)
        num_windows = len(WINDOW_ENDS)
        episode = torch.arange(len(subset), device=args.device).repeat_interleave(
            num_windows
        )
        window = torch.arange(num_windows, device=args.device).repeat(len(subset))
        probs = window_probs(model, bank, episode, window).view(
            len(subset), num_windows
        )
        probs = probs.cpu().numpy()

        rows, pred, ref, robometer = [], [], [], []
        for e, p in zip(subset, probs):
            start = success_window(p, args.threshold, args.consecutive)
            truth = {
                "replay": e.replay_success,
                "human_eval": eval_labels.get(e.key),
            }.get(reference, e.success)
            rows.append(
                {
                    "episode": e.episode,
                    "state_id": e.state_id,
                    "task_id": e.task_id,
                    "trial_id": e.trial_id,
                    "task": e.task,
                    "tag": e.tag,
                    "steps": WINDOW_ENDS,
                    "success_prob": [float(x) for x in p],
                    "success": start >= 0,
                    "success_step": WINDOW_ENDS[start] if start >= 0 else -1,
                    "mean_score": float(p.mean()),
                    "reference": bool(truth),
                    "robometer_success": e.robometer_success,
                }
            )
            pred.append(start >= 0)
            ref.append(bool(truth))
            robometer.append(e.robometer_success)
        with open(run / "judge" / f"{name}.classifier_judge.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

        result = {
            "reference": reference,
            "episodes": len(subset),
            "head": rates(pred, ref),
        }
        result["head"]["pass"] = (
            passes(result["head"]) if reference not in ("human", "replay") else None
        )
        if all(r is not None for r in robometer):
            result["robometer"] = rates(robometer, ref)
        result["per_task"] = {}
        for task in sorted({e.task_id for e in subset}):
            idx = [i for i, e in enumerate(subset) if e.task_id == task]
            result["per_task"][task] = {
                "head": rates([pred[i] for i in idx], [ref[i] for i in idx]),
                **(
                    {
                        "robometer": rates(
                            [robometer[i] for i in idx], [ref[i] for i in idx]
                        )
                    }
                    if "robometer" in result
                    else {}
                ),
            }
        report["sets"][name] = result
        head = result["head"]
        line = (
            f"{name} vs {reference}: {len(subset)} episodes "
            f"({head['successes']} successes, {head['failures']} failures); head TPR "
            f"{head['tpr']:.3f} TNR {head['tnr']:.3f} -> {'reported only' if head['pass'] is None else 'PASS' if head['pass'] else 'FAIL'}"
        )
        if "robometer" in result:
            rb = result["robometer"]
            line += f"; Robometer TPR {rb['tpr']:.3f} TNR {rb['tnr']:.3f}"
        logger.info(line)
    (run / "judge" / "report.json").write_text(json.dumps(report, indent=2))
    logger.info(f"Report: {run / 'judge' / 'report.json'}")


if __name__ == "__main__":
    main()
