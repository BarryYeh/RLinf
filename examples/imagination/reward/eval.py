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

"""TPR and TNR of a reward model on the evaluation sets of an episode table.

- ``eval_<tag>``, ``real_test_<tag>``: against the sim's success, held to ``BAR``;
- ``wmreplay_test_<tag>``: test-split WM replays against their twins' sim success,
  held to ``BAR``;
- ``replay_test``: test-split imagined episodes against the LIBERO replay of their
  actions, reported only: the replay often ends otherwise than the world model's
  video, so even a perfect judge of the video fails it;
- ``human_test``: test-split imagined episodes labeled for training, reported only;
- ``human_eval`` (``--eval-labels``): human-labeled random test-split imagined
  episodes, held to ``BAR``.

Verdicts are cached per episode in ``<out>/<model>_judge.jsonl``. Writes
``<out>/<set>.jsonl`` and ``<out>/report.json``, with Robometer's verdicts from the
table alongside.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from examples.imagination.reward import get_model_class, logger
from examples.imagination.reward.data import (
    Episode,
    build_episodes,
    human_labels,
    load_sources,
    load_table,
    read_jsonl,
    write_jsonl,
)
from examples.imagination.reward.judge import judge_episodes, parse_model_args

BAR = {"tpr": 0.95, "tnr": 0.70}
CHUNK = 64


def rates(pred: list[bool], ref: list[bool]) -> dict:
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    pos, neg = ref.sum(), (~ref).sum()
    return {
        "tpr": float((pred & ref).sum() / pos) if pos else None,
        "tnr": float((~pred & ~ref).sum() / neg) if neg else None,
        "successes": int(pos),
        "failures": int(neg),
    }


def passes(result: dict) -> bool:
    return (
        result["tpr"] is not None
        and result["tnr"] is not None
        and all(result[k] >= v for k, v in BAR.items())
    )


def evaluation_sets(
    episodes: list[Episode], eval_labels: dict[str, bool]
) -> dict[str, tuple[list[Episode], str]]:
    """Set name -> (episodes, reference): ``sim``, ``replay``, ``human`` or ``human_eval``."""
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
    for tag in sorted({e.tag for e in episodes if e.kind == "wmreplay"}):
        sets[f"wmreplay_test_{tag}"] = (
            [
                e
                for e in episodes
                if e.kind == "wmreplay" and e.tag == tag and e.split == "test"
            ],
            "sim",
        )
    test_imagined = [e for e in episodes if e.kind == "imagined" and e.split == "test"]
    sets["replay_test"] = (test_imagined, "replay")
    sets["human_test"] = (
        [e for e in test_imagined if e.label_source == "human"],
        "human",
    )
    if eval_labels:
        sets["human_eval"] = (
            [e for e in episodes if e.kind == "imagined" and e.key in eval_labels],
            "human_eval",
        )
    return {name: s for name, s in sets.items() if s[0]}


def uid(e: Episode) -> str:
    """Unique across kinds: real and imagined episodes share tags and names."""
    return f"{e.kind}/{e.key}"


def reference(e: Episode, kind: str, eval_labels: dict[str, bool]) -> bool:
    if kind == "replay":
        return bool(e.replay_success)
    if kind == "human_eval":
        return eval_labels[e.key]
    return bool(e.success)


def cached_verdicts(
    args: argparse.Namespace, out: Path, needed: list[Episode]
) -> dict[str, dict]:
    """Verdict row per ``uid``; ``<out>/judge.json`` records the model and rule."""
    settings = {
        k: getattr(args, k)
        for k in ("model", "weights", "threshold", "consecutive", "stride")
        if hasattr(args, k)
    }
    if args.weights and Path(args.weights).exists():
        settings["weights"] = str(Path(args.weights).resolve())
    recorded = out / "judge.json"
    if recorded.exists() and json.loads(recorded.read_text())["settings"] != settings:
        raise ValueError(
            f"Expected the settings recorded in {recorded}, got {settings}; "
            "use a new --out."
        )
    cache = out / f"{args.model}_judge.jsonl"
    rows = {r["uid"]: r for r in read_jsonl(cache)} if cache.exists() else {}
    todo = [e for e in needed if uid(e) not in rows]
    logger.info(f"{len(needed) - len(todo)} verdicts cached, {len(todo)} to judge")
    if not todo:
        return rows
    model = get_model_class(args.model).from_args(args)
    recorded.write_text(
        json.dumps({"settings": settings, "model": model.describe()}, indent=2)
    )
    for start in range(0, len(todo), CHUNK):
        chunk = todo[start : start + CHUNK]
        judged = judge_episodes(
            model, [Path(e.npz) for e in chunk], args.threshold, args.consecutive
        )
        for e, row in zip(chunk, judged):
            rows[uid(e)] = {"uid": uid(e), **row}
        write_jsonl(cache, list(rows.values()))
        logger.info(f"Judged {start + len(chunk)}/{len(todo)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table", default=None, help="Default for dino: <weights>/episodes.jsonl."
    )
    parser.add_argument("--sources", default=None)
    parser.add_argument("--eval-labels", default=None)
    parser.add_argument("--out", default=None, help="Default: <weights>/eval.")
    args = parse_model_args(parser)
    if not (args.out or args.weights):
        raise ValueError("Expected --out or --weights.")
    if args.sources:
        episodes = build_episodes(load_sources(args.sources))[0]
    elif args.table or args.model == "dino":
        episodes = load_table(Path(args.table or Path(args.weights) / "episodes.jsonl"))
    else:
        raise ValueError(f"Expected --table or --sources for {args.model}.")
    out = Path(args.out or Path(args.weights) / "eval")
    out.mkdir(parents=True, exist_ok=True)
    eval_labels = {
        k: v["label"] == "success"
        for k, v in human_labels(args.eval_labels).items()
        if v["label"] != "unclear"
    }
    sets = evaluation_sets(episodes, eval_labels)
    needed = list({uid(e): e for s, _ in sets.values() for e in s}.values())
    verdicts = cached_verdicts(args, out, needed)

    report = {**json.loads((out / "judge.json").read_text()), "bar": BAR, "sets": {}}
    for name, (subset, kind) in sets.items():
        rows, pred, ref, robometer = [], [], [], []
        for e in subset:
            truth = reference(e, kind, eval_labels)
            rows.append(
                {
                    **verdicts[uid(e)],
                    "tag": e.tag,
                    "reference": truth,
                    "robometer_success": e.robometer_success,
                }
            )
            pred.append(bool(verdicts[uid(e)]["success"]))
            ref.append(truth)
            robometer.append(e.robometer_success)
        write_jsonl(out / f"{name}.jsonl", rows)

        judges = {args.model: pred}
        if args.model != "robometer" and None not in robometer:
            judges["robometer"] = robometer
        result = {"reference": kind, "episodes": len(subset)}
        result.update({k: rates(v, ref) for k, v in judges.items()})
        mine = result[args.model]
        mine["pass"] = passes(mine) if kind in ("sim", "human_eval") else None
        result["per_task"] = {
            task: {
                k: rates(
                    [v[i] for i, e in enumerate(subset) if e.task_id == task],
                    [ref[i] for i, e in enumerate(subset) if e.task_id == task],
                )
                for k, v in judges.items()
            }
            for task in sorted({e.task_id for e in subset})
        }
        report["sets"][name] = result

        status = {None: "reported only", True: "PASS", False: "FAIL"}[mine["pass"]]
        line = (
            f"{name} vs {kind}: {len(subset)} episodes ({mine['successes']} successes, "
            f"{mine['failures']} failures); {args.model} TPR {mine['tpr']:.3f} TNR "
            f"{mine['tnr']:.3f} -> {status}"
        )
        if "robometer" in judges and args.model != "robometer":
            rb = result["robometer"]
            line += f"; Robometer TPR {rb['tpr']:.3f} TNR {rb['tnr']:.3f}"
        logger.info(line)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    logger.info(f"Report: {out / 'report.json'}")


if __name__ == "__main__":
    main()
