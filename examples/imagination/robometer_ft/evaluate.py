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

"""Evaluation sets of the Robometer fine-tune and their TPR/TNR.

``prepare`` writes one directory of symlinked episodes per set under
``<run>/eval/sets/<set>/``, one set per run tag so episode names never collide:

- ``val_ep1``: the ``eval`` run, scored against the sim's success (model choice);
- ``replay_test_<tag>``: every test-split imagined episode, against the LIBERO
  replay of its actions (the imagination replay test);
- ``real_test_<tag>``: test-split real episodes, against the sim's success.

``human_test`` is the human-labeled part of the replay test sets, against the human
label. ``reward/judge.py`` judges a set into ``<run>/eval/<model>/<set>/``;
``score`` reads those verdicts and writes ``<run>/eval/<model>/report.json`` with
TPR and TNR per set and whether the bars (TPR >= 0.95, TNR >= 0.70) hold.
"""

import argparse
import json
import logging
from pathlib import Path

from examples.imagination.reward.data import build_episodes, load_sources
from examples.imagination.reward.eval import BAR, passes, rates

from ..common import read_jsonl
from .export_rbm import DEFAULT_SOURCES

logger = logging.getLogger(__name__)


def eval_sets(sources: dict) -> dict[str, list]:
    """Set name -> (episode, reference label, judged set) triples."""
    episodes, _ = build_episodes(sources, imagined_labels="agree")
    sets: dict[str, list] = {}
    for e in episodes:
        if e.kind == "eval":
            sets.setdefault(e.tag, []).append((e, e.success, e.tag))
        elif e.split != "test":
            continue
        elif e.kind == "imagined":
            judged = f"replay_test_{e.tag}"
            sets.setdefault(judged, []).append((e, e.replay_success, judged))
            if e.label_source == "human":
                sets.setdefault("human_test", []).append((e, e.success, judged))
        elif e.kind == "real":
            judged = f"real_test_{e.tag}"
            sets.setdefault(judged, []).append((e, e.success, judged))
    return sets


def prepare(run: Path, sources: dict) -> None:
    for name, members in eval_sets(sources).items():
        if name == "human_test":
            continue
        root = run / "eval" / "sets" / name
        root.mkdir(parents=True, exist_ok=True)
        for e, _, _ in members:
            link = root / f"{e.episode}.npz"
            if not link.exists():
                link.symlink_to(e.npz)
        logger.info(f"{name}: {len(members)} episodes")


def score(run: Path, sources: dict, model: str) -> dict:
    report = {"model": model, "bar": BAR, "sets": {}}
    verdicts: dict[str, dict[str, bool]] = {}
    for name, members in eval_sets(sources).items():
        judged = {j for _, _, j in members}
        for j in judged - set(verdicts):
            path = run / "eval" / model / j / "robometer_judge.jsonl"
            if path.exists():
                verdicts[j] = {r["episode"]: r["success"] for r in read_jsonl(path)}
        if not all(j in verdicts and e.episode in verdicts[j] for e, _, j in members):
            continue
        pred = [verdicts[j][e.episode] for e, _, j in members]
        result = rates(pred, [ref for _, ref, _ in members])
        report["sets"][name] = {**result, "passes": passes(result)}
    path = run / "eval" / model / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    for name, r in report["sets"].items():
        logger.info(
            f"{model} {name}: TPR {r['tpr']} TNR {r['tnr']} "
            f"({r['successes']} successes, {r['failures']} failures) pass={r['passes']}"
        )
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "score"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--sources", default=DEFAULT_SOURCES)
    parser.add_argument("--model", help="Model tag under <run>/eval (score only).")
    args = parser.parse_args()
    sources = load_sources(args.sources)
    if args.step == "prepare":
        prepare(Path(args.run), sources)
    else:
        if not args.model:
            raise ValueError("Expected --model for score.")
        score(Path(args.run), sources, args.model)


if __name__ == "__main__":
    main()
