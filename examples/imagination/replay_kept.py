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

"""Summarize the open-loop LIBERO replay of the kept imagined episodes.

``--replays`` are ``collect_rollouts.py --prefix-real --replay-kept`` runs that
together replayed each episode the ``export_imagined.py`` datasets ``--datasets``
kept, once. Writes ``--out`` (``report.json``), per task and for all tasks:

- ``kept``: kept episodes;
- ``sim_success``: replays that succeed in sim, ``collect_rollouts.py``'s ``success``
  (the goal check passed at any replayed step), as a count and a percentage;
- ``sim_failure``: replays that do not, the same way;
- ``anchored``: kept episodes that start after step 0;
- ``prefix_exact``: replays whose frames up to the anchor step (the reset frame at
  step 0) equal their real source's.

It measures the kept data only; the export does not depend on it.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import episode_name, load_records

from rlinf.utils.logging import get_logger

logger = get_logger()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", nargs="+", required=True, help="Replay runs.")
    parser.add_argument(
        "--datasets", nargs="+", required=True, help="export_imagined.py outputs."
    )
    parser.add_argument("--out", required=True, help="report.json to write.")
    return parser.parse_args()


def rates(records: list[dict]) -> dict:
    kept = len(records)
    success = sum(r["success"] for r in records)

    def pct(count: int) -> float | None:
        return round(100 * count / kept, 1) if kept else None

    return {
        "kept": kept,
        "sim_success": success,
        "sim_success_pct": pct(success),
        "sim_failure": kept - success,
        "sim_failure_pct": pct(kept - success),
        "anchored": sum(r["anchor_step"] > 0 for r in records),
        "prefix_exact": sum(r["prefix_max_diff"] == 0 for r in records),
    }


def main() -> None:
    args = parse_args()
    kept = []
    for dataset in args.datasets:
        with open(Path(dataset) / "meta" / "episodes.jsonl") as f:
            kept += [json.loads(line)["source"] for line in f]
    replayed = defaultdict(list)
    for run in args.replays:
        for record in load_records(Path(run)):
            replayed[episode_name(record["state_id"], record["rerun"])].append(record)
    twice = sorted(name for name, rows in replayed.items() if len(rows) > 1)
    missing = sorted(set(kept) - set(replayed))
    extra = sorted(set(replayed) - set(kept))
    if twice or missing or extra:
        raise ValueError(
            f"Expected each kept episode replayed once, found {len(missing)} missing "
            f"({missing[:5]}), {len(twice)} replayed twice ({twice[:5]}), "
            f"{len(extra)} not kept ({extra[:5]})."
        )
    records = [replayed[name][0] for name in sorted(kept)]
    by_task = defaultdict(list)
    for record in records:
        by_task[record["task_id"]].append(record)
    report = {
        "replays": [str(Path(run).resolve()) for run in args.replays],
        "datasets": [str(Path(d).resolve()) for d in args.datasets],
        "sim_success_definition": "collect_rollouts.py success: the goal check "
        "passed at any replayed step (the real source's actions up to the anchor "
        "step, then the kept actions)",
        "all": rates(records),
        "per_task": {
            str(task): {"task": rows[0]["task"], **rates(rows)}
            for task, rows in sorted(by_task.items())
        },
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    lines = ["| Task | Kept | Anchored | Sim success | Sim failure | Prefix exact |"]
    for name, v in [("All", report["all"]), *report["per_task"].items()]:
        lines.append(
            f"| {name} | {v['kept']} | {v['anchored']} | {v['sim_success']} "
            f"({v['sim_success_pct']}%) | {v['sim_failure']} ({v['sim_failure_pct']}%) "
            f"| {v['prefix_exact']} |"
        )
    logger.info(f"Wrote {args.out}\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
