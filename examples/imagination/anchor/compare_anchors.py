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

"""Compare the anchors of several ``select.py`` outputs.

For each ``anchors.json`` (labeled by its methods, or by ``--labels``), prints as
Markdown:

- separation: the AUROC of an episode's largest ratio of score to threshold (1 is at
  threshold for every method) within its first ``H`` steps, failures against
  successes that have not succeeded by step ``H`` (both still trying), for several
  ``H``;
- alarms: failures alarmed, successes alarmed before their first success, and the
  anchor steps of failures, overall and per task.

``--report`` also writes each file's rate table to a Markdown file, all tasks and then
one row per task. An alarm is a predicted failure: TPR is the share of failures alarmed
(FNR = 1 - TPR), FPR the share of successes alarmed before their first success (TNR = 1
- FPR). Episodes of tasks the detector left uncalibrated, and the detector's own
calibration episodes, are left out of the rates and the separation. The median anchor is
over the anchored episodes, and states anchored / abandoned counts the states with start
points in ``sources`` and those without, which get no imagined rollouts.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HORIZONS = (64, 96, 128, 160, 192)
RATE_HEADER = (
    "Task",
    "Failures",
    "Successes",
    "TPR",
    "TNR",
    "FPR",
    "FNR",
    "Median anchor",
    "States anchored / abandoned",
)


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a positive outranks a negative, ties counting half."""
    if not len(positive) or not len(negative):
        return float("nan")
    greater = (positive[:, None] > negative[None]).mean()
    ties = (positive[:, None] == negative[None]).mean()
    return float(greater + 0.5 * ties)


def percent(count: int, total: int) -> str:
    return f"{100 * count / total:.1f}%" if total else "-"


def table(header: Sequence[str], rows: list[list[str]]) -> list[str]:
    """The lines of a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def scored(rows: list[dict]) -> list[dict]:
    """The episodes that count: of calibrated tasks, and not calibration episodes."""
    return [r for r in rows if r["ratio"] is not None and not r["calibration"]]


@dataclass
class AlarmCounts:
    """Alarms of ``scored`` episodes; ``early``: successes alarmed before succeeding."""

    failed: int
    succeeded: int
    alarmed: int
    early: int
    anchors: list[int]

    @classmethod
    def of(cls, rows: list[dict]) -> "AlarmCounts":
        failed = [r for r in rows if not r["success"]]
        succeeded = [r for r in rows if r["success"]]
        return cls(
            failed=len(failed),
            succeeded=len(succeeded),
            alarmed=sum(r["anchor_reason"] == "alarm" for r in failed),
            early=sum(
                0 <= r["alarm_step"] < r["first_success_step"] for r in succeeded
            ),
            anchors=[r["anchor_step"] for r in rows if r["anchor_step"] is not None],
        )


def rate_row(name: str, rows: list[dict], sources: dict[str, list]) -> list[str]:
    """One rate-table row over ``rows`` (``anchors.json`` episodes) and the states'
    ``sources``."""
    states = {str(r["state_id"]) for r in rows}
    anchored = states & set(sources)
    c = AlarmCounts.of(scored(rows))
    return [
        name,
        str(c.failed),
        str(c.succeeded),
        percent(c.alarmed, c.failed),
        percent(c.succeeded - c.early, c.succeeded),
        percent(c.early, c.succeeded),
        percent(c.failed - c.alarmed, c.failed),
        f"{np.median(c.anchors):.0f}" if c.anchors else "-",
        f"{len(anchored)} / {len(states - anchored)}",
    ]


def rate_table(data: dict) -> list[str]:
    """Markdown rate table of an ``anchors.json``: all tasks, then each task."""
    rows, sources = data["episodes"], data["sources"]
    rate_rows = [rate_row("All", rows, sources)]
    for task in sorted({r["task_id"] for r in rows}):
        task_rows = [r for r in rows if r["task_id"] == task]
        rate_rows.append(rate_row(str(task), task_rows, sources))
    return table(RATE_HEADER, rate_rows)


class Anchors:
    def __init__(self, path: Path, label: str | None):
        data = json.loads(path.read_text())
        self.data = data
        combine = f" {data['settings']['combine']} "
        self.label = label or combine.join(data["methods"])
        rows = scored(data["episodes"])
        self.rows = rows
        self.chunk = data["chunk"]
        self.ratio = np.array([r["ratio"] for r in rows])
        self.success = np.array([r["success"] for r in rows])
        self.first_success = np.array([r["first_success_step"] for r in rows])
        self.task = np.array([r["task_id"] for r in rows])

    def separation(self, steps: int) -> str:
        chunks = steps // self.chunk
        peak = self.ratio[:, :chunks].max(axis=1)
        trying = self.success & (self.first_success > steps)
        value = auroc(peak[~self.success], peak[trying])
        return f"{value:.3f} ({trying.sum()})"

    def alarms(self, mask: np.ndarray) -> str:
        c = AlarmCounts.of([r for r, keep in zip(self.rows, mask) if keep])
        where = (
            f"{np.median(c.anchors):.0f} ({np.percentile(c.anchors, 25):.0f}-"
            f"{np.percentile(c.anchors, 75):.0f})"
            if c.anchors
            else "-"
        )
        return f"{c.alarmed}/{c.failed} | {c.early}/{c.succeeded} | {where}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchors", nargs="+", type=Path, help="anchors.json files.")
    parser.add_argument("--labels", nargs="+", help="One label per file.")
    parser.add_argument(
        "--report", type=Path, help="Markdown file for the rate tables."
    )
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.anchors):
        raise ValueError(
            f"Expected one label per file ({len(args.anchors)}), got "
            f"{len(args.labels)}."
        )
    labels = args.labels or [None] * len(args.anchors)
    runs = [Anchors(path, label) for path, label in zip(args.anchors, labels)]

    print("## Separation (AUROC; failures vs. successes still trying at step H)\n")
    print("In parentheses: successes still trying.\n")
    print("| Method | " + " | ".join(f"H = {h}" for h in HORIZONS) + " |")
    print("|---" * (len(HORIZONS) + 1) + "|")
    for run in runs:
        values = " | ".join(run.separation(h) for h in HORIZONS)
        print(f"| {run.label} | {values} |")

    header = "Failures alarmed | Successes alarmed early | Anchor step, median (IQR)"
    print("\n## Alarms, all tasks\n")
    print(f"| Method | {header} |\n|---|---|---|---|")
    for run in runs:
        print(f"| {run.label} | {run.alarms(np.ones(len(run.rows), bool))} |")

    print("\n## Alarms per task\n")
    print(f"| Task | Method | {header} |\n|---|---|---|---|---|")
    for task in sorted(set(runs[0].task.tolist())):
        for run in runs:
            print(f"| {task} | {run.label} | {run.alarms(run.task == task)} |")

    if args.report:
        lines = []
        for path, run in zip(args.anchors, runs):
            lines += [f"## Anchor detection: {run.label}", "", f"`{path}`", ""]
            lines += rate_table(run.data) + [""]
        lines += [
            "- An alarm is a predicted failure.",
            "- TPR: failures alarmed / failures; FNR = 1 - TPR.",
            "- FPR: successes alarmed before their first success / successes; "
            "TNR = 1 - FPR.",
            "- Rates leave out uncalibrated tasks and the calibration episodes.",
            "- Median anchor: over the anchored episodes, failures and alarmed successes.",
            "- States anchored / abandoned: states with anchors in `sources` / "
            "states without, which get no imagined rollouts.",
            "",
        ]
        args.report.write_text("\n".join(lines))
        print(f"\nWrote {args.report}")


if __name__ == "__main__":
    main()
