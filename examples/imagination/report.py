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

"""Compare policy evaluations in the README's reporting format.

Each ``--arms`` entry is ``<name>=<test eval dir>``, a ``run_protocol.sh`` test eval
holding one ``collect_rollouts.py`` run per test seed in ``seed_<s>/``, or one such
eval per SFT seed in ``train_<t>/``; all arms share the states and test seeds. A
state's success rate is its mean over all of its arm's episodes. The report gives
success at any step: the all-task table, each arm's SR per SFT seed and per test
seed, then each arm listed after ``--reference`` minus it, with a 95% paired bootstrap
interval over states, then a per-task table. ``--selections``
adds the kept episodes and frames per task of ``export_imagined.py`` datasets,
``--anchors`` the alarm rates of an ``anchor/select.py`` output
(``anchor/compare_anchors.py``'s rate table), ``--replay-kept`` the sim success and
failure of the kept episodes' open-loop replay (a ``replay_kept.py`` report), and
``--tasks`` keeps only those tasks' states, and
``--fidelity`` the open-loop table of a ``wm_fidelity.py`` report. Writes
``<out>.md`` and ``<out>.json``.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from anchor.compare_anchors import rate_table
from common import load_records

from rlinf.utils.logging import get_logger

logger = get_logger()

METRICS = {"success": "Success at any step"}


def load_seeds(run: Path) -> dict[int, list[dict]]:
    """Records per test seed of one model's test eval ``run``.

    A record without ``seed`` comes from a single-seed run that keeps its seed in
    ``summary.json``, as the evaluations written before episodes were keyed by seed.
    """
    seeds = defaultdict(list)
    for path in sorted(p for p in run.glob("seed_*") if p.is_dir()):
        run_seed = json.loads((path / "summary.json").read_text()).get("seed")
        for r in load_records(path):
            seed = r.get("seed", run_seed)
            if seed is None:
                raise ValueError(
                    f"Expected a seed in each record or in {path}/summary.json, "
                    "found neither."
                )
            seeds[seed].append(r)
    for seed, rows in seeds.items():
        ids = [r["state_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(
                f"Expected one episode per state for seed {seed} in {run}, found "
                f"{len(ids)} episodes on {len(set(ids))} states."
            )
    if not seeds:
        raise FileNotFoundError(f"Expected seed_<s> evaluations in {run}, found none.")
    return dict(seeds)


def load_arm(run: Path) -> dict[tuple[int | None, int], list[dict]]:
    """Records per (SFT seed, test seed) of ``run``; the SFT seed is None without ``train_<t>/``."""
    models = sorted(
        (p for p in run.glob("train_*") if p.is_dir()),
        key=lambda p: int(p.name.split("_", 1)[1]),
    )
    if not models:
        return {(None, s): rows for s, rows in load_seeds(run).items()}
    return {
        (int(m.name.split("_", 1)[1]), s): rows
        for m in models
        for s, rows in load_seeds(m).items()
    }


def success_rate(rows: list[dict], metric: str, tasks: list[int]) -> float:
    """Mean of the per-task success rates, in percent."""
    return float(
        np.mean(
            [
                100 * np.mean([r[metric] for r in rows if r["task_id"] == t])
                for t in tasks
            ]
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", required=True, help="<name>=<run dir>")
    parser.add_argument("--reference", default="Demos only")
    parser.add_argument("--out", required=True, help="Output path without suffix.")
    parser.add_argument("--selections", nargs="*", default=[])
    parser.add_argument(
        "--tasks", type=int, nargs="+", default=None, help="Only these task ids."
    )
    parser.add_argument("--anchors", default=None, help="anchors.json.")
    parser.add_argument(
        "--replay-kept", default=None, help="replay_kept.py report.json."
    )
    parser.add_argument("--fidelity", default=None)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def state_rates(records: list[dict], metric: str) -> dict[int, float]:
    by_state = defaultdict(list)
    for r in records:
        by_state[r["state_id"]].append(r[metric])
    return {s: float(np.mean(v)) for s, v in sorted(by_state.items())}


def bootstrap(diff: np.ndarray, resamples: int, seed: int) -> list[float]:
    """95% interval of the mean of per-state differences, resampling states."""
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (resamples, len(diff)))].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def main() -> None:
    args = parse_args()
    arms = dict(entry.split("=", 1) for entry in args.arms)
    if args.reference not in arms:
        raise ValueError(
            f"Expected --reference among {list(arms)}, got {args.reference}."
        )
    by_seed = {name: load_arm(Path(run)) for name, run in arms.items()}
    seeds = sorted({s for _, s in by_seed[args.reference]})
    for name, runs in by_seed.items():
        for train in {t for t, _ in runs}:
            found = sorted(s for t, s in runs if t == train)
            if found != seeds:
                raise ValueError(
                    f"Expected arm {name} (SFT seed {train}) on test seeds {seeds}, "
                    f"got {found}."
                )
    records = {
        name: [
            r
            for rows in runs.values()
            for r in rows
            if args.tasks is None or r["task_id"] in args.tasks
        ]
        for name, runs in by_seed.items()
    }
    train_seeds = {
        name: sorted({t for t, _ in runs if t is not None})
        for name, runs in by_seed.items()
    }
    task_of = {r["state_id"]: r["task_id"] for r in next(iter(records.values()))}
    task_index = {r["task"]: r["task_id"] for r in next(iter(records.values()))}
    states = sorted(task_of)
    for name, rows in records.items():
        if sorted({r["state_id"] for r in rows}) != states:
            raise ValueError(f"Expected arm {name} on the same states as the others.")
    tasks = sorted(set(task_of.values()))
    per_task_episodes = len(states) * len(seeds) // len(tasks)
    scope = f"All {len(tasks)}" if len(tasks) > 1 else f"Task {tasks[0]}"
    title = f"Test SR ({len(seeds)} test seeds, {per_task_episodes} episodes per task per model)"

    report = {
        "arms": arms,
        "reference": args.reference,
        "test_seeds": seeds,
        "sft_seeds": train_seeds,
    }
    lines = []
    for metric, label in METRICS.items():
        rates = {
            name: np.array(list(state_rates(rows, metric).values()))
            for name, rows in records.items()
        }
        task_ids = np.array([task_of[s] for s in states])
        task_sr = {
            name: {t: 100 * float(r[task_ids == t].mean()) for t in tasks}
            for name, r in rates.items()
        }
        overall = {
            name: float(np.mean(list(v.values()))) for name, v in task_sr.items()
        }
        deltas = {}
        names = list(arms)
        for name in names[names.index(args.reference) + 1 :]:
            r = rates[name]
            diff = 100 * (r - rates[args.reference])
            low, high = bootstrap(diff, args.resamples, args.seed)
            deltas[name] = {"mean": float(diff.mean()), "ci95": [low, high]}
        per_seed = {
            name: {
                "sft_seed": {
                    t: success_rate(
                        [r for (u, _), rows in runs.items() if u == t for r in rows],
                        metric,
                        tasks,
                    )
                    for t in train_seeds[name]
                },
                "test_seed": {
                    s: success_rate(
                        [r for (_, v), rows in runs.items() if v == s for r in rows],
                        metric,
                        tasks,
                    )
                    for s in seeds
                },
            }
            for name, runs in by_seed.items()
        }
        report[metric] = {
            "all": overall,
            "per_seed": per_seed,
            "per_task": task_sr,
            "minus_reference": deltas,
        }

        lines += [f"## {label}", ""]
        lines += table(
            [title, *arms],
            [
                [
                    f"**{scope}**",
                    *(f"**{overall[n]:.1f}%**" for n in arms),
                ]
            ],
        )
        lines.append("")
        for name in arms:
            parts = []
            for kind, label in (("sft_seed", "SFT seed"), ("test_seed", "test seed")):
                values = per_seed[name][kind]
                if values:
                    keys = " / ".join(str(k) for k in values)
                    sr = " / ".join(f"{v:.1f}" for v in values.values())
                    parts.append(f"{label} {keys}: {sr}")
            lines.append(f"- {name}, " + "; ".join(parts))
        lines.append("")
        for name, d in deltas.items():
            low, high = d["ci95"]
            lines.append(
                f"- {name} minus {args.reference}: {d['mean']:+.1f} [{low:+.1f}, {high:+.1f}]"
            )
        lines.append("")
        lines += table(
            ["Task", *(str(t) for t in tasks)],
            [[n, *(f"{task_sr[n][t]:.0f}" for t in tasks)] for n in arms],
        )
        lines.append("")

    if args.selections:
        kept = {}
        for path in args.selections:
            selection = json.loads((Path(path) / "selection.json").read_text())
            for task, v in selection["per_task"].items():
                kept[task_index[task]] = v
        report["kept"] = kept
        lines += ["## Kept imagined data", ""]
        lines += table(
            ["Task", "States", "Episodes", "Frames"],
            [
                [str(t), str(v["states"]), str(v["episodes"]), str(v["frames"])]
                for t, v in sorted(kept.items())
            ],
        )
        lines.append("")

    if args.anchors:
        anchors = json.loads(Path(args.anchors).read_text())
        report["anchors"] = args.anchors
        lines += ["## Anchor detection", ""]
        lines += rate_table(anchors)
        lines += [
            "",
            "- An alarm is a predicted failure; TPR: failures alarmed, FPR: successes "
            "alarmed before their first success.",
            "",
        ]

    if args.replay_kept:
        replay = json.loads(Path(args.replay_kept).read_text())
        report["replay_kept"] = {"all": replay["all"], "per_task": replay["per_task"]}
        rows = [("All", replay["all"]), *replay["per_task"].items()]
        lines += ["## Open-loop check of kept data", ""]
        lines += table(
            ["Task", "Kept episodes", "Sim success", "Sim failure"],
            [
                [
                    name,
                    str(v["kept"]),
                    f"{v['sim_success']} ({v['sim_success_pct']}%)",
                    f"{v['sim_failure']} ({v['sim_failure_pct']}%)",
                ]
                for name, v in rows
            ],
        )
        everything = replay["all"]
        lines += [
            "",
            f"- Sim success: {replay['sim_success_definition']}.",
            f"- Replays matching their real source up to the anchor: "
            f"{everything['prefix_exact']}/{everything['kept']} "
            f"({everything['anchored']} start after step 0).",
            "",
        ]

    if args.fidelity:
        open_loop = json.loads(Path(args.fidelity).read_text())["open_loop"]
        report["open_loop"] = open_loop
        keys = (
            "sim_success_rate",
            "real_judge_success_rate",
            "replay_judge_success_rate",
            "disagreement",
            "fake_success",
            "missed_success",
        )
        rows = [
            [t, *(f"{100 * v[k]:.1f}%" for k in keys)]
            for t, v in open_loop["per_task"].items()
        ]
        rows.append(["All", *(f"{100 * open_loop[k]:.1f}%" for k in keys)])
        lines += ["## Open-loop disagreement", ""]
        lines += table(
            [
                "Task",
                "Real SR (sim)",
                "Real SR (judge)",
                "Replay SR (judge)",
                "Disagreement",
                "Fake successes",
                "Missed successes",
            ],
            rows,
        )
        lines.append("")

    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    out.with_suffix(".md").write_text("\n".join(lines))
    logger.info("\n".join(lines))


if __name__ == "__main__":
    main()
