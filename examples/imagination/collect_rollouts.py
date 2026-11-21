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

"""Roll out a frame-history policy in LIBERO and save every episode with its init state.

``--model-cfg`` selects the Multitask DiT policy config; ``--ckpt`` is its
SFT ``full_weights.pt``.

Each episode is written to ``<out>/episodes/state_<id>_rerun_<k>.npz`` with the
main-camera frames (the reset frame plus one per step), the executed actions, the
simulator's per-step goal check (``step_success``), and the LIBERO task, trial, and
init-state ids. ``summary.json`` holds the success rates.

Every episode runs to ``max_episode_steps``, a ``--prefix-real`` replay to the end of
its actions. ``first_success_step`` marks where it would end with
``ignore_terminations: False`` and ``success_at_end`` is its outcome with ``True``;
``--ignore-terminations`` sets the env flag itself.
``--videos-per-task`` writes that many mp4s per task to ``<out>/videos``.

``--replay-actions <run>`` replays the stored actions of every episode in
``<run>/episodes`` open loop from the same init state instead of running the policy:
the replay test for imagined episodes. ``--init-states-dir`` must be the split the
run started from. ``--part k/n`` takes every n-th job from the k-th, so several
processes can share one run.

``--prefix-real <real run>`` replays episodes that start from a real episode's frame
(``imagine_rollouts.py`` episodes, which record ``anchor_step`` and ``source_rerun``):
each replays its source episode's actions (the same state, rerun ``source_rerun``,
in ``<real run>``) up to ``anchor_step``, then its own. LIBERO places the fixtures by
an env's seed, which the vector env derives from the batch slot, so each episode
runs in its source's batch slot, with the real run's ``num_envs`` and seed: the
replayed frames up to ``anchor_step`` then equal the source's, and
``prefix_max_diff`` records their largest pixel difference. At seed 0 a smaller
``--num-envs`` replays only the episodes whose source slot is below it, since slot
``i`` is then seeded ``i`` at any batch size. ``--replay-kept`` replays
only the episodes that ``export_imagined.py`` datasets kept, each up to its exported
length. ``success`` is the goal check at any replayed step, the source's steps
included. With ``--prefix-real``, ``--part`` takes every n-th batch instead of job.
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import imageio
import numpy as np
import torch
from common import (
    episode_name,
    load_policy,
    load_records,
    parse_ids,
    recorded_layout,
    save_episode,
    write_summary,
)
from omegaconf import OmegaConf

from rlinf.utils.logging import get_logger

logger = get_logger()

REPO_PATH = Path(__file__).resolve().parents[2]
ENV_CFG = REPO_PATH / "examples/embodiment/config/env/libero_spatial.yaml"
DEFAULT_MODEL_CFG = REPO_PATH / "examples/embodiment/config/model/multitask_dit.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt",
        default=None,
        help="Policy full_weights.pt; unused with --replay-actions.",
    )
    parser.add_argument(
        "--model-cfg",
        default=str(DEFAULT_MODEL_CFG),
        help="Model config YAML the checkpoint was trained with.",
    )
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument(
        "--trials",
        default=None,
        help="Trial ids per task, as 'a-b' (inclusive) or a comma list; "
        "default: every state.",
    )
    parser.add_argument(
        "--init-states-dir",
        default=None,
        help="A split directory written by sample_init_states.py; "
        "default: the benchmark (test) states.",
    )
    parser.add_argument(
        "--tasks",
        default=None,
        help="Task ids, as 'a-b' (inclusive) or a comma list; default: every task.",
    )
    parser.add_argument(
        "--reruns",
        type=int,
        default=1,
        help="Rollouts per state from this seed; test evaluation runs 1 per seed.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Envs per batch; default 50, or the --prefix-real run's.",
    )
    parser.add_argument("--max-episode-steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ignore-terminations", action="store_true")
    parser.add_argument("--videos-per-task", type=int, default=0)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument(
        "--replay-actions",
        default=None,
        help="A rollout run whose episodes' actions are replayed instead of the policy.",
    )
    parser.add_argument(
        "--prefix-real",
        default=None,
        help="With --replay-actions: the collect_rollouts.py run the episodes start "
        "from; each replays its source's actions up to its anchor step first.",
    )
    parser.add_argument(
        "--replay-kept",
        nargs="+",
        default=None,
        help="With --prefix-real: export_imagined.py datasets; replays only the "
        "episodes they kept, each up to its exported length.",
    )
    parser.add_argument(
        "--part", default="0/1", help="'k/n': run jobs k, k + n, ... of the list."
    )
    args = parser.parse_args()
    if args.ckpt is None and args.replay_actions is None:
        parser.error("--ckpt is required unless --replay-actions is given.")
    if args.prefix_real and not args.replay_actions:
        parser.error("--prefix-real needs --replay-actions.")
    if args.replay_kept and not args.prefix_real:
        parser.error("--replay-kept needs --prefix-real.")
    return args


def replay_jobs(run: Path, max_episode_steps: int) -> list[tuple]:
    """``(state_id, task_id, trial_id, rerun, actions)`` of every episode in ``run``."""
    jobs = []
    for path in sorted((run / "episodes").glob("*.npz")):
        with np.load(path) as episode:
            actions = episode["actions"]
            if len(actions) != max_episode_steps:
                raise ValueError(
                    f"Expected {max_episode_steps} actions in {path.name}, got "
                    f"{len(actions)}; anchored episodes replay with --prefix-real."
                )
            jobs.append(
                (
                    int(episode["state_id"]),
                    int(episode["task_id"]),
                    int(episode["trial_id"]),
                    int(episode["rerun"]),
                    actions.astype(np.float32),
                )
            )
    if not jobs:
        raise FileNotFoundError(f"Expected episodes in {run / 'episodes'}, found none.")
    return jobs


def kept_lengths(datasets: list[str], rollouts: Path) -> dict[str, int]:
    """Exported length of each episode that the ``export_imagined.py`` datasets kept
    from ``rollouts``."""
    lengths = {}
    for dataset in map(Path, datasets):
        selection = json.loads((dataset / "selection.json").read_text())
        if Path(selection["rollouts"]) != rollouts.resolve():
            raise ValueError(
                f"Expected {dataset} exported from {rollouts.resolve()}, found "
                f"{selection['rollouts']}."
            )
        with open(dataset / "meta" / "episodes.jsonl") as f:
            for line in f:
                row = json.loads(line)
                lengths[row["source"]] = row["length"]
    return lengths


def original_slots(real: Path, num_envs: int) -> dict[tuple[int, int], int]:
    """Batch slot of each ``(state_id, rerun)`` episode in the run ``real``.

    collect_rollouts.py runs its jobs in the order (rerun, trial, task) in batches of
    ``num_envs``, so a job's slot is its position modulo ``num_envs``:
    ``(rerun * trials + trial) * tasks + task`` when every task has every trial. The
    position is the episode's index in ``real``'s recorded ``episodes_list``.
    """
    records = load_records(real)
    order = [(r["rerun"], r["trial_id"], r["task_id"]) for r in records]
    if order != sorted(order):
        raise ValueError(
            f"Expected the episodes of {real} in collect_rollouts.py's job order "
            "(rerun, trial, task), found another order."
        )
    return {(r["state_id"], r["rerun"]): i % num_envs for i, r in enumerate(records)}


def prefix_jobs(
    run: Path,
    real: Path,
    lengths: dict[str, int] | None,
    num_envs: int,
    max_episode_steps: int,
) -> list[tuple]:
    """``(state_id, task_id, trial_id, rerun, actions, anchor_step, source_rerun,
    slot)`` of each episode in ``run``, or of each in ``lengths`` cut to its length.

    ``actions`` are the source episode's up to the anchor step, then the episode's
    own; ``slot`` is the source's batch slot in ``real``.
    """
    slots = original_slots(real, num_envs)
    if lengths is None:
        names = sorted(path.stem for path in (run / "episodes").glob("*.npz"))
    else:
        names = sorted(lengths)
    jobs = []
    for name in names:
        with np.load(run / "episodes" / f"{name}.npz") as episode:
            if "anchor_step" not in episode or "source_rerun" not in episode:
                raise ValueError(
                    f"Expected anchor_step and source_rerun in {name}.npz, as "
                    "imagine_rollouts.py records them, found none."
                )
            ids = [int(episode[k]) for k in ("state_id", "task_id", "trial_id")]
            rerun = int(episode["rerun"])
            anchor = int(episode["anchor_step"])
            source_rerun = int(episode["source_rerun"])
            own = episode["actions"][: lengths[name] if lengths is not None else None]
        source = episode_name(ids[0], source_rerun)
        with np.load(real / "episodes" / f"{source}.npz") as episode:
            prefix = episode["actions"][:anchor]
        if len(prefix) != anchor:
            raise ValueError(
                f"Expected {anchor} actions in {source} for {name}, got {len(prefix)}."
            )
        actions = np.concatenate([prefix, own]).astype(np.float32)
        if len(actions) > max_episode_steps:
            raise ValueError(
                f"Expected at most {max_episode_steps} steps for {name}, got "
                f"{len(actions)}."
            )
        slot = slots[(ids[0], source_rerun)]
        jobs.append((*ids, rerun, actions, anchor, source_rerun, slot))
    return jobs


def slot_batches(jobs: list[tuple], num_envs: int) -> list[list]:
    """Batches of ``num_envs`` slots holding each job in its slot (its last field);
    empty slots are None. A slot's jobs go longest first, so a batch's jobs have
    about the same length."""
    queues = defaultdict(list)
    for job in sorted(jobs, key=lambda job: (-len(job[4]), job[0], job[3])):
        queues[job[-1]].append(job)
    num_batches = max(map(len, queues.values()), default=0)
    return [
        [queues[s][b] if b < len(queues[s]) else None for s in range(num_envs)]
        for b in range(num_batches)
    ]


def build_env(args: argparse.Namespace):
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    cfg = OmegaConf.load(ENV_CFG)
    cfg.ignore_terminations = args.ignore_terminations
    cfg.auto_reset = False
    cfg.is_eval = False
    cfg.use_fixed_reset_state_ids = False
    cfg.max_episode_steps = args.max_episode_steps
    cfg.max_steps_per_rollout_epoch = args.max_episode_steps
    cfg.seed = args.seed
    cfg.init_states_dir = args.init_states_dir
    cfg.video_cfg.save_video = False
    return LiberoEnv(
        cfg,
        num_envs=args.num_envs,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
    )


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    num_actions = OmegaConf.load(args.model_cfg).num_action_chunks
    if args.max_episode_steps % num_actions != 0:
        raise ValueError(
            f"Expected --max-episode-steps divisible by num_action_chunks="
            f"{num_actions}, got {args.max_episode_steps}."
        )
    num_chunks = args.max_episode_steps // num_actions

    replay = args.replay_actions is not None
    prefix = args.prefix_real is not None
    if prefix:
        real = Path(args.prefix_real)
        recorded_envs, seed = recorded_layout(real)
        if seed not in (None, args.seed):
            raise ValueError(f"Expected --seed {seed} as in {real}, got {args.seed}.")
        if args.num_envs is None:
            args.num_envs = recorded_envs
        elif args.num_envs != recorded_envs and not (
            args.seed == 0 and args.num_envs < recorded_envs
        ):
            raise ValueError(
                f"Expected --num-envs {recorded_envs} as in {real}, or fewer at seed "
                f"0, got {args.num_envs} at seed {args.seed}."
            )
    elif args.num_envs is None:
        args.num_envs = 50
    env = build_env(args)
    policy = None if replay else load_policy(args.model_cfg, args.ckpt, num_chunks)

    bins = np.asarray(env.trial_id_bins)
    trials = parse_ids(args.trials) if args.trials else list(range(bins.max()))
    tasks = parse_ids(args.tasks) if args.tasks else list(range(len(bins)))
    starts = np.concatenate([[0], np.cumsum(bins)[:-1]])
    if prefix:
        run = Path(args.replay_actions)
        lengths = kept_lengths(args.replay_kept, run) if args.replay_kept else None
        jobs = prefix_jobs(run, real, lengths, recorded_envs, args.max_episode_steps)
        skipped = sum(job[-1] >= args.num_envs for job in jobs)
        jobs = [job for job in jobs if job[-1] < args.num_envs]
        if skipped:
            logger.info(
                f"Skipping {skipped} episodes whose source slot is {args.num_envs} or "
                f"above"
            )
    elif replay:
        jobs = replay_jobs(Path(args.replay_actions), args.max_episode_steps)
    if replay:
        for state_id, task, trial, *_ in jobs:
            if state_id != starts[task] + trial:
                raise ValueError(
                    f"Expected state_id {starts[task] + trial} for task {task} trial "
                    f"{trial} in --init-states-dir, got {state_id}; is it the run's split?"
                )
    else:
        jobs = [
            (int(starts[task] + trial), task, trial, rerun, None)
            for rerun in range(args.reruns)
            for trial in trials
            for task in tasks
            if trial < bins[task]
        ]
    part, num_parts = (int(x) for x in args.part.split("/"))
    if prefix:
        batches = slot_batches(jobs, args.num_envs)[part::num_parts]
    else:
        jobs = jobs[part::num_parts]
        batches = [
            jobs[start : start + args.num_envs]
            for start in range(0, len(jobs), args.num_envs)
        ]
    num_jobs = sum(job is not None for batch in batches for job in batch)
    logger.info(
        f"{num_jobs} episodes ({'replay of ' + args.replay_actions if replay else 'policy'}"
        f"{', after the source actions of ' + args.prefix_real if prefix else ''}, "
        f"part {args.part}), {len(batches)} batches, {args.num_envs} envs per batch"
    )

    records = []
    for batch in batches:
        first_job = next(job for job in batch if job is not None)
        # The env needs a full batch; empty and padding slots repeat a job and are
        # dropped.
        padded = [job or first_job for job in batch]
        padded += [first_job] * (args.num_envs - len(batch))
        env.is_start = False
        obs, _ = env.reset(reset_state_ids=np.array([job[0] for job in padded]))
        batch_chunks = num_chunks
        if replay:
            longest = max(len(job[4]) for job in padded)
            batch_chunks = -(-longest // num_actions)
            stored = np.zeros((len(padded), batch_chunks * num_actions, 7), np.float32)
            for slot, job in enumerate(padded):
                stored[slot, : len(job[4])] = job[4]
        else:
            policy.reset()

        frames = [obs["main_images"].numpy().copy()]
        actions, success = [], []
        for c in range(batch_chunks):
            if replay:
                chunk = torch.from_numpy(
                    stored[:, c * num_actions : (c + 1) * num_actions]
                )
            else:
                chunk, _ = policy.predict_action_batch(obs)
            for i in range(num_actions):
                step_action = chunk[:, i].numpy()
                obs, _, terminations, _, infos = env.step(step_action, auto_reset=False)
                # With ignore_terminations the env zeroes terminations and keeps
                # the goal check in success_at_end.
                if args.ignore_terminations:
                    terminations = infos["episode"]["success_at_end"]
                frames.append(obs["main_images"].numpy().copy())
                actions.append(step_action)
                success.append(np.asarray(terminations).copy())

        frames = np.stack(frames, axis=1)  # [B, T + 1, H, W, 3]
        actions = np.stack(actions, axis=1)  # [B, T, 7]
        success = np.stack(success, axis=1)  # [B, T]
        for slot, job in enumerate(batch):
            if job is None:
                continue
            state_id, task, trial, rerun = job[:4]
            steps = len(job[4]) if replay else args.max_episode_steps
            hits = np.flatnonzero(success[slot, :steps])
            first = int(hits[0]) + 1 if len(hits) else -1
            record = {
                "state_id": state_id,
                "task_id": task,
                "trial_id": trial,
                "rerun": rerun,
                "task": env.task_descriptions[slot],
                "success": bool(len(hits)),
                "first_success_step": first,
                "success_at_end": bool(steps and success[slot, steps - 1]),
            }
            if prefix:
                anchor, source_rerun = job[5], job[6]
                source = episode_name(state_id, source_rerun)
                with np.load(real / "episodes" / f"{source}.npz") as episode:
                    expected = episode["frames"][: anchor + 1].astype(np.int16)
                replayed = frames[slot, : anchor + 1].astype(np.int16)
                record.update(
                    anchor_step=anchor,
                    source_rerun=source_rerun,
                    slot=slot,
                    prefix_max_diff=int(np.abs(replayed - expected).max()),
                )
            save_episode(
                out,
                record,
                frames=frames[slot, : steps + 1],
                actions=actions[slot, :steps],
                step_success=success[slot, :steps],
            )
            records.append(record)
            num_task_videos = sum(
                1 for r in records[:-1] if r["task_id"] == task and r.get("video")
            )
            if num_task_videos < args.videos_per_task:
                video = (
                    out
                    / "videos"
                    / (
                        f"task_{task}_state_{state_id:03d}_rerun_{rerun}_"
                        f"{'success' if record['success'] else 'fail'}.mp4"
                    )
                )
                video.parent.mkdir(exist_ok=True)
                imageio.mimwrite(video, frames[slot, : steps + 1], fps=args.video_fps)
                record["video"] = str(video.relative_to(out))
        done = len(records)
        rate = np.mean([r["success"] for r in records])
        logger.info(f"{done}/{num_jobs} episodes, success rate so far {rate:.3f}")

    summary = write_summary(
        out,
        records,
        ckpt=os.path.abspath(args.ckpt) if args.ckpt else None,
        replay_actions=args.replay_actions,
        prefix_real=args.prefix_real,
        replay_kept=args.replay_kept,
        part=args.part,
        num_envs=args.num_envs,
        seed=args.seed,
        model_cfg=os.path.abspath(args.model_cfg),
        init_states_dir=args.init_states_dir,
        trials=trials,
        reruns=args.reruns,
    )
    logger.info(
        f"Success rate {summary['success_rate']:.3f} over {len(records)} episodes "
        f"(success at step {args.max_episode_steps}: "
        f"{summary['success_at_end_rate']:.3f})"
    )
    if prefix:
        exact = sum(r["prefix_max_diff"] == 0 for r in records)
        logger.info(f"{exact}/{len(records)} replays match their source's frames")
    env.env.close()


if __name__ == "__main__":
    main()
