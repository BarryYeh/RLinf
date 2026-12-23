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

A policy run makes one pass over the states per ``--seeds`` seed, one rollout per
state each. A seed sets the LIBERO env seeds and the policy's sampling noise: each
pass seeds torch, loads the policy and builds the env afresh, so a pass is the same
in any seed list. Each episode is written to ``<out>/episodes/state_<id>_seed_<s>.npz``
with the main-camera frames (the reset frame plus one per step), the executed
actions, the simulator's per-step goal check (``step_success``), and the LIBERO task,
trial, and init-state ids. ``summary.json`` holds the success rates.

Every episode runs to ``max_episode_steps``, a ``--prefix-real`` replay to the end of
its actions. ``first_success_step`` marks where it would end with
``ignore_terminations: False`` and ``success_at_end`` is its outcome with ``True``;
``--ignore-terminations`` sets the env flag itself.
``--videos-per-task`` writes that many mp4s per task to ``<out>/videos``.

``--replay-actions <run>`` replays the stored actions of every episode in
``<run>/episodes`` open loop from the same init state instead of running the policy,
at the one seed in ``--seeds``: the replay test for imagined episodes. A replay keeps
its episode's name and ``seed`` or ``sample``. ``--init-states-dir`` must be the split
the run started from. ``--part k/n`` takes every n-th job from the k-th, so several
processes can share one run.

``--prefix-real <real run>`` replays episodes that start from a real episode's frame
(``imagine_rollouts.py`` episodes, which record ``anchor_step`` and ``source_seed``):
each replays its source episode's actions (the same state, seed ``source_seed``, in
``<real run>``) up to ``anchor_step``, then its own. LIBERO places the fixtures by an
env's seed, which the vector env derives from the pass seed and the batch slot, so
each episode runs at its source's seed, in its source's batch slot, with the real
run's ``num_envs``: the replayed frames up to ``anchor_step`` then equal the
source's, and ``prefix_max_diff`` records their largest pixel difference. A smaller
``--num-envs`` works only for sources of seed 0, whose slot ``i`` is seeded ``i`` at
any batch size, and replays only the episodes whose source slot is below it.
``--replay-kept`` replays only the episodes that ``export_imagined.py`` datasets kept,
each up to its exported length. ``success`` is the goal check at any replayed step,
the source's steps included. With ``--prefix-real``, ``--part`` takes every n-th
batch instead of job.
"""

import argparse
import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import imageio
import numpy as np
import torch
from common import (
    DEFAULT_MODEL_CFG,
    REPO_PATH,
    episode_key,
    episode_name,
    load_policy,
    load_records,
    parse_ids,
    read_jsonl,
    real_name,
    recorded_num_envs,
    run_seeds,
    save_episodes,
    write_summary,
)
from omegaconf import OmegaConf

from rlinf.utils.logging import get_logger

logger = get_logger()

ENV_CFG = REPO_PATH / "examples/embodiment/config/env/libero_spatial.yaml"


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
        "--seeds",
        default=None,
        help="Comma list of seeds, one pass over the states each (default 0); a "
        "replay takes one. Not with --prefix-real, which runs at each source's seed.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Envs per batch; default 50, or the --prefix-real run's.",
    )
    parser.add_argument("--max-episode-steps", type=int, default=240)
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
    if args.prefix_real and args.seeds is not None:
        parser.error("--prefix-real runs at each source's seed; drop --seeds.")
    args.seeds = [int(x) for x in (args.seeds or "0").split(",")]
    if len(set(args.seeds)) != len(args.seeds):
        parser.error(f"Expected distinct --seeds, got {args.seeds}.")
    if args.replay_actions and not args.prefix_real and len(args.seeds) != 1:
        parser.error(f"Expected one seed for --replay-actions, got {args.seeds}.")
    return args


def policy_jobs(
    seeds: list[int],
    trials: list[int],
    tasks: list[int],
    bins: np.ndarray,
    starts: np.ndarray,
) -> list[dict]:
    """One job per seed, trial and task that has the trial, in that order.

    ``bins`` holds each task's number of states and ``starts`` its first state id.
    """
    return [
        {
            "state_id": int(starts[task] + trial),
            "task_id": task,
            "trial_id": trial,
            "seed": seed,
            "env_seed": seed,
        }
        for seed in seeds
        for trial in trials
        for task in tasks
        if trial < bins[task]
    ]


def replay_jobs(run: Path, max_episode_steps: int, env_seed: int) -> list[dict]:
    """Each episode of ``run`` as a job: its ids, ``seed`` or ``sample``, and actions,
    replayed at ``env_seed``."""
    jobs = []
    for path in sorted((run / "episodes").glob("*.npz")):
        with np.load(path) as episode:
            actions = episode["actions"]
            if len(actions) != max_episode_steps:
                raise ValueError(
                    f"Expected {max_episode_steps} actions in {path.name}, got "
                    f"{len(actions)}; anchored episodes replay with --prefix-real."
                )
            key = episode_key(episode, path.name)
            jobs.append(
                {
                    **{k: int(episode[k]) for k in ("state_id", "task_id", "trial_id")},
                    key: int(episode[key]),
                    "actions": actions.astype(np.float32),
                    "env_seed": env_seed,
                }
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
        for row in read_jsonl(dataset / "meta" / "episodes.jsonl"):
            lengths[row["source"]] = row["length"]
    return lengths


def original_slots(real: Path, num_envs: int) -> dict[tuple[int, int], int]:
    """Batch slot of each ``(state_id, seed)`` episode in the run ``real``.

    A policy run makes one pass per seed in the order of its seeds, each in the
    order (trial, task) in batches of ``num_envs``, so a job's slot is its position
    in its pass modulo ``num_envs``. The position comes from ``real``'s recorded
    ``episodes_list``.
    """
    records = load_records(real)
    seeds = run_seeds(real)
    order = [(seeds.index(r["seed"]), r["trial_id"], r["task_id"]) for r in records]
    if order != sorted(order):
        raise ValueError(
            f"Expected the episodes of {real} in collect_rollouts.py's job order "
            f"(seed {seeds}, trial, task), found another order."
        )
    position, slots = defaultdict(int), {}
    for r in records:
        slots[(r["state_id"], r["seed"])] = position[r["seed"]] % num_envs
        position[r["seed"]] += 1
    return slots


def prefix_jobs(
    run: Path,
    real: Path,
    lengths: dict[str, int] | None,
    num_envs: int,
    max_episode_steps: int,
) -> list[dict]:
    """Each episode in ``run``, or each in ``lengths`` cut to its length, as a job.

    ``actions`` are the source episode's up to the anchor step, then the episode's
    own; ``slot`` is the source's batch slot in ``real`` and ``env_seed`` its seed.
    """
    slots = original_slots(real, num_envs)
    if lengths is None:
        names = sorted(path.stem for path in (run / "episodes").glob("*.npz"))
    else:
        names = sorted(lengths)
    jobs = []
    for name in names:
        with np.load(run / "episodes" / f"{name}.npz") as episode:
            needed = ("sample", "anchor_step", "source_seed")
            if any(k not in episode for k in needed):
                raise ValueError(
                    f"Expected {needed} in {name}.npz, as imagine_rollouts.py "
                    f"records them, found {sorted(k for k in needed if k in episode)}."
                )
            job = {
                k: int(episode[k]) for k in ("state_id", "task_id", "trial_id", *needed)
            }
            own = episode["actions"][: lengths[name] if lengths is not None else None]
        source = real_name(job["state_id"], job["source_seed"])
        with np.load(real / "episodes" / f"{source}.npz") as episode:
            prefix = episode["actions"][: job["anchor_step"]]
        if len(prefix) != job["anchor_step"]:
            raise ValueError(
                f"Expected {job['anchor_step']} actions in {source} for {name}, got "
                f"{len(prefix)}."
            )
        job["actions"] = np.concatenate([prefix, own]).astype(np.float32)
        if len(job["actions"]) > max_episode_steps:
            raise ValueError(
                f"Expected at most {max_episode_steps} steps for {name}, got "
                f"{len(job['actions'])}."
            )
        job["slot"] = slots[(job["state_id"], job["source_seed"])]
        job["env_seed"] = job["source_seed"]
        jobs.append(job)
    return jobs


@lru_cache(maxsize=32)
def source_frames(path: Path) -> np.ndarray:
    """All frames of a real episode; many replays share one."""
    with np.load(path) as episode:
        return episode["frames"]


def slot_batches(jobs: list[dict], num_envs: int) -> list[list]:
    """Batches of ``num_envs`` slots holding each job in its ``slot``; empty slots
    are None. A slot's jobs go longest first, so a batch's jobs have about the same
    length."""
    queues = defaultdict(list)
    order = sorted(
        jobs, key=lambda job: (-len(job["actions"]), job["state_id"], job["sample"])
    )
    for job in order:
        queues[job["slot"]].append(job)
    num_batches = max(map(len, queues.values()), default=0)
    return [
        [queues[s][b] if b < len(queues[s]) else None for s in range(num_envs)]
        for b in range(num_batches)
    ]


def build_env(args: argparse.Namespace, seed: int):
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    cfg = OmegaConf.load(ENV_CFG)
    cfg.ignore_terminations = args.ignore_terminations
    cfg.auto_reset = False
    cfg.is_eval = False
    cfg.use_fixed_reset_state_ids = False
    cfg.max_episode_steps = args.max_episode_steps
    cfg.max_steps_per_rollout_epoch = args.max_episode_steps
    cfg.seed = seed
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

    num_actions = OmegaConf.load(args.model_cfg).num_action_chunks
    if args.max_episode_steps % num_actions != 0:
        raise ValueError(
            f"Expected --max-episode-steps divisible by num_action_chunks="
            f"{num_actions}, got {args.max_episode_steps}."
        )
    num_chunks = args.max_episode_steps // num_actions

    replay = args.replay_actions is not None
    prefix = args.prefix_real is not None
    part, num_parts = (int(x) for x in args.part.split("/"))
    if prefix:
        real = Path(args.prefix_real)
        recorded_envs = recorded_num_envs(real)
        if args.num_envs is None:
            args.num_envs = recorded_envs
        elif args.num_envs > recorded_envs:
            raise ValueError(
                f"Expected --num-envs at most {recorded_envs} as in {real}, got "
                f"{args.num_envs}."
            )
        run = Path(args.replay_actions)
        lengths = kept_lengths(args.replay_kept, run) if args.replay_kept else None
        jobs = prefix_jobs(run, real, lengths, recorded_envs, args.max_episode_steps)
        if args.num_envs < recorded_envs:
            seeds = sorted({job["source_seed"] for job in jobs})
            if seeds != [0]:
                raise ValueError(
                    f"Expected sources of seed 0 only for --num-envs {args.num_envs} "
                    f"below {real}'s {recorded_envs}, found seeds {seeds}."
                )
            skipped = sum(job["slot"] >= args.num_envs for job in jobs)
            jobs = [job for job in jobs if job["slot"] < args.num_envs]
            logger.info(
                f"Skipping {skipped} episodes whose source slot is {args.num_envs} or "
                f"above"
            )
        seeds = sorted({job["env_seed"] for job in jobs})
    else:
        if args.num_envs is None:
            args.num_envs = 50
        seeds = args.seeds
    if not seeds:
        raise ValueError("Expected episodes to replay, found none.")

    env = build_env(args, seeds[0])
    bins = np.asarray(env.trial_id_bins)
    trials = parse_ids(args.trials) if args.trials else list(range(bins.max()))
    tasks = parse_ids(args.tasks) if args.tasks else list(range(len(bins)))
    starts = np.concatenate([[0], np.cumsum(bins)[:-1]])
    if not replay:
        jobs = policy_jobs(seeds, trials, tasks, bins, starts)
    else:
        if not prefix:
            jobs = replay_jobs(
                Path(args.replay_actions), args.max_episode_steps, seeds[0]
            )
        for job in jobs:
            task, trial = job["task_id"], job["trial_id"]
            if job["state_id"] != starts[task] + trial:
                raise ValueError(
                    f"Expected state_id {starts[task] + trial} for task {task} trial "
                    f"{trial} in --init-states-dir, got {job['state_id']}; is it the "
                    "run's split?"
                )

    # Batches of one env seed each, in the order of the seeds.
    if not prefix:
        jobs = jobs[part::num_parts]
    batches = []
    for seed in seeds:
        seed_jobs = [job for job in jobs if job["env_seed"] == seed]
        seed_batches = (
            slot_batches(seed_jobs, args.num_envs)
            if prefix
            else [
                seed_jobs[start : start + args.num_envs]
                for start in range(0, len(seed_jobs), args.num_envs)
            ]
        )
        batches += [(seed, batch) for batch in seed_batches]
    if prefix:
        batches = batches[part::num_parts]
    num_jobs = sum(job is not None for _, batch in batches for job in batch)
    logger.info(
        f"{num_jobs} episodes ({'replay of ' + args.replay_actions if replay else 'policy'}"
        f"{', after the source actions of ' + args.prefix_real if prefix else ''}, "
        f"seeds {seeds}, part {args.part}), {len(batches)} batches, "
        f"{args.num_envs} envs per batch"
    )

    records, current, policy = [], None, None
    for seed, batch in batches:
        if seed != current:
            # Each seed starts from a fresh env, torch seed and policy, so a pass does
            # not depend on the seeds before it.
            if current is not None:
                env.env.close()
                env = build_env(args, seed)
            torch.manual_seed(seed)
            if not replay:
                policy = load_policy(args.model_cfg, args.ckpt)
            current = seed
        first_job = next(job for job in batch if job is not None)
        # The env needs a full batch; empty and padding slots repeat a job and are
        # dropped.
        padded = [job or first_job for job in batch]
        padded += [first_job] * (args.num_envs - len(batch))
        env.is_start = False
        obs, _ = env.reset(
            reset_state_ids=np.array([job["state_id"] for job in padded])
        )
        batch_chunks = num_chunks
        if replay:
            longest = max(len(job["actions"]) for job in padded)
            batch_chunks = -(-longest // num_actions)
            stored = np.zeros((len(padded), batch_chunks * num_actions, 7), np.float32)
            for slot, job in enumerate(padded):
                stored[slot, : len(job["actions"])] = job["actions"]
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
        to_save = []
        for slot, job in enumerate(batch):
            if job is None:
                continue
            steps = len(job["actions"]) if replay else args.max_episode_steps
            hits = np.flatnonzero(success[slot, :steps])
            first = int(hits[0]) + 1 if len(hits) else -1
            key = episode_key(job)
            record = {
                "state_id": job["state_id"],
                "task_id": job["task_id"],
                "trial_id": job["trial_id"],
                key: job[key],
                "task": env.task_descriptions[slot],
                "success": bool(len(hits)),
                "first_success_step": first,
                "success_at_end": bool(steps and success[slot, steps - 1]),
            }
            if prefix:
                anchor = job["anchor_step"]
                source = real_name(job["state_id"], job["source_seed"])
                expected = source_frames(real / "episodes" / f"{source}.npz")
                expected = expected[: anchor + 1].astype(np.int16)
                replayed = frames[slot, : anchor + 1].astype(np.int16)
                record.update(
                    anchor_step=anchor,
                    source_seed=job["source_seed"],
                    slot=slot,
                    prefix_max_diff=int(np.abs(replayed - expected).max()),
                )
            arrays = {
                "frames": frames[slot, : steps + 1],
                "actions": actions[slot, :steps],
                "step_success": success[slot, :steps],
            }
            to_save.append((dict(record), arrays))
            records.append(record)
            task = job["task_id"]
            num_task_videos = sum(
                1 for r in records[:-1] if r["task_id"] == task and r.get("video")
            )
            if num_task_videos < args.videos_per_task:
                outcome = "success" if record["success"] else "fail"
                video = (
                    out / "videos" / f"task_{task}_{episode_name(record)}_{outcome}.mp4"
                )
                video.parent.mkdir(exist_ok=True)
                imageio.mimwrite(video, frames[slot, : steps + 1], fps=args.video_fps)
                record["video"] = str(video.relative_to(out))
        save_episodes(out, to_save)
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
        seeds=seeds,
        model_cfg=os.path.abspath(args.model_cfg),
        init_states_dir=args.init_states_dir,
        trials=trials,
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
