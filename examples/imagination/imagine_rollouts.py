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

"""Roll out episodes in the OpenSora world model from frames of real LIBERO rollouts.

``--real`` is a finished ``collect_rollouts.py`` run. Without ``--anchors`` every
episode starts from its real episode's reset frame; with an ``anchor/select.py`` output
it starts from that file's start points, mid-way at an alarmed real episode's anchor,
and a state without one is abandoned: it gets no imagined episodes. An episode runs in
whole chunks to ``--max-episode-steps`` of the real episode, or for at most
``--max-chunks`` chunks. Its start frame is the world model's initial frame, written to
``<out>/init_frames/`` in its trajectory format after the real frames before it: those
fill the world model's condition window and the policy's frame history as they were when
the real episode reached that step. A start fewer frames after the reset than a window
holds repeats the reset frame for the missing ones. The window holds
``--condition-frames`` frames, the env config's 4 by default; a WM trained with another
context needs its own.

``--mode policy`` runs the policy closed loop in the world model, ``--samples`` times
per state, from the state's episode of the real run's first seed. With ``--anchors``
each state instead has a list of start points, each a real episode's seed and its own
anchor step, and sample ``k`` starts from point ``k`` modulo their number. Samples are
numbered from ``--first-sample``, so a later run can add samples to a state. Each sample
is written to ``<out>/episodes/state_<id>_sample_<k>.npz``. ``--mode replay`` feeds
each real episode's actions to the world model open loop, starting from that
episode's own frame; it measures the dynamics without the policy reacting to
generated frames. Without ``--anchors`` it replays every real episode from the reset
frame; with them it replays each anchored episode from its own anchor. A replay keeps
its real episode's name, ``state_<id>_seed_<s>.npz``.

Each episode holds the generated frames (the initial frame plus one per step), the
actions, the world model's reward-model success probability (``rm_reward``) and call
(``step_success``: ``rm_reward >= --success-threshold``), ``anchor_step``,
``source_seed`` (the seed of the real episode it starts from), ``source_success``
(whether that real episode succeeded), and the LIBERO task, trial and init-state ids.
``summary.json`` holds the success rates. Run it in the OpenSora environment.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from common import (
    imagined_name,
    load_policy,
    load_records,
    parse_ids,
    real_name,
    run_seeds,
    save_episode,
    write_summary,
)
from omegaconf import OmegaConf

from rlinf.utils.logging import get_logger

logger = get_logger()

REPO_PATH = Path(__file__).resolve().parents[2]
ENV_CFG = REPO_PATH / "examples/embodiment/config/env/opensora_libero_spatial.yaml"
DEFAULT_MODEL_CFG = REPO_PATH / "examples/embodiment/config/model/multitask_dit.yaml"
CHUNK = 8
RECORD_KEYS = (
    "state_id",
    "task_id",
    "trial_id",
    "task",
    "anchor_step",
    "source_seed",
    "success",
    "first_success_step",
    "success_at_end",
    "max_rm_reward",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", required=True, help="collect_rollouts.py output.")
    parser.add_argument("--wm-ckpt", required=True, help="OpenSora world-model dir.")
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--mode", choices=["policy", "replay"], default="policy")
    parser.add_argument("--ckpt", help="Policy full_weights.pt (policy mode).")
    parser.add_argument("--model-cfg", default=str(DEFAULT_MODEL_CFG))
    parser.add_argument(
        "--trials",
        default=None,
        help="Trial ids per task, as 'a-b' (inclusive) or a comma list; "
        "default: every trial in --real.",
    )
    parser.add_argument(
        "--tasks",
        default=None,
        help="Task ids, as 'a-b' (inclusive) or a comma list; default: every task.",
    )
    parser.add_argument(
        "--states",
        default=None,
        help="Init-state ids, as 'a-b' (inclusive) or a comma list; default: every "
        "state the trial and task filters keep.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1,
        help="Imagined rollouts per state in policy mode; unused in replay mode.",
    )
    parser.add_argument(
        "--first-sample",
        type=int,
        default=0,
        help="Index of the first sample per state in policy mode; give a run that adds "
        "samples to an earlier one the next free index and another --seed.",
    )
    parser.add_argument(
        "--anchors",
        default=None,
        help="anchor/select.py output: per-state start points (policy mode) or the "
        "anchored episodes' anchors (replay mode); default: every episode starts from "
        "its reset frame.",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help=f"Most {CHUNK}-step chunks imagined per episode; default: up to "
        "--max-episode-steps.",
    )
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--max-episode-steps", type=int, default=240)
    parser.add_argument("--success-threshold", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--condition-frames",
        type=int,
        default=None,
        help="World-model context frames (condition_frame_length); default: the env "
        "config's (4, as the stock WM was trained). A WM fine-tuned with an 8-frame "
        "context needs 8. Also sets the model's pad_action_num, one per context frame.",
    )
    parser.add_argument(
        "--no-fused-kernels",
        action="store_true",
        help="Run the world model with PyTorch attention and LayerNorm instead of "
        "flash-attn and apex, for GPUs their wheels have no kernels for (sm_120).",
    )
    return parser.parse_args()


def load_anchors(path: str, states: list[int]) -> dict[int, list[tuple[int, int]]]:
    """The ``(real seed, anchor step)`` start points of each of ``states`` that has
    any in ``path``; ``anchor/select.py`` abandons the others."""
    sources = json.loads(Path(path).read_text())["sources"]
    return {
        s: [(e["seed"], e["anchor_step"]) for e in sources[str(s)]]
        for s in states
        if str(s) in sources
    }


def load_episode_anchors(path: str, states: set[int]) -> dict[tuple[int, int], int]:
    """Each anchored episode of ``states`` in ``path``, as
    ``(state_id, seed)``, and its anchor step."""
    rows = json.loads(Path(path).read_text())["episodes"]
    return {
        (r["state_id"], r["seed"]): r["anchor_step"]
        for r in rows
        if r["anchor_step"] is not None and r["state_id"] in states
    }


def write_init_frames(
    real: Path, anchors: dict[tuple[int, int], int], out: Path, num_frames: int
) -> dict[tuple[int, int], int]:
    """Write one trajectory per ``(state_id, seed)`` source episode: its last
    ``num_frames`` frames up to and including the one at its anchor step.

    Returns each source's index in the world model's dataset, which lists the
    trajectory files in sorted order.
    """
    init_dir = out / "init_frames"
    init_dir.mkdir(parents=True, exist_ok=True)
    for stale in init_dir.glob("*.npy"):
        stale.unlink()
    for (state_id, seed), anchor in anchors.items():
        name = real_name(state_id, seed)
        with np.load(real / "episodes" / f"{name}.npz") as episode:
            task = str(episode["task"])
            trajectory = [
                {
                    "image": image,
                    "reward": 0.0,
                    "instruction": task,
                    "delta_action": np.zeros(7, dtype=np.float64),
                }
                for image in episode["frames"][
                    max(anchor - num_frames + 1, 0) : anchor + 1
                ]
            ]
        np.save(
            init_dir / f"{name}.npy",
            np.array(trajectory, dtype=object),
            allow_pickle=True,
        )
    names = sorted(str(p) for p in init_dir.glob("*.npy"))
    return {
        src: names.index(str(init_dir / f"{real_name(*src)}.npy")) for src in anchors
    }


def past_frames(
    real: Path, sources: list[tuple[tuple[int, int], int]], num_past: int
) -> torch.Tensor:
    """``[B, num_past, H, W, 3]`` frames the policy saw before each source episode's
    anchor, oldest first, one chunk apart; before the reset frame it saw the reset
    frame."""
    rows = []
    for (state_id, seed), anchor in sources:
        steps = [max(anchor - CHUNK * k, 0) for k in range(num_past, 0, -1)]
        with np.load(real / "episodes" / f"{real_name(state_id, seed)}.npz") as ep:
            rows.append(ep["frames"][steps])
    return torch.from_numpy(np.stack(rows))


def env_config(args: argparse.Namespace, init_dir: Path, num_steps: int):
    cfg = OmegaConf.load(ENV_CFG)
    cfg.opensora_wm_hf_ckpt_path = str(Path(args.wm_ckpt).resolve())
    cfg.initial_image_path = str(init_dir)
    cfg.ignore_terminations = True
    cfg.auto_reset = False
    cfg.use_fixed_reset_state_ids = False
    cfg.use_rel_reward = False
    cfg.max_episode_steps = num_steps
    cfg.max_steps_per_rollout_epoch = num_steps
    cfg.success_reward_threshold = args.success_threshold
    cfg.seed = args.seed
    cfg.video_cfg.save_video = False
    cfg.condition_on_init_history = True
    if args.condition_frames is not None:
        cfg.world_model_cfg.condition_frame_length = args.condition_frames
        # The model gives each context frame the none-action embedding.
        cfg.world_model_cfg.model.pad_action_num = args.condition_frames
    if args.no_fused_kernels:
        cfg.world_model_cfg.model.enable_flash_attn = False
        cfg.world_model_cfg.model.enable_layernorm_kernel = False
    return cfg


def to_uint8(frames: torch.Tensor) -> np.ndarray:
    """``[B, 3, T, H, W]`` in ``[-1, 1]`` to ``[B, T, H, W, 3]`` uint8, as the env does."""
    frames = ((frames.float() + 1.0) / 2.0 * 255.0).clamp(0, 255).to(torch.uint8)
    return frames.permute(0, 2, 3, 4, 1).cpu().numpy()


def main() -> None:
    args = parse_args()
    if args.mode == "policy" and args.ckpt is None:
        raise ValueError("Expected --ckpt in policy mode, got none.")
    if args.max_episode_steps % CHUNK != 0:
        raise ValueError(
            f"Expected --max-episode-steps divisible by the world-model chunk {CHUNK}, "
            f"got {args.max_episode_steps}."
        )
    real, out = Path(args.real), Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.max_chunks is not None and args.max_chunks < 1:
        raise ValueError(f"Expected --max-chunks >= 1, got {args.max_chunks}.")
    trials = parse_ids(args.trials) if args.trials else None
    tasks = parse_ids(args.tasks) if args.tasks else None
    state_ids = parse_ids(args.states) if args.states else None
    records = [
        r
        for r in load_records(real)
        if (trials is None or r["trial_id"] in trials)
        and (tasks is None or r["task_id"] in tasks)
        and (state_ids is None or r["state_id"] in state_ids)
    ]
    meta = {r["state_id"]: (r["task_id"], r["trial_id"], r["task"]) for r in records}
    real_success = {(r["state_id"], r["seed"]): r["success"] for r in records}

    def horizon(anchor: int) -> int:
        """Steps imagined from a start at real step ``anchor``: whole chunks."""
        chunks = (args.max_episode_steps - anchor) // CHUNK
        if args.max_chunks is not None:
            chunks = min(chunks, args.max_chunks)
        return chunks * CHUNK

    states = sorted(meta)
    # A job is (state_id, sample) in policy mode and the replayed real episode's
    # (state_id, seed) in replay mode. Its start is a real episode's (seed, anchor
    # step): with --anchors the state's start points in turn, or in replay mode each
    # failed episode at its anchor; else the reset frame of the first seed's episode
    # (policy) or of the replayed episode itself.
    key = "sample" if args.mode == "policy" else "seed"
    name_of = imagined_name if args.mode == "policy" else real_name
    if args.mode == "policy":
        samples = range(args.first_sample, args.first_sample + args.samples)
        jobs = [(s, k) for k in samples for s in states]
        if args.anchors:
            points = load_anchors(args.anchors, states)
            logger.info(
                f"{len(points)} of {len(states)} states have anchors; the "
                f"other {len(states) - len(points)} are abandoned"
            )
            jobs = [(s, k) for s, k in jobs if s in points]
            start = {(s, k): points[s][k % len(points[s])] for s, k in jobs}
        else:
            first_seed = run_seeds(real)[0]
            start = dict.fromkeys(jobs, (first_seed, 0))
    elif args.anchors:
        anchored = load_episode_anchors(args.anchors, set(states))
        jobs = sorted(anchored)
        start = {job: (job[1], anchored[job]) for job in jobs}
    else:
        jobs = sorted((r["state_id"], r["seed"]) for r in records)
        start = {job: (job[1], 0) for job in jobs}
    if not jobs:
        logger.info(
            f"No state here has an anchor in {args.anchors}; nothing to imagine"
        )
        return
    for job, (_, anchor) in start.items():
        if not 0 <= anchor <= args.max_episode_steps - CHUNK:
            raise ValueError(
                f"Expected anchor steps in [0, {args.max_episode_steps - CHUNK}], so "
                f"that a {CHUNK}-step chunk fits, got {anchor} for {name_of(*job)}."
            )
    anchors = {(s, seed): a for (s, _), (seed, a) in start.items()}
    cfg = env_config(args, out / "init_frames", args.max_episode_steps)
    dataset_index = write_init_frames(
        real, anchors, out, cfg.world_model_cfg.condition_frame_length
    )
    num_episodes = len(jobs)
    steps = sorted({a for _, a in start.values()})
    logger.info(
        f"{args.mode}: {num_episodes} episodes from {len({s for s, _ in jobs})} states "
        f"from {len(anchors)} real episodes at steps "
        f"{steps[0]}-{steps[-1]}, {args.num_envs} envs per batch"
    )
    # Episodes a previous run of the same command saved are kept, not run again.
    results = []
    for job in jobs:
        path = out / "episodes" / f"{name_of(*job)}.npz"
        if path.exists():
            with np.load(path) as episode:
                record = {k: episode[k].item() for k in (*RECORD_KEYS, key)}
            # Read from the real run, so episodes saved without it get it too.
            record["source_success"] = real_success[
                (record["state_id"], record["source_seed"])
            ]
            found = (record["source_seed"], record["anchor_step"])
            if found != start[job]:
                raise ValueError(
                    f"Expected saved {path.name} to start from (seed, step) "
                    f"{start[job]}, found {found}; use a new --out."
                )
            results.append(record)
    if results:
        done = {(r["state_id"], r[key]) for r in results}
        jobs = [job for job in jobs if job not in done]
        logger.info(f"Kept {len(results)} saved episodes, {len(jobs)} to run")
    # Sorted by anchor step, a batch's episodes have about the same length.
    jobs.sort(key=lambda job: start[job][1])

    from rlinf.envs.sim.world_model import WorldModelEnv

    env = WorldModelEnv(
        cfg, num_envs=args.num_envs, seed_offset=0, total_num_processes=1
    )
    if env.chunk != CHUNK:
        raise ValueError(f"Expected a world-model chunk of {CHUNK}, got {env.chunk}.")
    policy = (
        load_policy(args.model_cfg, args.ckpt, args.max_episode_steps // CHUNK)
        if args.mode == "policy"
        else None
    )

    for batch_start in range(0, len(jobs), args.num_envs):
        batch = jobs[batch_start : batch_start + args.num_envs]
        # The env needs a full batch; padding slots repeat the first job and are dropped.
        padded = batch + [batch[0]] * (args.num_envs - len(batch))
        # Each episode ends at the real episode's last step or its chunk limit; the
        # batch runs until its earliest-anchored episode does.
        num_chunks = horizon(start[batch[0]][1]) // CHUNK
        if policy is None:
            # A later-anchored episode runs out of real actions before the batch
            # ends; zeros fill the rest, and those steps are cut when it is saved.
            real_actions = None
            for slot, job in enumerate(padded):
                seed, anchor = start[job]
                name = real_name(job[0], seed)
                with np.load(real / "episodes" / f"{name}.npz") as ep:
                    taken = ep["actions"][anchor : anchor + num_chunks * CHUNK]
                if real_actions is None:
                    real_actions = np.zeros(
                        (len(padded), num_chunks * CHUNK, taken.shape[1]), np.float32
                    )
                real_actions[slot, : len(taken)] = taken
        obs, _ = env.reset(
            episode_indices=np.array(
                [dataset_index[(job[0], start[job][0])] for job in padded]
            )
        )
        if policy is not None:
            sources = [((job[0], start[job][0]), start[job][1]) for job in padded]
            num_past = policy.cfg.n_obs_steps - 1
            policy.reset(past_frames(real, sources, num_past) if num_past else None)

        frames = [obs["main_images"].cpu().numpy()[:, None]]
        actions, rm_reward = [], []
        for c in range(num_chunks):
            if policy is not None:
                chunk_actions, _ = policy.predict_action_batch(obs)
                chunk_actions = chunk_actions.numpy()
            else:
                chunk_actions = real_actions[:, c * CHUNK : (c + 1) * CHUNK]
            obs_list, chunk_rewards, _, _, _ = env.chunk_step(chunk_actions)
            obs = obs_list[0]
            frames.append(to_uint8(env.current_obs[:, :, 0, -CHUNK:]))
            actions.append(chunk_actions)
            rm_reward.append(chunk_rewards.float().cpu().numpy())

        frames = np.concatenate(frames, axis=1)  # [B, T + 1, H, W, 3]
        actions = np.concatenate(actions, axis=1)  # [B, T, 7]
        rm_reward = np.concatenate(rm_reward, axis=1)  # [B, T]
        for slot, (state_id, index) in enumerate(batch):
            task_id, trial_id, task = meta[state_id]
            source_seed, anchor = start[(state_id, index)]
            length = horizon(anchor)
            step_success = rm_reward[slot, :length] >= args.success_threshold
            hits = np.flatnonzero(step_success)
            record = {
                "state_id": state_id,
                "task_id": task_id,
                "trial_id": trial_id,
                key: index,
                "task": task,
                "anchor_step": anchor,
                "source_seed": source_seed,
                "source_success": real_success[(state_id, source_seed)],
                "success": bool(len(hits)),
                "first_success_step": int(hits[0]) + 1 if len(hits) else -1,
                "success_at_end": bool(step_success[-1]),
                "max_rm_reward": float(rm_reward[slot, :length].max()),
            }
            save_episode(
                out,
                record,
                frames=frames[slot, : length + 1],
                actions=actions[slot, :length],
                rm_reward=rm_reward[slot, :length],
                step_success=step_success,
            )
            results.append(record)
        rate = np.mean([r["success"] for r in results])
        logger.info(
            f"{len(results)}/{num_episodes} episodes, imagined success so far {rate:.3f}"
        )

    summary = write_summary(
        out,
        results,
        mode=args.mode,
        real=os.path.abspath(args.real),
        wm_ckpt=os.path.abspath(args.wm_ckpt),
        ckpt=os.path.abspath(args.ckpt) if args.ckpt else None,
        model_cfg=os.path.abspath(args.model_cfg),
        samples=args.samples if args.mode == "policy" else None,
        first_sample=args.first_sample if args.mode == "policy" else None,
        anchors=os.path.abspath(args.anchors) if args.anchors else None,
        max_chunks=args.max_chunks,
        success_threshold=args.success_threshold,
        condition_frames=cfg.world_model_cfg.condition_frame_length,
    )
    logger.info(
        f"Imagined success rate {summary['success_rate']:.3f} over {len(results)} "
        f"episodes (at their last step: {summary['success_at_end_rate']:.3f})"
    )


if __name__ == "__main__":
    main()
