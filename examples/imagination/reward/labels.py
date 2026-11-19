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

"""Human success labels of imagined episodes.

- ``pool``: picks episodes, Robometer-vs-replay disagreements first (or ``--keys``),
  round-robin over tasks, and renders them; ``pool.json`` holds no verdicts, so
  labels stay blind.
- ``regions``: the goal region of each episode in image pixels: the 3 cm circle
  around the plate's start position within which LIBERO's ``check_ontop`` passes,
  at the height of the bowl resting on the plate.
- ``page``: the labeling page (a claude.ai artifact with the ``db`` capability) with
  the pool, the rings and the re-encoded videos.
- ``import``: the page's exported ``labels`` documents to the ``labels.jsonl`` that
  ``data.py`` reads.
"""

import argparse
import json
import os
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from examples.imagination.reward import logger
from examples.imagination.reward.data import read_jsonl

FPS = 20
TEMPLATE = Path(__file__).with_name("label_page.html")
PIXEL_CENTER = 0.5
ONTOP_RADIUS = 0.03
IMAGE_SIZE = 256
RING_POINTS = 48
CAMERA = "agentview"
SETTLE_STEPS = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    pool = commands.add_parser("pool", help="Pick and render episodes to label.")
    pool.add_argument(
        "--source",
        action="append",
        required=True,
        help="'tag=<imagined run>=<replay run>'; repeat for several runs.",
    )
    pool.add_argument("--num", type=int, default=200, help="Episodes per source.")
    pool.add_argument("--out", required=True)
    pool.add_argument("--seed", type=int, default=0)
    pool.add_argument(
        "--keys",
        default=None,
        help="A JSON list of '<tag>/<episode>' keys to pick instead of the "
        "disagreement-first order, e.g. a random evaluation sample.",
    )
    pool.add_argument("--workers", type=int, default=16)

    regions = commands.add_parser("regions", help="Success rings of episodes.")
    regions.add_argument(
        "--episodes",
        required=True,
        help="JSON list of {key, npz}: episodes whose init state to use.",
    )
    regions.add_argument("--init-states-dir", required=True)
    regions.add_argument(
        "--bowl-height",
        type=float,
        default=0.0038,
        help="Height of the bowl's origin above the plate's when it rests on the plate "
        "(measured by dropping the bowl on the plate in task 0 and task 9).",
    )
    regions.add_argument("--out", required=True)

    page = commands.add_parser("page", help="Build the labeling page.")
    page.add_argument("--pool-dir", required=True, help="A pool output directory.")
    page.add_argument("--regions", required=True, help="regions output for the pool.")
    page.add_argument("--out", required=True)
    page.add_argument("--crf", type=int, default=27)
    page.add_argument(
        "--title", default=None, help="Page name; default: the template's."
    )

    imports = commands.add_parser("import", help="Import the page's labels.")
    imports.add_argument("--docs", required=True)
    imports.add_argument("--pool", required=True, help="The pool's pool.json.")
    imports.add_argument("--out", required=True)
    return parser.parse_args()


def replay_success(replay_run: Path) -> dict[str, bool]:
    """Sim success of every replayed episode, by episode name."""
    out = {}
    for path in sorted((replay_run / "all" / "episodes").glob("*.npz")) or sorted(
        (replay_run / "episodes").glob("*.npz")
    ):
        with np.load(path) as episode:
            out[path.stem] = bool(episode["success"])
    if not out:
        raise FileNotFoundError(
            f"Expected replayed episodes in {replay_run}, found none."
        )
    return out


def round_robin(rows: list[dict], rng: random.Random) -> list[dict]:
    """Rows interleaved over tasks, each task's rows in a random order."""
    by_task: dict[int, list[dict]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)
    for group in by_task.values():
        rng.shuffle(group)
    ordered = []
    while any(by_task.values()):
        for task in sorted(by_task):
            if by_task[task]:
                ordered.append(by_task[task].pop())
    return ordered


def render(npz: str, video: str) -> None:
    import imageio

    with np.load(npz) as episode:
        frames = episode["frames"]
    imageio.mimwrite(
        video, frames, fps=FPS, codec="libx264", quality=9, pixelformat="yuv420p"
    )


def make_pool(args: argparse.Namespace) -> None:
    out = Path(args.out)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    pool_path = out / "pool.json"
    pool = json.loads(pool_path.read_text()) if pool_path.exists() else []
    known = {entry["key"] for entry in pool}
    wanted = set(json.loads(Path(args.keys).read_text())) if args.keys else None
    meta = []

    for spec in args.source:
        tag, imagined, replay = spec.split("=")
        imagined, replay = Path(imagined), Path(replay)
        judged = read_jsonl(imagined / "robometer_judge.jsonl")
        replayed = replay_success(replay)
        rows = []
        for row in judged:
            if row["episode"] not in replayed:
                raise KeyError(
                    f"Expected a replay of {row['episode']} in {replay}, found none."
                )
            rows.append(
                {
                    "key": f"{tag}/{row['episode']}",
                    "run": tag,
                    "episode": row["episode"],
                    "task_id": row["task_id"],
                    "task": row["task"],
                    "robometer_success": bool(row["success"]),
                    "robometer_success_step": row["success_step"],
                    "replay_success": replayed[row["episode"]],
                }
            )
        rows = [r for r in rows if r["key"] not in known]
        rng = random.Random(f"{args.seed}-{tag}")
        disagree = [r for r in rows if r["robometer_success"] != r["replay_success"]]
        agree = [r for r in rows if r["robometer_success"] == r["replay_success"]]
        if wanted is not None:
            picked = [r for r in rows if r["key"] in wanted]
        else:
            picked = (round_robin(disagree, rng) + round_robin(agree, rng))[: args.num]
        rng.shuffle(picked)
        logger.info(
            f"{tag}: {len(disagree)} disagreements, {len(agree)} agreements; picked "
            f"{sum(r['robometer_success'] != r['replay_success'] for r in picked)} "
            f"disagreements of {len(picked)}"
        )
        for row in picked:
            npz = imagined / "episodes" / f"{row['episode']}.npz"
            video = f"videos/{tag}__{row['episode']}.mp4"
            with np.load(npz) as episode:
                num_frames = len(episode["frames"])
            pool.append(
                {
                    "key": row["key"],
                    "run": tag,
                    "episode": row["episode"],
                    "npz": str(npz.resolve()),
                    "task_id": row["task_id"],
                    "task": row["task"],
                    "num_frames": num_frames,
                    "fps": FPS,
                    "video": video,
                }
            )
            meta.append(row)

    jobs = [
        (e["npz"], str(out / e["video"]))
        for e in pool
        if not (out / e["video"]).exists()
    ]
    if jobs:
        with ProcessPoolExecutor(args.workers) as executor:
            list(executor.map(render, *zip(*jobs)))
    logger.info(f"Rendered {len(jobs)} videos")
    pool_path.write_text(json.dumps(pool, indent=1))
    with open(out / "pool_meta.jsonl", "a") as f:
        for row in meta:
            f.write(json.dumps(row) + "\n")
    logger.info(f"Pool has {len(pool)} episodes: {pool_path}")


def make_env(task):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    return OffScreenRenderEnv(
        bddl_file_name=bddl, camera_heights=IMAGE_SIZE, camera_widths=IMAGE_SIZE
    )


def body_pos(env, name: str) -> np.ndarray:
    inner = env.env
    return np.array(inner.sim.data.body_xpos[inner.obj_body_id[name]])


def project(env, points: np.ndarray) -> np.ndarray:
    """World points ``[N, 3]`` to RLinf image pixels ``[N, 2]`` as (x right, y down)."""
    from robosuite.utils.camera_utils import get_camera_transform_matrix

    matrix = get_camera_transform_matrix(env.env.sim, CAMERA, IMAGE_SIZE, IMAGE_SIZE)
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    pixels = homogeneous @ matrix.T
    col = pixels[:, 0] / pixels[:, 2]
    row = pixels[:, 1] / pixels[:, 2]
    # The raw render is upside down and robosuite's rows index it upright, so RLinf's
    # 180-degree rotation of the render only mirrors these coordinates left-right.
    return np.stack([IMAGE_SIZE - 1 - col, row], axis=1)


def settle(env) -> None:
    """The zero-action steps (gripper open) RLinf's LIBERO env runs after a reset."""
    action = np.zeros(7)
    action[-1] = -1
    for _ in range(SETTLE_STEPS):
        env.step(action)


def make_regions(args: argparse.Namespace) -> None:
    import torch
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    episodes = json.loads(Path(args.episodes).read_text())
    by_task: dict[int, list[dict]] = {}
    for e in episodes:
        with np.load(e["npz"]) as episode:
            e["task_id"], e["trial_id"] = (
                int(episode["task_id"]),
                int(episode["trial_id"]),
            )
        by_task.setdefault(e["task_id"], []).append(e)

    angles = np.linspace(0, 2 * np.pi, RING_POINTS, endpoint=False)
    out = {}
    for task_id, group in sorted(by_task.items()):
        task = suite.get_task(task_id)
        states = torch.load(
            os.path.join(args.init_states_dir, task.init_states_file),
            weights_only=False,
        )
        env = make_env(task)
        env.reset()
        for e in group:
            env.set_init_state(states[e["trial_id"]])
            settle(env)
            plate = body_pos(env, "plate_1")
            ring = np.stack(
                [
                    plate[0] + ONTOP_RADIUS * np.cos(angles),
                    plate[1] + ONTOP_RADIUS * np.sin(angles),
                    np.full_like(angles, plate[2] + args.bowl_height),
                ],
                axis=1,
            )
            out[e["key"]] = {
                "ring": np.round(project(env, ring), 1).tolist(),
                "center": np.round(
                    project(env, ring.mean(0, keepdims=True))[0], 1
                ).tolist(),
                "plate_world": np.round(plate, 4).tolist(),
            }
        env.close()
        logger.info(f"task {task_id}: {len(group)} episodes")
    Path(args.out).write_text(json.dumps(out))
    logger.info(f"Wrote success regions of {len(out)} episodes to {args.out}")


def encode(ffmpeg: str, src: Path, dst: Path, crf: int) -> int:
    # A keyframe every 10 frames keeps frame-by-frame seeking quick in the browser.
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
         "-preset", "slow", "-crf", str(crf), "-g", "10", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", "-an", str(dst)],
        check=True,
    )  # fmt: skip
    return dst.stat().st_size


def make_page(args: argparse.Namespace) -> None:
    import imageio_ffmpeg

    pool_dir, out = Path(args.pool_dir), Path(args.out)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    pool = json.loads((pool_dir / "pool.json").read_text())
    regions = json.loads(Path(args.regions).read_text())
    missing = [e["key"] for e in pool if e["key"] not in regions]
    if missing:
        raise KeyError(
            f"Expected a success region for every pool key; missing {missing[:5]}."
        )

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with ThreadPoolExecutor(32) as executor:
        sizes = list(
            executor.map(
                lambda e: encode(
                    ffmpeg,
                    pool_dir / e["video"],
                    out / "videos" / Path(e["video"]).name,
                    args.crf,
                ),
                pool,
            )
        )
    page_pool = [
        {
            "key": e["key"],
            "task_id": e["task_id"],
            "task": e["task"],
            "num_frames": e["num_frames"],
            "fps": e["fps"],
            "video": f"videos/{Path(e['video']).name}",
            "ring": [
                [round(x + PIXEL_CENTER, 1), round(y + PIXEL_CENTER, 1)]
                for x, y in regions[e["key"]]["ring"]
            ],
        }
        for e in pool
    ]
    template = TEMPLATE.read_text()
    if template.count("__POOL__") != 1:
        raise ValueError(f"Expected one __POOL__ placeholder in {TEMPLATE}.")
    pool_json = json.dumps(page_pool, separators=(",", ":"))
    page = template.replace("__POOL__", pool_json)
    if args.title:
        page = page.replace(
            "<title>LIBERO Imagination Labels</title>",
            f"<title>{args.title}</title>",
            1,
        ).replace("<h1>LIBERO imagination labels</h1>", f"<h1>{args.title}</h1>", 1)
    (out / "labels.html").write_text(page)
    logger.info(
        f"Wrote {out / 'labels.html'} and {len(sizes)} videos "
        f"({sum(sizes) / 1e6:.1f} MB) to {out / 'videos'}"
    )


def import_labels(args: argparse.Namespace) -> None:
    pool = {e["key"]: e for e in json.loads(Path(args.pool).read_text())}
    rows = []
    for path in sorted(Path(args.docs).glob("*.json")):
        doc = json.loads(path.read_text())
        doc = doc.get("data", doc)
        key, label, step = doc.get("key"), doc.get("label"), doc.get("success_step")
        if key not in pool:
            raise KeyError(f"Expected a pool key in {path}, got {key!r}.")
        if label not in ("success", "failure", "unclear"):
            raise ValueError(
                f"Expected a success/failure/unclear label in {path}, got {label!r}."
            )
        if label == "success" and not (
            isinstance(step, int) and 1 <= step < pool[key]["num_frames"]
        ):
            raise ValueError(f"Expected a success frame in {path}, got {step!r}.")
        rows.append(
            {
                "key": key,
                "label": label,
                "success_step": step if label == "success" else None,
                "time": doc.get("time"),
            }
        )
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    counts = {
        k: sum(r["label"] == k for r in rows) for k in ("success", "failure", "unclear")
    }
    logger.info(f"Wrote {len(rows)} labels to {args.out}: {counts}")


def main() -> None:
    args = parse_args()
    {
        "pool": make_pool,
        "regions": make_regions,
        "page": make_page,
        "import": import_labels,
    }[args.command](args)


if __name__ == "__main__":
    main()
