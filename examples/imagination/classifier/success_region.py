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

"""Where LIBERO-Spatial's goal check passes, in image coordinates of the main camera.

The goal ``(On akita_black_bowl_1 plate_1)`` holds when the bowl touches the plate,
is not below it, and the bowl's body origin is within ``ONTOP_RADIUS`` (3 cm, in
the table plane) of the plate's (``check_ontop`` in LIBERO's object states). For
each episode this script resets LIBERO to the episode's init state, projects that
circle around the plate's start position onto the 256 x 256 agentview image, and
rotates it 180 degrees as RLinf rotates the frames. The circle is drawn at the
height of the bowl's body origin when it rests on the plate.

Writes ``{key: {"ring": [[x, y], ...], "center": [x, y]}}`` (pixel x right, y down).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from rlinf.utils.logging import get_logger

logger = get_logger()

ONTOP_RADIUS = 0.03
IMAGE_SIZE = 256
RING_POINTS = 48
CAMERA = "agentview"
SETTLE_STEPS = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episodes",
        required=True,
        help="JSON list of {key, npz}: episodes whose init state to use.",
    )
    parser.add_argument("--init-states-dir", required=True)
    parser.add_argument(
        "--bowl-height",
        type=float,
        default=0.0038,
        help="Height of the bowl's origin above the plate's when it rests on the plate "
        "(measured by dropping the bowl on the plate in task 0 and task 9).",
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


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


def main() -> None:
    args = parse_args()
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
            height = args.bowl_height
            ring = np.stack(
                [
                    plate[0] + ONTOP_RADIUS * np.cos(angles),
                    plate[1] + ONTOP_RADIUS * np.sin(angles),
                    np.full_like(angles, plate[2] + height),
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


if __name__ == "__main__":
    main()
