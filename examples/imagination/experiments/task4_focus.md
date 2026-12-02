# Task 4 focus (2026-11-28)

This run is the first of the focused-task setup: imagination only from failure-anchored states of task 4, sim labels, and a task-4-only fine-tune of ep1 @ 30k.
It ran as scripts that `run_focus.sh` now packages; its directory is `~/datastorage/runs/imagination/anchored_sft/task4/`, with the full report in `report.md`.

- **Imagination.** WM v1 (`RLinf-OpenSora-LIBERO-Spatial-ep1-ctx8`), the failure-only FIPER anchors of `real_train_ep1_seeds0-1-2-42`, on task 4's 15 anchored states.
  Samples 0–31 came from earlier anchored runs (`wm_imag_ep1_v1_anchors`, `wm_imag_ep1_v1_failanchors`), and this run added samples 32–95 (`wm_imag_ep1_v1_task4fail`, 960 episodes).
- **Data.** Of 1,426 failure-anchored task-4 episodes, 160 succeed in the LIBERO replay. Keeping at most 16 per state leaves 68 episodes (5,155 frames) from 6 of the 15 states; 9 states never succeed.

| State | 124 | 128 | 131 | 135 | 138 | 147 | other 9 |
|---|---|---|---|---|---|---|---|
| Sim successes | 1 | 86 | 10 | 15 | 10 | 38 | 0 |
| Kept | 1 | 16 | 10 | 15 | 10 | 16 | 0 |

- **Training.** 10k steps from ep1 @ 30k on the task-4 demo and the 68 imagined episodes at 50/50 (`data.task_ids=[4]`), SFT seed 1000.

| Test SR (3 test seeds, 150 episodes per task per model) | Base | Failure-anchored |
|---|---|---|
| **Task 4** | **40.0%** | **58.7%** |

- Base, test seed 0 / 1 / 42: 40.0 / 40.0 / 40.0
- Failure-anchored, test seed 0 / 1 / 42: 70.0 / 56.0 / 50.0
- Failure-anchored minus Base: +18.7 points [+8.7, +28.0]. The gain mixes the task-4 demo fine-tune with the imagined data.
- At step 240 Failure-anchored keeps fewer successes (44 / 42 / 36): it reaches the goal and then often undoes it. The imagined episodes are cut at the first sim success, so the policy never sees holding still after it.

As an additional result, test seed 0 on all 10 tasks shows what the task-4-only fine-tune costs the other tasks:

| Task | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | All 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 98 | 90 | 86 | 90 | 40 | 78 | 70 | 92 | 94 | 0 | 73.8 |
| Failure-anchored | 32 | 38 | 98 | 68 | 70 | 84 | 18 | 84 | 92 | 18 | 60.2 |

Over all 10 tasks Failure-anchored is −13.6 points [−18.6, −8.6] below Base, with the largest losses on tasks 0, 1, and 6.
