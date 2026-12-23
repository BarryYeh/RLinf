# Imagination SFT on LIBERO-Spatial

This folder holds the loop that improves a Multitask DiT policy with rollouts imagined by the OpenSora world model (WM).
Each iteration collects real rollouts, imagines more from the same initial states, keeps the imagined rollouts that succeed, and fine-tunes the policy on them.
The default setup focuses on one low-success task, LIBERO-Spatial task 4: it imagines only from failure-anchored states of that task, labels the imagined rollouts by replaying them in the simulator, and fine-tunes and evaluates on that task alone (see [Protocol](#protocol)).[^multitask]

- [Overview](#overview): the loop and the data splits
- [Components](#components): models, configs, and scripts
- [Running an experiment](#running-an-experiment): initial states and the protocol
- [Method](#method): failure anchors and how WM and reward errors are measured
- [Rules](#rules): fixed design decisions, code constraints, and the reporting format
- [Data and results](#data-and-results): saved datasets and experiment records

## Overview

### The loop

```mermaid
flowchart LR
  R[1. Real rollouts] --> W[2. WM fine-tuning]
  W --> I[3. Imagination]
  I --> F[4. Score and filter]
  F --> S[5. Policy SFT]
  S -->|next iteration| R
  R -.-> M[Monitor on validation]
  S -.-> E[Report on test]
```

| Step | Does | Files |
|---|---|---|
| 1. Real rollouts | Run the current policy in LIBERO on imagination states, one rollout per state for each real seed. Keep successes and failures; save init id, actions, frames, and sim success. Feeds WM fine-tuning and reward calibration. | `collect_rollouts.py` |
| 2. WM fine-tuning | Fine-tune OpenSora on step-1 rollouts so it matches LIBERO and the current policy (as in WMPO). Measure dynamics error with open-loop replay each iteration. | [RLinf/opensora](https://github.com/RLinf/opensora); monitor: `imagine_rollouts.py --mode replay`, `wm_fidelity.py` |
| 3. Imagination | From each imagination state's real reset frame, roll the policy N times in the WM (closed loop). Limit the horizon to where the WM stays reliable. | `imagine_rollouts.py` |
| 4. Score and filter | Success calls of the DINO head (Robometer with `JUDGE_HEAD=`): 3 scores in a row with prob > 0.5; then within-group top-k. Empty groups contribute nothing. | `reward/judge.py`, `export_imagined.py` |
| 5. Policy SFT | Filtered BC / reward-weighted SFT on kept rollouts, mixed with demos. Repeat from step 1 with the new policy. | `rlinf/workers/sft/fsdp_vla_sft_worker.py`, `examples/sft/config/libero_spatial_sft_multitask_dit.yaml` |
| Monitor / report | Open-loop disagreement on validation; SR on the focused task's 50 test states. | `wm_fidelity.py`, `evaluations/run_eval.sh`, `report.py`; full pass: `run_focus.sh` |

In the default setup, step 4 labels each imagined rollout by replaying it in LIBERO (`reward/replay_labels.py`) instead of with a judge, and step 5 trains on the focused task only.

### Data splits

Three disjoint init-state sets per task, written by `sample_init_states.py` (see [Initial states](#initial-states)). Demos are separate LeRobot data mixed into policy SFT.

| Split | Role | States / task | Total | Source | Used for | Never used for |
|---|---|---|---|---|---|---|
| Imagination | Train | 30 | 300 | New samples, `pool[10:40]` | Real rollouts, WM fine-tuning, closed-loop imagination, curated SFT data | Reported test SR |
| Validation | Eval / monitor | 10 | 100 | New samples, `pool[0:10]` | Judge calibration, open-loop WM fidelity, checkpoint or threshold choices | Imagination, reported test SR |
| Test | Test | 50 | 500 | LIBERO benchmark | Reported SR on the focused task (test seeds 0, 1, 42 → 150 episodes per model) | Real rollouts, imagination, any tuning |

## Components

### Models and configs

| Part | Code | Config |
|---|---|---|
| Policy: Multitask DiT (LeRobot `MultiTaskDiTPolicy`: CLIP frames + frozen CLIP instruction, DDPM; main camera, 2-frame history, 8-action chunks, no proprio state) | `rlinf/models/embodiment/multitask_dit/` | `examples/embodiment/config/model/multitask_dit.yaml` |
| Policy SFT (`data.episodes_per_task` subsamples demos; `data.task_ids` keeps some tasks, after subsampling; `data.advantage_tag` samples labeled chunks) | `rlinf/workers/sft/fsdp_vla_sft_worker.py` | `examples/sft/config/libero_spatial_sft_multitask_dit.yaml` |
| Policy eval in LIBERO | `evaluations/run_eval.sh`, `collect_rollouts.py --model-cfg` | `evaluations/libero/libero_spatial_multitask_dit_eval.yaml` |
| World model: action-conditioned OpenSora, 8 frames per 8-action chunk | `rlinf/envs/sim/world_model/` | `examples/embodiment/config/env/opensora_libero_spatial.yaml` |
| WM environment | `requirements/install_opensora_conda.sh` | — |

WM fine-tuning runs in the external [RLinf/opensora](https://github.com/RLinf/opensora) repository, not in RLinf.

### Scripts

| Script | Does | Environment |
|---|---|---|
| `run_focus.sh` | Runs the default focused-task setup end to end (see [Protocol](#protocol)) | — |
| `focus_select.py` | The focused task's training pool: sim-labeled failure-anchored successes, at most `--cap` per state | `.venv` |
| `run_protocol.sh` | Runs the multi-task protocol (see [Multi-task protocol](#multi-task-protocol))[^multitask] | — |
| `protocol_lib.sh` | Settings, resumable stages, and the SFT command shared by the two scripts above | — |
| `sample_init_states.py` | Samples and splits new initial states (see [Initial states](#initial-states)) | `.venv` |
| `collect_rollouts.py` | Rolls a policy out in LIBERO and saves every episode; `--replay-actions` replays stored actions instead, after the real source's actions up to the anchor with `--prefix-real` | `.venv` |
| `anchor/fit.py` | Fits the FIPER failure detector on a calibration run (see [Failure anchors](#failure-anchors)) | `.venv` |
| `anchor/select.py` | Applies the detector to a run: imagination start points shortly before real failures | `.venv` |
| `anchor/score.py`, `anchor/fiper.py` | The failure scores `anchor/fit.py --method` chooses from, and FIPER's thresholds and metrics | — |
| `anchor/compare_anchors.py` | Compares the anchors of several `anchor/select.py` outputs (separation AUROC, alarms per task); `--report` writes the rate tables | `.venv` |
| `imagine_rollouts.py` | Rolls a policy out in the WM (closed loop), or replays real actions in it (open loop) | OpenSora venv |
| `reward/judge.py` | Labels real or imagined episodes as successes with Robometer (`--model robometer`), the DINO head (`--model dino`), or the world model's ResNet reward model (`--model resnet`) | Robometer venv, `.venv`, OpenSora venv |
| `reward/train.py` | Trains a reward model; `--model dino` caches DINOv3 and CLIP features, then trains the head | `.venv` |
| `reward/eval.py` | Scores a reward model's TPR and TNR on the evaluation sets | Robometer venv, `.venv`, OpenSora venv |
| `reward/labels.py` | Human success labels of imagined episodes: pool, success rings, labeling page, import | `.venv` |
| `reward/model.py`, `reward/robometer.py`, `reward/dino.py`, `reward/resnet.py` | The reward model interface and the three models, picked by `--model` through the registry in `reward/__init__.py` | — |
| `reward/data.py` | The episode table of the trained models: splits by init state and window labels | — |
| `export_imagined.py` | Writes judged successes (or every rollout, `--all`) as a LeRobot dataset | `.venv` |
| `replay_kept.py` | Sim success and failure per task of the kept episodes' LIBERO replay (`collect_rollouts.py --prefix-real --replay-kept`) | `.venv` |
| `wm_fidelity.py` | Compares WM rollouts with real ones: closed-loop SR correlation, open-loop disagreement | `.venv` |
| `report.py` | Builds the results table and bootstrap intervals from evaluations; `--tasks` keeps some tasks | `.venv` |
| `common.py` | Rollout file helpers shared by the scripts above | — |

## Running an experiment

### Initial states

`sample_init_states.py` draws a frozen pool of 100 new states per task from each task's BDDL placement sampler, with robosuite's default 0.02 rad Gaussian noise on the robot's start pose as in the benchmark states (LIBERO's env wrapper turns it off by default), and keeps a state only if it looks like a benchmark state after the env's 15-step wait: the goal is not already met, no object drifts horizontally farther than it does in any benchmark state (at least 1 mm), and its object layout is no closer to a test state than the two closest test states are to each other (layouts compared by the largest per-object horizontal gap).
Fixtures (the cabinet and the stove) are not in a saved state: every `reset` re-places them in the model by up to a few cm, for test and new states alike, so images of the same state differ and no check compares images.
Validation is `pool[0:10]` and imagination `pool[10:40]`; the other 60 per task are reserve, so either split can grow without changing its existing states.

```bash
python examples/imagination/sample_init_states.py --out ~/datastorage/datasets/libero_spatial_states \
  --pool 100 --validation 10 --imagination 30 --seed 0
python examples/imagination/collect_rollouts.py ... \
  --init-states-dir ~/datastorage/datasets/libero_spatial_states/imagination   # omit for test states
```

Each split directory holds LIBERO-format init-state files, loaded through the env key `init_states_dir`; `split.json` records the settings and per-task filter statistics.
State ids are `task * states_per_task + trial` within one split, so keep each split's runs in their own directories.
The stock WM's bundled init frames are not keyed to these states; `imagine_rollouts.py` takes its initial frames from a `collect_rollouts.py` run on the same split.

### Protocol

`run_focus.sh` runs the default setup end to end: one task (`TASK`, default 4), failure anchors only, sim labels, and a task-only fine-tune.
It starts from the base policy (ep1 @ 30k) and the 8-frame WM fine-tuned on ep1 rollouts (`RLinf-OpenSora-LIBERO-Spatial-ep1-ctx8`), and compares two arms on the task's test states: **Base** and **Failure-anchored**.
Like `run_protocol.sh`, it records its settings in `protocol.json`, refuses changed settings, and skips finished stages.

```bash
bash examples/imagination/run_focus.sh ~/datastorage/runs/imagination/focus_task4
TASK=4 BASE_EVAL=<finished base eval> bash examples/imagination/run_focus.sh <run_dir>
```

```mermaid
flowchart TD
  AN[("failure-only anchors<br/>FIPER, on the real ep1 run")] --> IM["imagine: SAMPLES=96 WM rollouts<br/>per anchored state of TASK"]
  IM --> RP["replay: each rollout in LIBERO<br/>after its real prefix"]
  RP --> LB["labels: sim success per rollout"]
  LB --> SE["select: sim successes,<br/>at most CAP=16 per state"]
  PO[("POOL: earlier imagined runs")] --> SE
  SE --> SF["sft: TASK's demo + imagined 50/50<br/>data.task_ids=[TASK]"]
  BA[("base policy<br/>ep1 @30k")] --> EB["eval base<br/>TASK x test seeds"]
  SF --> EI["eval Failure-anchored<br/>TASK x test seeds"]
  EB --> RE["report: Base vs Failure-anchored"]
  EI --> RE
```

| Stage | Does | Settings | Time (task 4) |
|---|---|---|---|
| `imagine` | Base policy closed loop in the WM from each failure-anchored state's anchors (`ANCHORS`, made with `anchor/select.py --no-anchor-successes`); sample \(k\) starts from anchor \(k\) modulo their number | `SAMPLES` 96 from `FIRST_SAMPLE` 0 on each of task 4's 15 anchored states; `PARTS` 4, at most 10 envs each | ~3 h for 960 episodes on 2 GPUs |
| `replay`, `labels` | Each imagined rollout replayed in LIBERO after its real source's actions up to the anchor; its sim success is the label (`all/replay_judge.jsonl`) | 50 envs | ~9 h for 960 episodes |
| `select` | Sim successes of this run and of `POOL`, at most `CAP` per state (random, `SEED`), as one LeRobot dataset cut at the first sim success, on WM frames | `CAP` 16 | minutes |
| `sft` | Fine-tune the base for 10k steps (lr 1e-4 cosine, 500 warmup, batch 256) on the task's demo and the imagined data at 50/50 (`data.task_ids=[TASK]`) | `SFT_SEEDS` 1000 | ~3 h |
| `eval` | Base (unless `BASE_EVAL`) and every SFT run on the task's 50 test states, one pass per test seed | `TEST_SEEDS` 0,1,42 | ~5 min per pass |
| `report` | `report.md`: the task's test SR, Failure-anchored minus Base, and the kept data | — | seconds |

The first run of this setup, on task 4, is recorded in [`experiments/task4_focus.md`](experiments/task4_focus.md).

### Multi-task protocol

This protocol is not the default; its settings will be revisited after the focused-task experiments.[^multitask]
`run_protocol.sh` runs one experiment end to end with fixed settings, so two runs differ only in the settings recorded in their `protocol.json`.
It starts from the base policy (ep1 @ 30k) and the stock WM, and compares three arms on the test states: **Base**, **Demos only**, and **Demos + imagined**.
The defaults are the ep1 setup: 1 LIBERO demo per task (`DEMOS_PER_TASK`) and `real_val_ep1_seeds0-1-2-42` as the validation run (`VAL_REAL`).
Demos + imagined applies the ranking of targeted imagination (8 rollouts per state, top 4) to every task, as broad imagination does, so it changes only task coverage against targeted imagination.
The chunk-level arm, the oracle arm, and WM fine-tuning are not part of it.

```bash
bash examples/imagination/run_protocol.sh ~/datastorage/runs/imagination/protocol_v1
```

```mermaid
flowchart TD
  RE["real: base policy in LIBERO<br/>300 imagination states x 4 seeds"] --> AN["anchors: failure start points<br/>(ANCHOR_METHOD, e.g. ace rnd_oe)"]
  AN --> AR["anchor_report"]
  RE --> IM["imagine: N=8 WM rollouts per state<br/>from the reset frame, or only anchored states from their anchors"]
  AN --> IM
  IM --> JU["judge: DINO head<br/>(Robometer alongside)"]
  JU --> EX["export: top KEEP=4 judged<br/>successes per state"]
  EX --> RK["replay_kept: kept actions<br/>replayed in LIBERO (measured only)"]
  DE[("LIBERO demos<br/>DEMOS_PER_TASK=1")] --> SD["sft_demos<br/>one run per SFT seed"]
  DE --> SI["sft_imagined: demos + imagined 50/50<br/>one run per SFT seed"]
  EX --> SI
  BA[("base policy<br/>ep1 @30k")] --> EB["eval_base<br/>one pass per test seed"]
  SD --> ED["eval_demos<br/>every SFT run x every test seed"]
  SI --> EI["eval_imagined<br/>every SFT run x every test seed"]
  VA[("real_val_ep1_seeds0-1-2-42")] --> MO["monitor: WM replay<br/>of the validation run"]
  EB --> RP["report: SR at any step, per SFT and test seed,<br/>paired bootstrap over states"]
  ED --> RP
  EI --> RP
  AR --> RP
  RK --> RP
  MO --> RP
```

| Stage | Does | Settings | Time |
|---|---|---|---|
| `real` | Base policy in LIBERO on the imagination states, one pass per seed into `episodes/state_<id>_seed_<s>.npz` | `REAL_SEEDS` 0,1,2,42 (1,200 episodes) | ~1.6 h |
| `anchors` | Only with `ANCHOR_METHOD` set: [failure anchors](#failure-anchors) from the real run, with the detector in `ANCHOR_DETECTOR` (fitted on `ANCHOR_CALIBRATION` if missing) | `ace rnd_oe` combined with AND; 6-boundary sums, per-boundary threshold at the 90th percentile, first crossing, 16-step lead; failures and alarmed successes | — |
| `anchor_report` | Only with `ANCHOR_METHOD` set: `anchor_report.md`, the anchors' alarm rates (TPR, TNR, FPR, FNR), median anchor, and states anchored / abandoned, all tasks and per task (`anchor/compare_anchors.py --report`) | — | seconds |
| `imagine` | Base policy closed loop in the WM from each state's real reset frame | 8 rollouts per state (2,400 episodes), 4 parallel parts, part p on GPU p % `NGPU` | ~8.5 h on 2 GPUs |
| `judge` | Robometer and DINO-head success calls on the imagined rollouts; the head's decide the export (Robometer's with `JUDGE_HEAD=`) | threshold 0.5, 3 scores in a row; Robometer every 8 steps, head clips ending every 8 steps | ~1 h |
| `export` | One dataset per task: per state, the top 4 judged successes, cut at `success_step` | — | minutes |
| `replay_kept` | Each kept episode replayed open loop in LIBERO: its real source episode's actions up to the anchor, in the source's batch slot (pixel-exact), then the kept actions; `replay_kept/report.json` has sim success and failure per task. Measured only, the export does not depend on it | at most `ENV_BUDGET` (60) envs at once | ~40 min |
| `sft_demos`, `sft_imagined` | Fine-tune the base for 10k steps (lr 1e-4 cosine, 500 warmup, batch 256) on the demos (1 per task), or on the demos and imagined data at 50/50 per batch, with equal weight per task in the imagined half; one run per SFT seed into `sft/<arm>/seed_<t>/` | `SFT_SEEDS` 1000,42,1001 (`actor.seed`) | ~1.7 h per run |
| `eval_*` | Base and every SFT run on the 500 test states, one pass per test seed into `eval/base/seed_<s>/` and `eval/<arm>/train_<t>/seed_<s>/` | `TEST_SEEDS` 0,1,42 | ~40 min per pass |
| `monitor` | Open-loop disagreement on the validation run, judged on both sides | — | ~3 h |
| `report` | `report.md` in the format of [Reporting results](#reporting-results), plus kept data, anchor detection, the kept data's replay, and disagreement per task | — | minutes |

Settings are environment variables with the defaults above (`REAL_SEEDS`, `N`, `KEEP`, `ANCHOR_METHOD`, `ANCHOR_CALIBRATION`, `ANCHOR_DETECTOR`, `ANCHOR_FIT_ARGS`, `ANCHOR_ARGS`, `JUDGE_HEAD`, `SEED`, checkpoints, and paths; see the script header).
Running again with the same run directory skips finished stages (`<stage>.done`) and refuses changed settings.
`BASE_EVAL` reuses a finished test evaluation of the base policy instead of running it again.

## Method

### Failure anchors

Imagination from the reset frame spends most of its WM budget on the part of the episode the policy already handles.
Failure anchors start it instead from a real frame shortly before a real episode starts to fail, so the imagined rollouts try recoveries.
The simulator already says which real episodes failed; the anchor only has to say when.
The detector follows [FIPER](https://github.com/learnsyslab/fiper)'s code (`13d79c5`, cloned into `third_party/fiper`, not tracked): it is fitted once on a calibration run, frozen, and applied to any run.

**Fit** (`anchor/fit.py`), per task, as FIPER treats each task as its own dataset:

1. **Calibration episodes.** The successes of `--calibration`, a run collected only to calibrate (FIPER's calibration rollouts), or with `--calibration-subset fiper` FIPER's in-run split, the first min(successes / 2, 20% of episodes) successes.
   A task with fewer than `--min-calibration` (50) is uncalibrated: no model, no threshold, no anchors.
2. **Scores.** Each `--method` (table below) is fitted on the task's calibration successes, up to their first success, and scores every chunk boundary (every 8 steps).
3. **Thresholds.** Each boundary's score plus 1e-6 is summed over the last `w` boundaries; from the calibration successes' sums before their first success, every threshold style at every `--quantiles` value and `--windows` size: `ct_quantile` (the quantile of each success's largest sum, one value), `tvt_quantile` (the quantile at each boundary) and `tvt_cp_band` (FAIL-Detect's conformal band).

**Apply** (`anchor/select.py`), with the frozen detector on `--real`:

4. **Alarm.** A method's ratio is its sum over the task's threshold (`--threshold`, `--quantile`, `--window`), so 1 is at threshold; `--combine and` (FIPER's detector) takes the smallest ratio of the methods and `or` the largest.
   An episode's alarm is the first boundary whose ratio exceeds 1.
5. **Anchor.** An episode with an alarm is anchored `--lead` steps before it, at most at step `--max-anchor`: a failure, or a success alarmed before its first success (`--no-anchor-successes` anchors failures only).
   An episode without an alarm, and every episode of an uncalibrated task, is abandoned.
6. **Imagine.** Each state's start points are its anchored episodes. A state without one is abandoned and gets no imagined rollouts.
   Imagined sample \(k\) (`state_<id>_sample_<k>.npz`) starts from point \(k\) modulo their number and runs to step 240 of the real episode.
   Judge, export and SFT are unchanged.

`select.py` also writes FIPER's metrics (TPR, TNR, accuracy, detection time, TWA; a success counts only before its first success) for its settings, overall and per task, and for the detector's whole grid of methods, styles, quantiles and windows.
Run on the calibration run itself, it leaves the calibration episodes out of them.

| `--method` | Score | Options (`fit.py`) |
|---|---|---|
| `ace` | FIPER's action-chunk entropy: the policy draws 32 chunks over its 32-step horizon; at each horizon step, the Shannon entropy of their end-effector paths (cumulative xyz deltas, FIPER's positions for velocity actions without states) on a grid whose cells are 3% of each axis's range over the task's calibration paths; the mean over steps. A run's sampled paths are kept in `ace_paths.npz` in its cache directory | `--ace-samples`, `--ace-cell-size` |
| `rnd_oe` | FIPER's RND-OE: random network distillation on the policy's observation embedding (`encode_obs`, 2304-d), one predictor per task trained on its calibration boundaries. A random 10% of them validates; training keeps the best epoch and stops after 7 epochs without improvement, or when validation error exceeds 5 times training error after epoch 20. The score is the predictor's error | `--rnd-epochs`, `--rnd-patience`, `--rnd-weights` (reuse another detector's predictors) |

| Option (`select.py`) | Default | Raising it |
|---|---|---|
| `--window` | 6 | Fewer alarms from single-boundary blips; alarms come up to (w − 1) · 8 steps later |
| `--threshold` | `tvt_quantile` | The most alarms, and so the most anchored states: it bounds false alarms per boundary, not per episode. `ct_quantile` and `tvt_cp_band` bound them per episode, with fewer alarms on failures too |
| `--quantile` | 0.9 | Fewer alarms on failures and successes alike |
| `--combine` | `and` | `or` alarms whenever any method does |
| `--lead`, `--max-anchor` | 16, 160 | Moves anchors earlier, or caps them; alarms don't change |
| `--anchor-successes` | on | Successes alarmed before their first success are anchored too, for more anchored states |

Three places depart from FIPER's code, each marked in ours:

- **CP band sign.** FIPER's `utils.py:183` sets the band height from how far successes fall below the mean curve; ours from how far they rise above it, since the band bounds scores from above.
- **Threshold padding.** FIPER's config sets `extend_threshold: "last"`, but its code reads `extend_thresholds` and so pads time-varying thresholds with their mean; ours repeats the last value.
- **ACE grid.** FIPER's `entropy_eval.py:89-90` shifts the z cell index twice; ours shifts every axis once.

On the ladder run's RND-OE scores (demo-trained, before this detector), with FIPER's in-run split, a 2-boundary window and quantile 0.9, the share of held-out successes alarmed is 13% for `ct_quantile`, 53% for `tvt_quantile` and 10% for the sign-fixed `tvt_cp_band` (tasks 0–8).

The code lives in `anchor/`: `fiper.py` holds FIPER's calibration and metrics (pure NumPy), `score.py` the methods (`RealRun` reads a run at its chunk boundaries; each method subclasses `AnchorScore` with `fit()` and `score()` and joins `SCORES`), `fit.py` and `select.py` the two stages.
Run the `anchor/` modules from the repository root with `python -m`; run as a file, `select.py` would shadow Python's `select` module.

```bash
python -m examples.imagination.anchor.fit --method ace rnd_oe --calibration <fiper_train run> --ckpt <policy> --out <detector>
python -m examples.imagination.anchor.select --detector <detector> --real <run>/real --out <run>/anchors.json
python -m examples.imagination.anchor.select --detector <detector> --real <run>/real --threshold tvt_cp_band \
  --out <run>/anchors_band.json --cache-dir <run>   # reuses <run>/ace.npz and <run>/rnd_oe.npz
python -m examples.imagination.anchor.compare_anchors <run_a>/anchors.json <run_b>/anchors.json
python examples/imagination/imagine_rollouts.py --mode policy --real <run>/real --anchors <run>/anchors.json ...
```

`detector.json` holds the methods and their options, the calibration episodes, each task's fit, and the thresholds as `[method][style][quantile][window][task]`; each method's fitted state sits beside it.
`anchors.json` holds the detector and settings, the thresholds used, the metrics and grid, `sources` (each anchored state's start points), and per episode its raw scores, ratio, alarm, anchor, and `anchor_reason` (`alarm`, `no_alarm` or `uncalibrated`).
In the protocol, `ANCHOR_METHOD` lists the methods, `ANCHOR_CALIBRATION` names the calibration run, `ANCHOR_DETECTOR` the detector directory (fitted there if it has none), and `ANCHOR_FIT_ARGS` and `ANCHOR_ARGS` pass more options to `fit.py` and `select.py`.

### Measuring WM dynamics error

Replay each step-1 real rollout's actions in the WM from the same initial frame (open loop, `imagine_rollouts.py --mode replay`), and score the real and replayed frames with the same judge (Robometer, as in selection); `wm_fidelity.py --replay` computes the rates below.
A task's disagreement rate is the fraction of its episodes where the two calls differ; split it into fake successes (replay succeeds, real fails) and missed successes (replay fails, real succeeds).
Track it for every task each iteration.

Measure it only in open loop.
In closed loop the policy acts on generated frames, so the gap between imagined and real SR mixes dynamics error with the policy's behavior on those frames.

### Measuring reward errors

Measure reward false positives (FP) in two places:

- **Real frames.** Score the step-1 real videos with Robometer and compare against the simulator's success flags.
  This gives its FP rate. The threshold stays at 0.5 and is not recalibrated for now.
- **Imagined frames.** Each iteration, manually audit a random sample of kept imagined rollouts.
  Only this catches errors caused by WM artifacts.

Do not replay imagined actions in LIBERO to check rewards.
A policy acting on imagined frames does not reproduce the same trajectory in the real environment, so a failed replay usually means divergence, not a reward error.

## Rules

### Fixed design decisions

Ask the project owner before changing any of these.

- **State split.** Imagination / validation / test as in [Data splits](#data-splits); never roll out, imagine, or tune on test.
- **Task coverage.** Focus on one low-success task, task 4 by default: imagine, curate data, fine-tune and evaluate on it alone; no cross-task evaluation.[^multitask]
- **Evaluation.** Report SR on the focused task's 50 test states, one rollout per state for each of the test seeds 0, 1, 42 (150 episodes per model). A test seed sets the LIBERO env seeds and the policy's sampling noise.
- **Real rollouts.** Collect real rollouts as one pass per seed, one rollout per state each (real seeds 0, 1, 2, 42 on the imagination states). An episode is named by its state and seed (`state_<id>_seed_<s>`), an imagined one by its state and sample (`state_<id>_sample_<k>`); runs with reruns are not read.
- **Arms.** Base and Failure-anchored. There is no Demos only arm; gains are stated against Base.
- **Training seeds.** Train with SFT seed 1000 (`actor.seed`), and evaluate the run on all test seeds.
- **Filtering.** Sim labels: keep the imagined rollouts whose LIBERO replay succeeds, at most 16 per state. Add imagination rounds (more samples per state) when too few succeed.
- **Start step.** Imagination starts only from [failure anchors](#failure-anchors) of failed real episodes (`--no-anchor-successes`); states without one get no imagined rollouts.
- **Training frames.** The policy trains on imagined frames and has no real-frame replay arm.
- **Fine-tuning.** Only the WM is fine-tuned, on real rollouts. Robometer is used off the shelf.

### Constraints in the current code

- **Initial frames.** The WM environment reads initial frames from `initial_image_path` in the WM checkpoint's dataset format.
  Step 1 must write real initial frames in that format, keyed by init-state id.
- **Seeds.** `MultitaskDiTPolicy.sample_actions` is called without a generator, and `OpenSoraBackend` draws noise from the global RNG and ignores `seeds`.
  Rollouts in a group differ, but a single rollout cannot be reproduced from a seed, so save its actions.
- **Episode length.** The policy's frame history requires every episode to run for the full `max_episode_steps`, so set `ignore_terminations: True` in both LIBERO and the WM.
  Score rollouts after they finish, instead of using the WM's built-in `ResnetRM` termination.
- **Frame convention.** The WM's training frames must match the orientation and crop of the LIBERO frames the policy was trained on.
  Check this before WM fine-tuning.

### Reporting results

Every results section leads with one comparison table in this format:

| Test SR (3 test seeds, 150 episodes per task per model) | Base | Failure-anchored |
|---|---|---|
| **Task 4** | **x%** | **x%** |

- **Header cell.** The evaluation setting: seeds and episodes per task.
- **Columns.** Base first, then one column per data arm, named by its training data. No Demos only column.
- **Rows.** The focused task in bold (`report.py --tasks`).
- **Below the table.** Each arm's SR per SFT seed and per test seed, then each arm minus Base, with 95% paired bootstrap intervals over states (a state's SR is its mean over all of the arm's episodes). Report success at any step only.

## Data and results

### Saved truncated sets

Under `~/datastorage/datasets/imagination_truncated/`, one LeRobot dataset per task (`task_0` … `task_9`).
`meta/episodes.jsonl` holds each episode's Robometer `success_prob`, `score_steps`, `success`, and `success_step`, and `selection.json` points back to the source rollouts.

| Set | Rollouts |
|---|---|
| `imagined_iter2` | Broad imagination: 160 per task (tasks 1, 3, 9 reuse reruns 0–3 of targeted imagination) |
| `real_dit_ep10_30k` | Real LIBERO rollouts of ep10 @30k on trials 0–39, 4 reruns: 160 per task |

### Experiments

Run records live under [`experiments/`](experiments/), one file per topic, newest first:

| Topic | File |
|---|---|
| Task 4 focus: failure-anchored imagination, sim labels, task-4 fine-tune (2026-11-28) | [`experiments/task4_focus.md`](experiments/task4_focus.md) |
| Broad imagination under the protocol (2026-11-10) | [`experiments/broad_protocol.md`](experiments/broad_protocol.md) |
| Broad imagination, episode vs chunk level; targeted vs broad (2026-11-07, 2026-11-09) | [`experiments/broad.md`](experiments/broad.md) |
| Targeted imagination on tasks 1, 3, 9; stock-WM open-loop disagreement (2026-11-05, 2026-11-06) | [`experiments/targeted.md`](experiments/targeted.md) |
| Early image-only policy and Robometer on held-out states (2026-11-02; superseded by Multitask DiT) | [`experiments/base_robometer.md`](experiments/base_robometer.md) |

[^multitask]: The multi-task settings (imagining every task, evaluating on all 500 test states, three SFT seeds, judge-based filtering, and `run_protocol.sh`) will be revisited after the focused-task experiments.
