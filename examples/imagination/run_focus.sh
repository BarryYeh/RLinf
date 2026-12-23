#!/bin/bash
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

# One run of the focused-task setup (README "Protocol"), resumable.
#
#   imagine   SAMPLES closed-loop rollouts (FIRST_SAMPLE on) per failure-anchored
#             imagination state of TASK, from the failure-only ANCHORS, in the WM,
#             PARTS in parallel, part p on GPU p % NGPU
#   replay    each imagined episode replayed in LIBERO after its real source's actions
#             up to the anchor (one process, 50 envs)
#   labels    sim success label per imagined episode (all/replay_judge.jsonl)
#   select    sim successes of this run and of POOL, at most CAP per state, written as
#             one LeRobot dataset cut at the first sim success (WM frames)
#   sft       the base fine-tuned on TASK only: its demo and the imagined data at 50/50,
#             one run per SFT_SEEDS seed
#   eval      base (unless BASE_EVAL) and each SFT run on TASK's 50 test states, one
#             pass per TEST_SEEDS seed
#   report    report.md: TASK's test SR, Base vs Failure-anchored, and the kept data
#
# Usage: run_focus.sh <run_dir>. Settings are the environment variables below; the
# first run records them in <run_dir>/protocol.json, and a later run with other
# settings refuses to start. A finished stage leaves <run_dir>/<stage>.done.
set -uo pipefail

RUN=$(realpath -m "${1:?usage: run_focus.sh <run_dir>}")
# shellcheck source=examples/imagination/protocol_lib.sh
source "$(dirname "$0")/protocol_lib.sh"

TASK=${TASK:-4}
WM_CKPT=${WM_CKPT:-$DS/models/RLinf-OpenSora-LIBERO-Spatial-ep1-ctx8}
CONDITION_FRAMES=${CONDITION_FRAMES:-8}
REAL=${REAL:-$DS/datasets/dream/real/real_train_ep1_seeds0-1-2-42}  # real run the anchors come from
# Failure-only anchors (anchor/select.py --no-anchor-successes) on REAL.
ANCHORS=${ANCHORS:-$DS/runs/imagination/anchor_selection/fiper_reimpl_smoke/train_tvt6_fail/anchors.json}
FIRST_SAMPLE=${FIRST_SAMPLE:-0}
SAMPLES=${SAMPLES:-96}
POOL=${POOL:-}  # earlier imagined runs (space-separated) whose sim successes join the pool
CAP=${CAP:-16}
SFT_SEEDS=${SFT_SEEDS:-1000}
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
SETTINGS=(TASK BASE_CKPT MODEL_CFG WM_CKPT CONDITION_FRAMES STATES DEMOS REAL ANCHORS
  FIRST_SAMPLE SAMPLES POOL CAP SEED PARTS TEST_SEEDS SFT_SEEDS SFT_STEPS BASE_EVAL)

record_settings "${SETTINGS[@]}"

imagine() {
  local out=$RUN/imagined parts p pids=() envs
  # TASK's anchored states in PARTS groups of near-equal imagined steps, with each
  # group's start-point count: the WM env needs at least --num-envs start episodes.
  mapfile -t parts < <($PY - "$ANCHORS" "$TASK" "$FIRST_SAMPLE" "$SAMPLES" "$PARTS" <<'EOF'
import json, sys
anchors, task, first, samples, parts = sys.argv[1], *map(int, sys.argv[2:])
data = json.load(open(anchors))
task_of = {e["state_id"]: e["task_id"] for e in data["episodes"]}
sources = {int(s): p for s, p in data["sources"].items() if task_of[int(s)] == task}
if not sources:
    sys.exit(f"Expected anchored states of task {task} in {anchors}, found none.")
cost = {s: sum(240 - p[k % len(p)]["anchor_step"] for k in range(first, first + samples))
        for s, p in sources.items()}
load, groups = [0] * parts, [[] for _ in range(parts)]
for s in sorted(cost, key=cost.get, reverse=True):
    i = load.index(min(load))
    load[i] += cost[s]
    groups[i].append(s)
for g in groups:
    if g:
        print(",".join(map(str, sorted(g))), min(10, sum(len(sources[s]) for s in g)))
EOF
  ) || return 1
  for p in "${!parts[@]}"; do
    read -r states envs <<< "${parts[$p]}"
    [ -f "$out/part_$p/summary.json" ] && continue
    rm -rf "$out/part_$p"
    mkdir -p "$out"
    CUDA_VISIBLE_DEVICES=$((p % NGPU)) "$OPENSORA_VENV/bin/python" "$IMAGINATION/imagine_rollouts.py" \
      --mode policy --real "$REAL" --anchors "$ANCHORS" --states "$states" \
      --wm-ckpt "$WM_CKPT" --condition-frames "$CONDITION_FRAMES" --ckpt "$BASE_CKPT" \
      --model-cfg "$MODEL_CFG" --out "$out/part_$p" --first-sample "$FIRST_SAMPLE" \
      --samples "$SAMPLES" --num-envs "$envs" --seed $((SEED + p)) --no-fused-kernels \
      > "$out/part_$p.log" 2>&1 &
    pids+=($!)
  done
  wait_all "${pids[@]}" || return 1
  link_parts "$out"
}

replay() {
  rm -rf "$RUN/replay"
  CUDA_VISIBLE_DEVICES=0 $PY "$IMAGINATION/collect_rollouts.py" --replay-actions "$RUN/imagined/all" \
    --prefix-real "$REAL" --init-states-dir "$STATES/imagination" --ignore-terminations \
    --out "$RUN/replay" > "$RUN/replay.log" 2>&1
}

labels() {
  $PY -m examples.imagination.reward.replay_labels --rollouts "$RUN/imagined/all" \
    --replay "$RUN/replay" > "$RUN/labels.log" 2>&1
}

select_export() {
  rm -rf "$RUN/selected" "$RUN/lerobot"
  # shellcheck disable=SC2086
  $PY "$IMAGINATION/focus_select.py" --imagined $POOL "$RUN/imagined" --task "$TASK" \
    --cap "$CAP" --seed "$SEED" --out "$RUN/selected" > "$RUN/select.log" 2>&1 || return 1
  $PY "$IMAGINATION/export_imagined.py" --rollouts "$RUN/selected" \
    --labels "$RUN/selected/labels.jsonl" --keep "$CAP" --task-id "$TASK" \
    --out "$RUN/lerobot/task_$TASK" > "$RUN/export.log" 2>&1
}

ckpt() { sft_weights "$RUN/sft/seed_$1" imagined; }

sft() {
  local t i=0 pids=()
  for t in ${SFT_SEEDS//,/ }; do
    [ -f "$(ckpt "$t")" ] && continue
    CUDA_VISIBLE_DEVICES=$((i % NGPU)) train_sft "$RUN/sft/seed_$t" imagined "$t" \
      "data.train_data_paths=[$DEMOS,$RUN/lerobot/task_$TASK]" "data.episodes_per_task=[1,null]" \
      "data.sampling_weights=[0.5,0.5]" "data.task_ids=[$TASK]" > "$RUN/sft_seed_$t.log" 2>&1 &
    pids+=($!)
    i=$((i + 1))
    # One SFT run per GPU at a time.
    if [ ${#pids[@]} -ge "$NGPU" ]; then
      wait_all "${pids[@]}" || return 1
      pids=()
    fi
  done
  wait_all "${pids[@]}" || return 1
  for t in ${SFT_SEEDS//,/ }; do [ -f "$(ckpt "$t")" ] || return 1; done
}

eval_one() {  # eval_one <ckpt> <out> <test seed>
  [ -f "$2/summary.json" ] && return 0
  rm -rf "$2"
  mkdir -p "$(dirname "$2")"
  CUDA_VISIBLE_DEVICES=0 $PY "$IMAGINATION/collect_rollouts.py" --ckpt "$1" --model-cfg "$MODEL_CFG" \
    --out "$2" --tasks "$TASK" --ignore-terminations --seeds "$3" > "$2.log" 2>&1
}

evaluate() {
  local s t
  for s in ${TEST_SEEDS//,/ }; do
    [ -n "$BASE_EVAL" ] || eval_one "$BASE_CKPT" "$RUN/eval/base/seed_$s" "$s" || return 1
    for t in ${SFT_SEEDS//,/ }; do
      eval_one "$(ckpt "$t")" "$RUN/eval/imagined/train_$t/seed_$s" "$s" || return 1
    done
  done
}

report() {
  $PY "$IMAGINATION/report.py" --arms "Base=${BASE_EVAL:-$RUN/eval/base}" \
    "Failure-anchored=$RUN/eval/imagined" --reference Base --tasks "$TASK" \
    --selections "$RUN/lerobot/task_$TASK" --out "$RUN/report" > "$RUN/report.log" 2>&1
}

stage imagine imagine
stage replay replay
stage labels labels
stage select select_export
log "select: $(head -1 "$RUN/select.log")"
stage sft sft
stage eval evaluate
stage report report
log "report: $RUN/report.md"
