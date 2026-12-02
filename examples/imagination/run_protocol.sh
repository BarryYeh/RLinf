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

# One run of the imagination SFT protocol (README "Protocol"), resumable.
#
#   real           the base policy on the imagination states, one pass per REAL_SEEDS seed
#   anchors        with ANCHOR_METHOD set, start points shortly before each real failure
#                  the FIPER detector alarms on (fitted on ANCHOR_CALIBRATION into
#                  ANCHOR_DETECTOR unless that already holds one); states without
#                  one are abandoned
#   anchor_report  with ANCHOR_METHOD set, anchor_report.md: alarm rates (TPR, TNR,
#                  FPR, FNR), median anchor, states anchored / abandoned, per task
#   imagine        N closed-loop rollouts per state in the world model, PARTS in
#                  parallel, part p on GPU p % NGPU
#   judge          Robometer and DINO success head (JUDGE_HEAD) calls on the imagined
#                  rollouts; the head's calls decide the export, Robometer's with
#                  JUDGE_HEAD=
#   export         per task, the top KEEP judged successes per state, cut at success
#   replay_kept    each kept episode replayed open loop in LIBERO after its real
#                  source's actions up to the anchor, in at most ENV_BUDGET envs;
#                  replay_kept/report.json: sim success and failure per task
#   sft            demos only, and demos + imagined at 50/50 (equal weight per task),
#                  one run per SFT_SEEDS seed
#   eval           base, and each SFT run of demos and imagined, on the test states,
#                  one pass per TEST_SEEDS seed
#   monitor        open-loop replay of the validation run, judged on both sides
#   report         report.md / report.json, with the anchor and replay_kept tables
#
# Usage: run_protocol.sh <run_dir>. Settings are the environment variables below;
# the first run records them in <run_dir>/protocol.json, and a later run with
# other settings refuses to start. A finished stage leaves <run_dir>/<stage>.done.
set -uo pipefail

RUN=$(realpath -m "${1:?usage: run_protocol.sh <run_dir>}")
REPO=$(realpath "$(dirname "$0")/../..")
DS=$HOME/datastorage

BASE_CKPT=${BASE_CKPT:-$DS/runs/rlinf/20261102-multitask_dit_sweep/ep1/libero_spatial_sft_multitask_dit_ep1/checkpoints/global_step_30000/actor/model_state_dict/full_weights.pt}
MODEL_CFG=${MODEL_CFG:-$REPO/examples/embodiment/config/model/multitask_dit.yaml}
WM_CKPT=${WM_CKPT:-$DS/models/RLinf-OpenSora-LIBERO-Spatial}
STATES=${STATES:-$DS/datasets/libero_spatial_states}
DEMOS=${DEMOS:-$DS/datasets/libero}
DEMOS_PER_TASK=${DEMOS_PER_TASK:-1}
VAL_REAL=${VAL_REAL:-$DS/datasets/dream/real/real_val_ep1_seeds0-1-2-42}
REAL_SEEDS=${REAL_SEEDS:-0,1,2,42}  # real rollout seeds, one rollout per imagination state each
N=${N:-8}
KEEP=${KEEP:-4}
ANCHOR_METHOD=${ANCHOR_METHOD:-}  # failure-anchor scores (anchor/fit.py --method), e.g. "ace rnd_oe"; empty = start every imagined episode from its reset frame
ANCHOR_CALIBRATION=${ANCHOR_CALIBRATION:-}  # collect_rollouts.py run the detector is fitted on, e.g. fiper_train
ANCHOR_DETECTOR=${ANCHOR_DETECTOR:-$RUN/detector}  # fit.py output; fitted here if it has no detector.json
ANCHOR_FIT_ARGS=${ANCHOR_FIT_ARGS:-}  # more anchor/fit.py options, e.g. "--ace-samples 32"
ANCHOR_ARGS=${ANCHOR_ARGS:-}      # more anchor/select.py options, e.g. "--window 4"
# A reward/train.py dino run whose head judges the imagined rollouts; JUDGE_HEAD= (empty)
# = Robometer, as in run dirs from before the head.
JUDGE_HEAD=${JUDGE_HEAD-$DS/runs/imagination/reward_classifier/runs/dino_lr1e-4}
SEED=${SEED:-0}
PARTS=${PARTS:-4}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
ENV_BUDGET=${ENV_BUDGET:-60}  # LIBERO envs at once in replay_kept
TRIALS=${TRIALS:-}            # imagination trials per task, empty = all
TEST_TRIALS=${TEST_TRIALS:-}  # test trials per task, empty = all 50
TEST_SEEDS=${TEST_SEEDS:-0,1,42}  # test seeds, one rollout per test state each
SFT_SEEDS=${SFT_SEEDS:-1000,42,1001}  # actor.seed of each SFT run per arm
SFT_STEPS=${SFT_STEPS:-10000}
MONITOR=${MONITOR:-1}
BASE_EVAL=${BASE_EVAL:-}      # a finished test eval of BASE_CKPT to reuse, empty = run it
MAIN_VENV=${MAIN_VENV:-$REPO/.venv}
OPENSORA_VENV=${OPENSORA_VENV:-$DS/venvs/opensora}
ROBOMETER_VENV=${ROBOMETER_VENV:-$DS/venvs/robometer}
export HF_HOME=${HF_HOME:-$DS/cache/huggingface}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$REPO
CACHE_DIR=${CACHE_DIR:-$DS/cache/multitask_dit}
SETTINGS=(BASE_CKPT MODEL_CFG WM_CKPT STATES DEMOS DEMOS_PER_TASK VAL_REAL REAL_SEEDS N KEEP
  SEED PARTS TRIALS TEST_TRIALS TEST_SEEDS SFT_SEEDS SFT_STEPS MONITOR BASE_EVAL)
# Recorded only when set, so run dirs from before the setting still resume.
[ -z "$ANCHOR_METHOD" ] || SETTINGS+=(ANCHOR_METHOD ANCHOR_CALIBRATION ANCHOR_DETECTOR
  ANCHOR_FIT_ARGS ANCHOR_ARGS)
[ -z "$JUDGE_HEAD" ] || SETTINGS+=(JUDGE_HEAD)

IMAGINATION=$REPO/examples/imagination
PY=$MAIN_VENV/bin/python
mkdir -p "$RUN"
cd "$REPO"
log() { echo "$(date '+%F %T') $*" | tee -a "$RUN/pipeline.log"; }
fail() { log "FAILED: $*"; exit 1; }

# Records the settings on the first run and refuses a mismatch later.
settings=$(for name in "${SETTINGS[@]}"; do printf '%s\t%s\n' "$name" "${!name}"; done)
SETTINGS_TSV="$settings" GIT_HEAD=$(git rev-parse HEAD) GIT_DIFF=$(git diff --stat HEAD | tail -1) \
  $PY - "$RUN/protocol.json" <<'EOF' || exit 1
import json, os, sys
from pathlib import Path
path = Path(sys.argv[1])
settings = dict(line.split("\t", 1) for line in os.environ["SETTINGS_TSV"].splitlines())
if path.exists():
    recorded = json.loads(path.read_text())["settings"]
    # Retired: start points come only from anchors.json; 0 was the reset frame.
    if recorded.pop("ANCHOR_STEP", "0") != "0":
        sys.exit(f"Expected ANCHOR_STEP 0 in {path}; a fixed start step is no longer supported.")
    if recorded != settings:
        diff = {k: (recorded.get(k), v) for k, v in settings.items() if recorded.get(k) != v}
        sys.exit(f"Expected the settings recorded in {path}, found changes {diff}; use a new run dir.")
else:
    git = {"head": os.environ["GIT_HEAD"], "diff_stat": os.environ["GIT_DIFF"]}
    path.write_text(json.dumps({"settings": settings, "git": git}, indent=2))
EOF

# Runs "$@" as stage $1 unless it is done.
stage() {
  local name=$1
  shift
  if [ -f "$RUN/$name.done" ]; then
    log "$name: done before, skipping"
    return 0
  fi
  log "$name: start"
  "$@" || fail "$name"
  touch "$RUN/$name.done"
  log "$name: done"
}

judge() {
  "$ROBOMETER_VENV/bin/python" -m examples.imagination.reward.judge --model robometer \
    --rollouts "$1" > "$1.judge.log" 2>&1
}

judge_imagined() {  # Robometer, plus the success head when JUDGE_HEAD is set
  judge "$1" || return 1
  [ -z "$JUDGE_HEAD" ] && return 0
  $PY -m examples.imagination.reward.judge --model dino --weights "$JUDGE_HEAD" \
    --rollouts "$1" > "$1.dino_judge.log" 2>&1
}

collect() {  # collect <ckpt> <out> <collect_rollouts args...>
  local ckpt=$1 out=$2
  shift 2
  $PY "$IMAGINATION/collect_rollouts.py" --ckpt "$ckpt" --model-cfg "$MODEL_CFG" \
    --out "$out" --ignore-terminations "$@" > "$out.log" 2>&1
}

real() {
  collect "$BASE_CKPT" "$RUN/real" --init-states-dir "$STATES/imagination" \
    --seeds "$REAL_SEEDS" ${TRIALS:+--trials "$TRIALS"}
}

select_anchors() {
  local methods fit_extra extra
  read -ra methods <<< "$ANCHOR_METHOD"
  read -ra fit_extra <<< "$ANCHOR_FIT_ARGS"
  read -ra extra <<< "$ANCHOR_ARGS"
  if [ ! -f "$ANCHOR_DETECTOR/detector.json" ]; then
    if [ -z "$ANCHOR_CALIBRATION" ]; then
      echo "Expected ANCHOR_CALIBRATION, the run to fit the detector on; got none." >&2
      return 1
    fi
    $PY -m examples.imagination.anchor.fit --method "${methods[@]}" \
      --calibration "$ANCHOR_CALIBRATION" --ckpt "$BASE_CKPT" --model-cfg "$MODEL_CFG" \
      --out "$ANCHOR_DETECTOR" --seed "$SEED" "${fit_extra[@]}" \
      > "$RUN/anchor_fit.log" 2>&1 || return 1
  fi
  $PY -m examples.imagination.anchor.select --detector "$ANCHOR_DETECTOR" \
    --real "$RUN/real" --out "$RUN/anchors.json" "${extra[@]}" > "$RUN/anchors.log" 2>&1
}

anchor_report() {
  $PY -m examples.imagination.anchor.compare_anchors "$RUN/anchors.json" \
    --report "$RUN/anchor_report.md" > "$RUN/anchor_report.log" 2>&1
}

imagine() {
  local trials p pids=() start=()
  [ -n "$ANCHOR_METHOD" ] && start=(--anchors "$RUN/anchors.json")
  # The real run's trial ids, split into PARTS contiguous ranges of near-equal size.
  read -ra trials <<< "$($PY -c "
import sys; sys.path.insert(0, '$IMAGINATION')
from common import load_records
ids = sorted({r['trial_id'] for r in load_records('$RUN/real')})
parts = min($PARTS, len(ids))
size, extra = divmod(len(ids), parts)
start = 0
for p in range(parts):
    end = start + size + (p < extra)
    print(','.join(map(str, ids[start:end])), end=' ')
    start = end
")"
  mkdir -p "$RUN/imagined"
  for p in "${!trials[@]}"; do
    CUDA_VISIBLE_DEVICES=$((p % NGPU)) "$OPENSORA_VENV/bin/python" \
      "$IMAGINATION/imagine_rollouts.py" --mode policy \
      --real "$RUN/real" --wm-ckpt "$WM_CKPT" --ckpt "$BASE_CKPT" --model-cfg "$MODEL_CFG" \
      --out "$RUN/imagined/part_$p" --trials "${trials[$p]}" --samples "$N" \
      "${start[@]}" --num-envs 10 --seed $((SEED + p)) --no-fused-kernels \
      > "$RUN/imagined/part_$p.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || return 1; done
  mkdir -p "$RUN/imagined/all/episodes"
  ln -sf "$RUN"/imagined/part_*/episodes/*.npz "$RUN/imagined/all/episodes/"
}

export_kept() {
  local t pids=() labels=()
  [ -n "$JUDGE_HEAD" ] && labels=(--labels "$RUN/imagined/all/dino_judge.jsonl")
  rm -rf "$RUN/lerobot_imagined"
  for t in $(seq 0 9); do
    $PY "$IMAGINATION/export_imagined.py" --rollouts "$RUN/imagined/all" --task-id "$t" \
      --keep "$KEEP" --out "$RUN/lerobot_imagined/task_$t" "${labels[@]}" \
      > "$RUN/lerobot_imagined.task_$t.log" 2>&1 &
    pids+=($!)
  done
  for t in "${pids[@]}"; do wait "$t" || return 1; done
}

replay_kept() {
  local envs n p pids=() parts=() out=$RUN/replay_kept
  envs=$($PY -c "import sys; sys.path.insert(0, '$IMAGINATION')
from common import recorded_num_envs; print(recorded_num_envs('$RUN/real'))") || return 1
  n=$((ENV_BUDGET / envs))
  if [ "$n" -lt 1 ]; then
    log "Expected ENV_BUDGET at least the real run's $envs envs per batch, got $ENV_BUDGET."
    return 1
  fi
  rm -rf "$out"
  mkdir -p "$out"
  for p in $(seq 0 $((n - 1))); do
    $PY "$IMAGINATION/collect_rollouts.py" --replay-actions "$RUN/imagined/all" \
      --prefix-real "$RUN/real" --replay-kept "$RUN"/lerobot_imagined/task_* \
      --model-cfg "$MODEL_CFG" --init-states-dir "$STATES/imagination" \
      --out "$out/part_$p" --part "$p/$n" --ignore-terminations \
      > "$out/part_$p.log" 2>&1 &
    pids+=($!)
    parts+=("$out/part_$p")
  done
  for p in "${pids[@]}"; do wait "$p" || return 1; done
  $PY "$IMAGINATION/replay_kept.py" --replays "${parts[@]}" \
    --datasets "$RUN"/lerobot_imagined/task_* --out "$out/report.json" \
    > "$out/report.log" 2>&1
}

sft() {  # sft demos|imagined: <RUN>/sft/<arm>/seed_<t> per SFT seed
  local arm=$1 paths=$DEMOS ept=$DEMOS_PER_TASK t datasets=() w weights data out
  data=("data.train_data_paths=$DEMOS" "data.episodes_per_task=$DEMOS_PER_TASK")
  if [ "$arm" = imagined ]; then
    # Tasks without a kept episode get no dataset; the others share half the batch.
    for t in "$RUN"/lerobot_imagined/task_*; do
      [ "$($PY -c "import json; print(json.load(open('$t/selection.json'))['episodes'])")" -gt 0 ] \
        && datasets+=("$t")
    done
    w=$($PY -c "print(0.5 / ${#datasets[@]})")
    weights=0.5
    for t in "${datasets[@]}"; do paths+=",$t"; ept+=",null"; weights+=",$w"; done
    data=("data.train_data_paths=[$paths]" "data.episodes_per_task=[$ept]"
      "data.sampling_weights=[$weights]")
  fi
  for t in ${SFT_SEEDS//,/ }; do
    out=$RUN/sft/$arm/seed_$t
    [ -f "$(sft_ckpt "$arm" "$t")" ] && continue
    mkdir -p "$out"
    echo "${data[*]}" > "$out.log"
    EMBODIED_PATH=$REPO/examples/sft REPO_PATH=$REPO $PY examples/sft/train_vla_sft.py \
      --config-path "$REPO/examples/sft/config/" --config-name libero_spatial_sft_multitask_dit \
      runner.logger.log_path="$out" runner.logger.experiment_name="$arm" \
      runner.max_steps="$SFT_STEPS" runner.save_interval="$SFT_STEPS" \
      actor.seed="$t" actor.micro_batch_size=64 actor.global_batch_size=256 \
      actor.model.model_path="$BASE_CKPT" \
      actor.optim.lr=1.0e-4 actor.optim.lr_warmup_steps=500 \
      actor.optim.total_training_steps="$SFT_STEPS" \
      "${data[@]}" data.cache_dir="$CACHE_DIR" \
      >> "$out.log" 2>&1 || return 1
  done
}

sft_ckpt() {  # sft_ckpt <arm> <seed>
  echo "$RUN/sft/$1/seed_$2/$1/checkpoints/global_step_$SFT_STEPS/actor/model_state_dict/full_weights.pt"
}

eval_arm() {  # eval_arm <arm>: <RUN>/eval/<arm>/train_<t> per SFT seed
  local t
  for t in ${SFT_SEEDS//,/ }; do
    test_eval "$1/train_$t" "$(sft_ckpt "$1" "$t")" || return 1
  done
}

test_eval() {  # test_eval <name> <ckpt>: <RUN>/eval/<name>/seed_<s> per test seed
  local s out=$RUN/eval/$1
  mkdir -p "$out"
  for s in ${TEST_SEEDS//,/ }; do
    [ -f "$out/seed_$s/summary.json" ] && continue
    collect "$2" "$out/seed_$s" --seeds "$s" ${TEST_TRIALS:+--trials "$TEST_TRIALS"} \
      || return 1
  done
}

monitor() {
  local m=$RUN/monitor
  mkdir -p "$m/real"
  ln -sfn "$VAL_REAL/episodes" "$m/real/episodes"
  cp "$VAL_REAL/summary.json" "$m/real/summary.json"
  "$OPENSORA_VENV/bin/python" "$IMAGINATION/imagine_rollouts.py" --mode replay \
    --real "$m/real" --wm-ckpt "$WM_CKPT" --out "$m/replay" \
    --num-envs 10 --seed "$SEED" --no-fused-kernels \
    > "$m/replay.log" 2>&1 || return 1
  judge "$m/real" && judge "$m/replay" || return 1
  $PY "$IMAGINATION/wm_fidelity.py" --real "$m/real" --replay "$m/replay" \
    --out "$m/fidelity.json" > "$m/fidelity.log" 2>&1
}

report() {
  local extra=()
  [ -f "$RUN/monitor/fidelity.json" ] && extra=(--fidelity "$RUN/monitor/fidelity.json")
  [ -f "$RUN/anchors.json" ] && extra+=(--anchors "$RUN/anchors.json")
  [ -f "$RUN/replay_kept/report.json" ] && extra+=(--replay-kept "$RUN/replay_kept/report.json")
  $PY "$IMAGINATION/report.py" --out "$RUN/report" \
    --arms "Base=$RUN/eval/base" "Demos only=$RUN/eval/demos" "Demos + imagined=$RUN/eval/imagined" \
    --selections "$RUN"/lerobot_imagined/task_* "${extra[@]}" > "$RUN/report.log" 2>&1
}

stage real real
[ -n "$ANCHOR_METHOD" ] && stage anchors select_anchors
[ -n "$ANCHOR_METHOD" ] && stage anchor_report anchor_report
stage imagine imagine
stage judge judge_imagined "$RUN/imagined/all"
stage export export_kept
stage replay_kept replay_kept
stage sft_demos sft demos
stage sft_imagined sft imagined
if [ -n "$BASE_EVAL" ]; then
  mkdir -p "$RUN/eval" && ln -sfn "$(realpath "$BASE_EVAL")" "$RUN/eval/base"
else
  stage eval_base test_eval base "$BASE_CKPT"
fi
stage eval_demos eval_arm demos
stage eval_imagined eval_arm imagined
[ "$MONITOR" = 1 ] && stage monitor monitor
stage report report
log "protocol finished: $RUN/report.md"
