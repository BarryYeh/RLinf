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

# run.sh <step>: one step of the Robometer-4B LoRA fine-tune.
#   watch    watchdog loop, one check every 10 min until <run>/DONE exists
#   export   RBM training data (CPU, lowest priority)
#   smoke    20-step training run under the GPU lock
#   train    1,000-step training run under the GPU lock
#   select   export every checkpoint, pick one on val_ep1, judge all sets (GPU lock)
# Every job runs in its own process group, recorded in <run>/pids/<job>.pid; the
# watchdog signals only those groups. GPU jobs go through wm_finetune/gpu_run.sh
# and start only once the classifier's final job has finished.
set -euo pipefail
RUN=${RUN:-$HOME/datastorage/runs/imagination/robometer_ft}
REPO=$HOME/repos/RLinf
UPSTREAM=$REPO/third_party/robometer
PY=$HOME/datastorage/venvs/robometer_train/bin/python
WM=$HOME/datastorage/runs/imagination/wm_finetune
mkdir -p "$RUN/pids" "$RUN/logs"

# launch <job> <cmd...>: run <cmd> as its own process group and wait for it.
launch() {
  local job=$1
  shift
  setsid --wait bash -c 'echo $$ > "$0"; exec "$@"' "$RUN/pids/$job.pid" "$@"
}

# train_inner <job> <steps> <eval steps>: one training run on $GPU (default 0), in the
# foreground; the caller holds the GPU lock. Anomaly mode is off (train_rbm.py).
train_inner() {
  local job=$1 steps=$2 eval_steps=$3
  # export_rbm.py writes the cutoff its stored frames are laid out for.
  [ -s "$RUN/dataset_success_cutoff.txt" ] || { echo "missing $RUN/dataset_success_cutoff.txt; run export" >&2; exit 1; }
  local args=(
    model.use_peft=true
    training.load_from_checkpoint=robometer/Robometer-4B
    "data.train_datasets=[rlinf_libero_train]"
    "data.eval_datasets=[rlinf_libero_val]"
    data.max_frames=32
    data.dataset_success_cutoff_file="$RUN/dataset_success_cutoff.txt"
    training.per_device_train_batch_size=8
    training.per_device_eval_batch_size=8
    data.eval_subset_size=64
    training.learning_rate=2e-5
    training.lr_scheduler_type=cosine
    training.warmup_ratio=0.1
    training.weight_decay=0.01
    training.max_steps="$steps"
    training.eval_steps="$eval_steps"
    training.custom_eval_steps="$eval_steps"
    training.output_dir="$RUN/logs"
    training.exp_name="$job"
    training.overwrite_output_dir=true
    "logging.log_to=[]"
    "custom_eval.eval_types=[]"
    "logging.save_best.metric_names=[eval_loss]"
    "logging.save_best.greater_is_better=[false]"
    logging.save_best.keep_top_k=100
    logging.save_best.save_every=null
    hydra.run.dir="$RUN/hydra/$job"
  )
  export HF_HOME=$HOME/datastorage/cache/huggingface HF_TOKEN=$(cat ~/.cache/huggingface/token)
  export ROBOMETER_PROCESSED_DATASETS_PATH=$RUN/processed WANDB_MODE=disabled PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
  cd "$UPSTREAM"
  setsid --wait bash -c 'echo $$ > "$0"; exec "$@"' "$RUN/pids/$job.pid" \
    "$PY" "$REPO/examples/imagination/robometer_ft/train_rbm.py" "${args[@]}"
}

# train <job> <steps> <eval steps> <hours>: train_inner under the GPU lock, queued only
# once the classifier's final job has finished.
train() {
  local job=$1
  if ! grep -qE "(DONE|FAIL) classifier-final" "$WM/LEDGER.md"; then
    echo "classifier-final has not finished; not queuing $job" >&2
    exit 1
  fi
  "$WM/gpu_run.sh" robometer-ft "robometer-ft-$job" "$4" "$RUN/logs/$job.log" \
    bash "$REPO/examples/imagination/robometer_ft/run.sh" _train "$job" "$2" "$3"
}

# judge <model tag> <model path> <set>: robometer_judge.py on one evaluation set (GPU 0).
judge() {
  local tag=$1 model=$2 set=$3 dir=$RUN/eval/$1/$3
  [ -s "$dir/robometer_judge.jsonl" ] && return 0
  mkdir -p "$dir"
  ln -sfn "$RUN/eval/sets/$set" "$dir/episodes"
  (cd "$REPO" && CUDA_VISIBLE_DEVICES=0 "$JUDGE_PY" examples/imagination/robometer_judge.py \
    --rollouts "$dir" --model "$model")
}

score() {
  (cd "$REPO" && PYTHONPATH=$REPO .venv/bin/python -m examples.imagination.robometer_ft.evaluate \
    score --run "$RUN" --model "$1")
}

# select (inside the GPU lock): export every checkpoint, judge val_ep1 with each, keep
# the highest TNR among those with TPR >= 0.95 (or, if none, the highest TPR + TNR),
# then judge every set with it and stock.
select_inner() {
  export HF_HOME=$HOME/datastorage/cache/huggingface HF_TOKEN=$(cat ~/.cache/huggingface/token)
  JUDGE_PY=$HOME/datastorage/venvs/robometer/bin/python
  (cd "$REPO" && PYTHONPATH=$REPO .venv/bin/python -m examples.imagination.robometer_ft.evaluate \
    prepare --run "$RUN")
  for ckpt in "$RUN"/logs/train/ckpt-*; do
    local step=${ckpt##*step=}
    local tag=step_$step
    [ -s "$RUN/exports/$tag/model.safetensors" ] || (cd "$REPO" && PYTHONPATH=$REPO "$JUDGE_PY" \
      -m examples.imagination.robometer_ft.export_lerobot --ckpt "$ckpt" --out "$RUN/exports/$tag")
    judge "$tag" "$RUN/exports/$tag" val_ep1
    score "$tag"
  done
  local best
  best=$("$REPO/.venv/bin/python" -I -c "
import json, pathlib
reports = [json.loads(p.read_text()) for p in pathlib.Path('$RUN/eval').glob('step_*/report.json')]
v = lambda r: r['sets']['val_ep1']
ok = [r for r in reports if v(r)['tpr'] >= 0.95]
best = max(ok, key=lambda r: (v(r)['tnr'], v(r)['tpr'])) if ok else max(reports, key=lambda r: v(r)['tpr'] + v(r)['tnr'])
print(best['model'])")
  echo "== selected $best"
  echo "$best" > "$RUN/eval/selected"
  for set in $(ls "$RUN/eval/sets"); do
    judge "$best" "$RUN/exports/$best" "$set"
    judge stock lerobot/Robometer-4B "$set"
  done
  score "$best"
  score stock
}

case ${1:-} in
  select)
    "$WM/gpu_run.sh" robometer-ft robometer-ft-select 1.5 "$RUN/logs/select.log" \
      setsid --wait bash -c 'echo $$ > "$0"; exec bash "$1" _select' "$RUN/pids/select.pid" "$REPO/examples/imagination/robometer_ft/run.sh"
    ;;
  _select) select_inner ;;
  _train) train_inner "$2" "$3" "$4" ;;
  watch)
    setsid nohup bash -c "while [ ! -e '$RUN/DONE' ]; do
      '$REPO/.venv/bin/python' -I '$REPO/examples/imagination/robometer_ft/watch.py' --run '$RUN'
      sleep 600
    done" > "$RUN/logs/watch_loop.log" 2>&1 < /dev/null &
    ;;
  export)
    cd "$REPO"
    PYTHONPATH=$REPO launch export nice -n 19 ionice -c3 "$PY" \
      -m examples.imagination.robometer_ft.export_rbm --out "$RUN" --workers 8
    ;;
  smoke) train smoke 20 10 0.5 ;;
  train) train train 1000 250 5 ;;
  *)
    echo "usage: run.sh watch|export|smoke|train|select" >&2
    exit 2
    ;;
esac
