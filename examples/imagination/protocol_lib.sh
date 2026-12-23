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

# Shared by run_focus.sh and run_protocol.sh, which source it with RUN set to the run
# directory: the settings both have, the resumable stages, and the policy SFT recipe.
# shellcheck shell=bash

IMAGINATION=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
REPO=$(realpath "$IMAGINATION/../..")
DS=$HOME/datastorage

BASE_CKPT=${BASE_CKPT:-$DS/runs/rlinf/20261102-multitask_dit_sweep/ep1/libero_spatial_sft_multitask_dit_ep1/checkpoints/global_step_30000/actor/model_state_dict/full_weights.pt}
MODEL_CFG=${MODEL_CFG:-$REPO/examples/embodiment/config/model/multitask_dit.yaml}
STATES=${STATES:-$DS/datasets/libero_spatial_states}
DEMOS=${DEMOS:-$DS/datasets/libero}
SEED=${SEED:-0}
PARTS=${PARTS:-4}  # imagination processes, part p on GPU p % NGPU
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
TEST_SEEDS=${TEST_SEEDS:-0,1,42}  # test seeds, one rollout per test state each
SFT_STEPS=${SFT_STEPS:-10000}
BASE_EVAL=${BASE_EVAL:-}  # a finished test eval of BASE_CKPT (seed_<s>/ per test seed), empty = run it
MAIN_VENV=${MAIN_VENV:-$REPO/.venv}
OPENSORA_VENV=${OPENSORA_VENV:-$DS/venvs/opensora}
CACHE_DIR=${CACHE_DIR:-$DS/cache/multitask_dit}
export HF_HOME=${HF_HOME:-$DS/cache/huggingface}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$REPO

PY=$MAIN_VENV/bin/python
mkdir -p "$RUN"
cd "$REPO" || exit 1

log() { echo "$(date -u '+%FT%TZ') $*" | tee -a "$RUN/pipeline.log"; }
fail() { log "FAILED: $*"; exit 1; }

# record_settings <name...>: records these variables in <RUN>/protocol.json on the first
# run and refuses a mismatch later.
record_settings() {
  local settings
  settings=$(for name in "$@"; do printf '%s\t%s\n' "$name" "${!name}"; done)
  SETTINGS_TSV="$settings" GIT_HEAD=$(git rev-parse HEAD) GIT_DIFF=$(git diff --stat HEAD | tail -1) \
    $PY - "$RUN/protocol.json" <<'PYTHON' || exit 1
import json, os, sys
from pathlib import Path
path = Path(sys.argv[1])
settings = dict(line.split("\t", 1) for line in os.environ["SETTINGS_TSV"].splitlines())
if path.exists():
    recorded = json.loads(path.read_text())["settings"]
    if recorded != settings:
        names = sorted(recorded.keys() | settings.keys())
        diff = {k: (recorded.get(k), settings.get(k)) for k in names if recorded.get(k) != settings.get(k)}
        sys.exit(f"Expected the settings recorded in {path}, found changes {diff}; use a new run dir.")
else:
    git = {"head": os.environ["GIT_HEAD"], "diff_stat": os.environ["GIT_DIFF"]}
    path.write_text(json.dumps({"settings": settings, "git": git}, indent=2))
PYTHON
}

# stage <name> <cmd...>: runs <cmd> unless <RUN>/<name>.done exists.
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

wait_all() {  # wait_all <pid...>: fails if one of them did
  local pid
  for pid in "$@"; do wait "$pid" || return 1; done
}

link_parts() {  # link_parts <dir>: <dir>/all/episodes links the episodes of <dir>/part_*
  mkdir -p "$1/all/episodes"
  ln -sf "$1"/part_*/episodes/*.npz "$1/all/episodes/"
}

sft_weights() {  # sft_weights <log path> <experiment name>: what train_sft writes
  echo "$1/$2/checkpoints/global_step_$SFT_STEPS/actor/model_state_dict/full_weights.pt"
}

train_sft() {  # train_sft <log path> <experiment name> <seed> <data overrides...>
  local log_path=$1 name=$2 seed=$3
  shift 3
  EMBODIED_PATH=$REPO/examples/sft REPO_PATH=$REPO $PY examples/sft/train_vla_sft.py \
    --config-path "$REPO/examples/sft/config/" --config-name libero_spatial_sft_multitask_dit \
    runner.logger.log_path="$log_path" runner.logger.experiment_name="$name" \
    runner.max_steps="$SFT_STEPS" runner.save_interval="$SFT_STEPS" \
    actor.seed="$seed" actor.micro_batch_size=64 actor.global_batch_size=256 \
    actor.model.model_path="$BASE_CKPT" \
    actor.optim.lr=1.0e-4 actor.optim.lr_warmup_steps=500 \
    actor.optim.total_training_steps="$SFT_STEPS" \
    "$@" data.cache_dir="$CACHE_DIR"
}
