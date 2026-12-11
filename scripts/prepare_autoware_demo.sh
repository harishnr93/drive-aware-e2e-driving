#!/usr/bin/env bash
# Minimal artefacts for the Autoware runtime-monitor demo (ros2/): benchmark v2, seed 0 only.
#   expert_v2 dataset -> model A (seed 0) -> model B H=4 (seed 0) -> introspection head (seed 0)
# Resumable: finished stages are skipped. Creates .venv on first use.
#
# Usage:  setsid nohup bash scripts/prepare_autoware_demo.sh > experiments/autoware_prep.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p experiments
stage() { echo "=== $(date +%T) $*"; }

if [ ! -x .venv/bin/python ]; then
  stage "0/4 create .venv"
  python3.10 -m venv .venv
  ( unset PYTHONPATH; .venv/bin/pip install --upgrade pip
    .venv/bin/pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126
    .venv/bin/pip install -e ".[dev]" )
fi
source scripts/env.sh

valid_json() { [ -s "$1" ] && python -c 'import json,sys; json.load(open(sys.argv[1]))' "$1" 2>/dev/null; }
run_dir() {
  local d
  for d in $(ls -d experiments/*_"$1" 2>/dev/null | sort -r); do
    valid_json "$d/result.json" && { echo "$d"; return 0; }
  done
  return 1
}
train() {
  local name=$1 config=$2; shift 2
  if run_dir "$name" >/dev/null; then echo "skip $name"; return 0; fi
  rm -rf experiments/*_"$name"
  python scripts/train_bc.py --config "$config" --set "$@" >/dev/null
  run_dir "$name" >/dev/null || { echo "training $name failed" >&2; exit 1; }
}

stage "1/4 collect expert_v2"
python scripts/collect_dataset.py --config configs/data/expert_v2.yaml

stage "2/4 model A v2 seed 0"
train model_a_v2_seed0 configs/training/model_a.yaml seed=0 data_root=data/expert_v2 name=model_a_v2
A="$(run_dir model_a_v2_seed0)/best.pt"

stage "3/4 model B v2 seed 0"
train model_b_h4_v2_seed0 configs/training/model_b.yaml \
  seed=0 data_root=data/expert_v2 encoder_checkpoint="$A" name=model_b_h4_v2

stage "4/4 introspection head v2 seed 0"
if ls experiments/*_introspection_v2/introspection_head_seed0.pt >/dev/null 2>&1; then
  echo "skip introspection"
else
  rm -rf experiments/*_introspection_v2
  python scripts/run_introspection.py --seeds 0 --workers 6 \
    --eval-config configs/evaluation/closed_loop_v2.yaml --suffix _v2
fi
stage "done: $(ls experiments/*_introspection_v2/introspection_head_seed0.pt)"
