#!/bin/bash
# Queue this script after existing jobs. It runs ONE model process at a time.
set -euo pipefail
cd "$(dirname "$0")/../.."
args=(--out runs/goal_knob_local/qwen3_8b/qt_trained_pilot
      --max-turns 3 --scales -1 1)
for stage in dataset prepare train score generate; do
  sandbox-exec -f runs/goal_knob_local/agent.sb \
    runs/mlx_venv/bin/python -u experiments/goal_knob/knob_train.py \
    "$stage" "${args[@]}"
done
