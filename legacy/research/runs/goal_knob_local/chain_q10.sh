#!/bin/bash
# After every other overnight job: Phase A only (forward-only preparation of the trained-vector pilot). No training.
cd <research repo>
export HF_HUB_OFFLINE=1
while pgrep -f "chain_q[789].sh" >/dev/null; do sleep 60; done
sandbox-exec -f runs/goal_knob_local/agent.sb \
  runs/mlx_venv/bin/python -u experiments/goal_knob/knob_train.py prepare \
  --out runs/goal_knob_local/qwen3_8b/qt_trained_pilot \
  --max-turns 3 --scales -1 1 > runs/goal_knob_local/qwen3_8b/qt_prepare.log 2>&1
echo PREPARE_DONE
