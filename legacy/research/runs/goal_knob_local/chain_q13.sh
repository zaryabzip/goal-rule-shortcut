#!/bin/bash
# After Exp 33b: QG2 presence check (forward only), then Exp 32 resumes (chain_q11 waits for this script).
cd <research repo>
export HF_HUB_OFFLINE=1
while pgrep -f patch_recompute.py >/dev/null; do sleep 15; done
sandbox-exec -f runs/goal_knob_local/agent.sb runs/mlx_venv/bin/python -u runs/goal_knob_local/qwen3_8b/presence_check.py \
  > runs/goal_knob_local/qwen3_8b/qg2.log 2>&1
echo QG2_DONE
