#!/bin/bash
# After the Q1 dose sweep: Q2 key/value patching, stage 1 (all layers + 12 groups of 3 layers).
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
while pgrep -f "knob_q1.py dose" >/dev/null; do sleep 30; done
sandbox-exec -f agent.sb ../mlx_venv/bin/python qwen3_8b/knob_q2.py groups > qwen3_8b/q2_groups.log 2>&1
echo Q2_GROUPS_DONE
