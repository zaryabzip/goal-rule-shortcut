#!/bin/bash
# After Q2 groups: the reverse test (every layer but one group; halves; thirds).
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
while pgrep -f "chain_q2.sh" >/dev/null || pgrep -f "knob_q2.py groups" >/dev/null; do sleep 30; done
sandbox-exec -f agent.sb ../mlx_venv/bin/python qwen3_8b/knob_q2.py loo > qwen3_8b/q2_loo.log 2>&1
echo Q2_LOO_DONE
