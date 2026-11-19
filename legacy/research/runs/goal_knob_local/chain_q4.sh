#!/bin/bash
# After the Q2 reverse test: single key/value heads in L25-27.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
while pgrep -f "chain_q3.sh" >/dev/null || pgrep -f "knob_q2.py loo" >/dev/null; do sleep 30; done
sandbox-exec -f agent.sb ../mlx_venv/bin/python qwen3_8b/knob_q2.py heads 25,26,27 > qwen3_8b/q2_heads.log 2>&1
echo Q2_HEADS_DONE
