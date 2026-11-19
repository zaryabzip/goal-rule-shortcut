#!/bin/bash
# After the overnight queue (chain_q7): QS, search the goal subspace by effect.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
while pgrep -f "chain_q7.sh" >/dev/null; do sleep 60; done
sandbox-exec -f agent.sb ../mlx_venv/bin/python qwen3_8b/knob_pcs.py > qwen3_8b/qs.log 2>&1
echo QS_DONE
