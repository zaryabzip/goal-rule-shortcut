#!/bin/bash
# After QS (chain_q8): QM, do MLPs carry the goal into the choice?
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
while pgrep -f "chain_q8.sh" >/dev/null || pgrep -f "chain_q7.sh" >/dev/null; do sleep 60; done
sandbox-exec -f agent.sb ../mlx_venv/bin/python qwen3_8b/knob_mlp.py > qwen3_8b/qm.log 2>&1
echo QM_DONE
