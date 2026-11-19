#!/bin/bash
# After QM2: QN, MLPs and MLP neurons (flag mlp_ready after its review).
cd <research repo>/runs/goal_knob_local/qwen3_8b
export HF_HUB_OFFLINE=1
while [ ! -f mlp_ready ] || pgrep -f "chain_q15.sh|matters_v2.py build|reach2x2.py" >/dev/null; do sleep 15; done
sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python -u mlp_v2.py build > qn.log 2>&1
echo QN_DONE
