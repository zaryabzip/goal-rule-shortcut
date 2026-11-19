#!/bin/bash
# After QG2 and after reach2x2.py is fixed (flag file qr_ready): QR build. Then Exp 32 (chain_q11 waits for this script).
cd <research repo>/runs/goal_knob_local/qwen3_8b
export HF_HUB_OFFLINE=1
while [ ! -f qr_ready ] || pgrep -f "chain_q13.sh|patch_recompute.py|presence_check.py" >/dev/null; do sleep 15; done
sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python -u reach2x2.py build > qr.log 2>&1
echo QR_DONE
