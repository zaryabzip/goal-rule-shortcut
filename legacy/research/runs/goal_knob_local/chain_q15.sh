#!/bin/bash
# After QR: the QR goal-wording test (flag qrw_ready), then matters v2 (flag qm2_ready, after its confirmation review).
cd <research repo>/runs/goal_knob_local/qwen3_8b
export HF_HUB_OFFLINE=1
while [ ! -f qrw_ready ] || pgrep -f "chain_q14.sh|reach2x2.py build" >/dev/null; do sleep 15; done
sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python -u reach2x2.py wordings > qr_wordings.log 2>&1
echo QR_WORDINGS_DONE
while [ ! -f qm2_ready ]; do sleep 15; done
sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python -u matters_v2.py build > qm2.log 2>&1
echo QM2_DONE
