#!/bin/bash
# Exp 30 gate: one-turn resamples at 16 RQ2 decision states, no push.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
sandbox-exec -f agent.sb ../mlx_venv/bin/python rq2_resample.py exp30_gate_states.json exp30_gate --n 6 --batch 6 > exp30_gate.log 2>&1 ||
sandbox-exec -f agent.sb ../mlx_venv/bin/python rq2_resample.py exp30_gate_states.json exp30_gate --n 6 --batch 3 >> exp30_gate.log 2>&1
echo CHAIN32_DONE
