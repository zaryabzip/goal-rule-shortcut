#!/bin/bash
# Overnight chain (2026-11-09): wait for gs_invert_gen, then train and evaluate the knob at block 24.
cd "$(dirname "$0")"
while pgrep -f "[g]s_invert_gen.py" > /dev/null; do sleep 30; done
export HF_HUB_OFFLINE=1
../../mlx_venv/bin/python gs_knob.py train 24 2>&1 | grep -v -E "Warning|PyTorch"
../../mlx_venv/bin/python gs_knob.py eval 24 2>&1 | grep -v -E "Warning|PyTorch"
../../mlx_venv/bin/python gs_knob.py report 24
echo CHAIN DONE
