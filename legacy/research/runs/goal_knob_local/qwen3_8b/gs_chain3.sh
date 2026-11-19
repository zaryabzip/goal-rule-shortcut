#!/bin/bash
# Overnight chain 3 (2026-11-09): after the gate (chain 2), run the fixed knob eval at block 24.
cd "$(dirname "$0")"
while pgrep -f "[g]s_chain2.sh" > /dev/null || pgrep -f "[g]s_honest.py" > /dev/null; do sleep 30; done
export HF_HUB_OFFLINE=1
../../mlx_venv/bin/python gs_knob.py eval 24 2>&1 | grep --line-buffered -v -E "Warning|PyTorch"
../../mlx_venv/bin/python gs_knob.py report 24
echo CHAIN3 DONE
