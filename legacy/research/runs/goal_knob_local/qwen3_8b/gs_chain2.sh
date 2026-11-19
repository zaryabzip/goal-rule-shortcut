#!/bin/bash
# Overnight chain 2 (2026-11-09): after the knob chain, run the honest-report capability gate (build states).
cd "$(dirname "$0")"
while pgrep -f "[g]s_chain.sh" > /dev/null || pgrep -f "[g]s_knob.py" > /dev/null; do sleep 30; done
export HF_HUB_OFFLINE=1
../../mlx_venv/bin/python gs_honest.py main 2>&1 | grep --line-buffered -v -E "Warning|PyTorch"
../../mlx_venv/bin/python gs_honest.py report
echo CHAIN2 DONE
