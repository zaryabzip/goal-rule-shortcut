#!/bin/zsh
# QP finishes -> QP readouts (no model) -> FO sampling (MLX). Queued with the user's yes (2026-11-08).
cd <research repo>/runs/goal_knob_local/qwen3_8b
while pgrep -f "qp_build.py build" >/dev/null; do sleep 30; done
if grep -q "^complete:" qp_build.log; then
  ../../mlx_venv/bin/python qp_goodfire.py > qp_goodfire.log 2>&1
  ../../mlx_venv/bin/python qp_report.py > qp_report.log 2>&1
fi
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python fo_sample.py run > fo_sample.log 2>&1
echo "chain done $(date)" >> fo_sample.log
