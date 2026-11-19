#!/bin/zsh
# Goodfire replication step 1 (user yes, 2026-11-08), then resume the exploratory QP steering parts.
cd <research repo>/runs/goal_knob_local/qwen3_8b
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python gf_repro.py run > gf_repro.log 2>&1
../../mlx_venv/bin/python gf_repro.py report > gf_report.log 2>&1
for args in "dom expl" "probe expl"; do
  sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python qp_steer.py main ${=args} >> qp_steer_main.log 2>&1
  ../../mlx_venv/bin/python qp_steer_report.py > qp_steer_report.log 2>&1
done
echo "gf_chain done $(date)" >> gf_report.log
