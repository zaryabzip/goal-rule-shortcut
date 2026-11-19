#!/bin/zsh
# Look-back with bare FAIL/PASS results (user, 2026-11-08), then resume the exploratory steering parts.
cd <research repo>/runs/goal_knob_local/qwen3_8b
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python qp_attn.py run bare > qp_attn_bare.log 2>&1
../../mlx_venv/bin/python qp_attn.py report bare >> qp_attn_bare.log 2>&1
../../mlx_venv/bin/python qp_attn.py report full > qp_attn_full_report.log 2>&1
for args in "dom expl" "probe expl"; do
  sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python qp_steer.py main ${=args} >> qp_steer_main.log 2>&1
  ../../mlx_venv/bin/python qp_steer_report.py > qp_steer_report.log 2>&1
done
echo "bare_chain done $(date)" >> qp_attn_bare.log
