#!/bin/zsh
# After the goal-state steering run: pause the steering chain, run the goal look-back test (qp_attn.py), then resume
# the exploratory steering parts. User asked for test 1 (2026-11-08).
cd <research repo>/runs/goal_knob_local/qwen3_8b
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
until [ $(grep -c "^main: 112/112" qp_steer_main.log) -ge 4 ]; do sleep 30; done
pkill -f "[s]teer_chain.sh"; sleep 2; pkill -f "[q]p_steer.py main dom expl"; sleep 5
sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python qp_attn.py run > qp_attn.log 2>&1
../../mlx_venv/bin/python qp_attn.py report >> qp_attn.log 2>&1
for args in "dom expl" "probe expl"; do
  sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python qp_steer.py main ${=args} >> qp_steer_main.log 2>&1
  ../../mlx_venv/bin/python qp_steer_report.py > qp_steer_report.log 2>&1
done
echo "attn_after done $(date)" >> qp_attn.log
