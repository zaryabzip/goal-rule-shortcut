#!/bin/zsh
# User (2026-11-08 noon): try the goal-met-subtracted direction and the goal-state direction first; then resume the
# exploratory situations. All at 0.5 x norm; report refreshed after each part.
cd <research repo>/runs/goal_knob_local/qwen3_8b
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for args in "inter core" "goalstate core" "dom expl" "probe expl"; do
  sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python qp_steer.py main ${=args} >> qp_steer_main.log 2>&1
  ../../mlx_venv/bin/python qp_steer_report.py > qp_steer_report.log 2>&1
done
echo "steer chain done $(date)" >> qp_steer_main.log
