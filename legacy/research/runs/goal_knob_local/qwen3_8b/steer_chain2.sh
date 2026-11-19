#!/bin/zsh
# After the QP difference-of-means steering: the same main run with the trained probe direction (user, 2026-11-08).
cd <research repo>/runs/goal_knob_local/qwen3_8b
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
while pgrep -f steer_chain.sh >/dev/null; do sleep 30; done
while pgrep -f qp_probe.py >/dev/null; do sleep 30; done
if [ -f qp_steer/dose_pick.json ] && [ -f qp/probe_directions.npz ]; then
  sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python qp_steer.py main probe > qp_steer_probe.log 2>&1
fi
echo "steer chain2 done $(date)" >> qp_steer_probe.log
