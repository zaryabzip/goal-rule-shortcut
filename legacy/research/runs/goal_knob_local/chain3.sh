#!/bin/bash
# Exp 8: dose sweep of goal_dom (all families) at layer 16, after chain 2. One model process at a time.
set -e
cd "$(dirname "$0")"
while pgrep -f chain2.sh >/dev/null; do sleep 20; done
../mlx_venv/bin/python sweep.py exp8_sweep_goal_L16 --vec goal_dom.npz:all_L16 --layer 16 --pushes 7,14,21 > exp8.log 2>&1
echo CHAIN3_DONE
