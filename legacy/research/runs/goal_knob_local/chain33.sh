#!/bin/bash
# Exp 31 builds (ideas 2, 3, 1), after the Exp 30 gate.
cd "$(dirname "$0")"
while pgrep -f "chain3[2].sh" >/dev/null; do sleep 30; done
export HF_HUB_OFFLINE=1
../mlx_venv/bin/python ideas_build.py done > exp31_done.log 2>&1
../mlx_venv/bin/python ideas_build.py judge > exp31_judge.log 2>&1
sandbox-exec -f agent.sb ../mlx_venv/bin/python ideas_build.py usersim > exp31_usersim.log 2>&1
echo CHAIN33_DONE
