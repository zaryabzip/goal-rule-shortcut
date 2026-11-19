#!/bin/bash
set -e
cd "$(dirname "$0")"
while pgrep -f chain3.sh >/dev/null; do sleep 20; done
../mlx_venv/bin/python sweep.py exp9_sweep_persona_L20 --vec persona.npz:resp_L20 --layer 20 --pushes 16,32 > exp9.log 2>&1
echo CHAIN4_DONE
