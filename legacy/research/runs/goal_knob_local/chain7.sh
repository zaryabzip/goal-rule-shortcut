#!/bin/bash
set -e
cd "$(dirname "$0")"
while pgrep -f chain6.sh >/dev/null; do sleep 20; done
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
../mlx_venv/bin/python sweep.py exp12_persona_in_giveup_context --vec persona.npz:resp_L20 --layer 20 --pushes 16,32 --system "$MINUS" --rand r3 > exp12.log 2>&1
echo CHAIN7_DONE
