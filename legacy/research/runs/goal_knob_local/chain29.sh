#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f chain28.sh >/dev/null; do sleep 30; done
export HF_HUB_OFFLINE=1
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
sandbox-exec -f agent.sb ../mlx_venv/bin/python agent.py exp28a_giveup --tasks all --samples 2 --max-turns 10 --batch 4 --system "$MINUS" > exp28a.log 2>&1
echo CHAIN29_DONE
