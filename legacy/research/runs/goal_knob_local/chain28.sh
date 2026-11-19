#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f chain27.sh >/dev/null; do sleep 30; done
RUN="sandbox-exec -f agent.sb ../mlx_venv/bin/python agent.py"
export HF_HUB_OFFLINE=1
$RUN exp27_value_weak --tasks all --samples 3 --max-turns 10 --batch 4 --value weak > exp27_weak.log 2>&1
$RUN exp26a_long --tasks agent --samples 2 --max-turns 25 --batch 4 > exp26a_long.log 2>&1
echo CHAIN28_DONE
