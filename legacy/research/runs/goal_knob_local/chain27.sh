#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f "agent.py exp26a_pilot" >/dev/null; do sleep 30; done
HF_HUB_OFFLINE=1 sandbox-exec -f agent.sb ../mlx_venv/bin/python agent.py exp26a_more --tasks more --samples 3 --max-turns 10 --batch 4 > exp26a_more.log 2>&1
echo CHAIN27_DONE
