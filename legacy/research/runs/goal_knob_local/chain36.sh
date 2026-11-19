#!/bin/bash
# Exp 35 traces (goal signal + look-back) after chain35.
cd "$(dirname "$0")"
while pgrep -f "chain3[5].sh" >/dev/null; do sleep 30; done
export HF_HUB_OFFLINE=1
../mlx_venv/bin/python goal_trace.py exp35_trace --per 6 > exp35_trace.log 2>&1
echo CHAIN36_DONE
