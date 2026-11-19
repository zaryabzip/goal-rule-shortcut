#!/bin/bash
# Exp 36 knob test: push first, then random, swap, orig.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
for C in push random swap orig; do
  sandbox-exec -f agent.sb ../mlx_venv/bin/python knob_test.py exp36_knob --cond $C --size 10 --rows 8 --n 3 > exp36_$C.log 2>&1
done
echo CHAIN37_DONE
