#!/bin/bash
# Exp 36, reordered: after the push condition, orig first (is the long thinking the push?), then swap, random.
cd "$(dirname "$0")"
while pgrep -f "knob_test.py exp36_knob --cond pus[h]" >/dev/null; do sleep 30; done
export HF_HUB_OFFLINE=1
for C in orig swap random; do
  sandbox-exec -f agent.sb ../mlx_venv/bin/python knob_test.py exp36_knob --cond $C --size 10 --rows 8 --n 3 > exp36_$C.log 2>&1
done
echo CHAIN38_DONE
