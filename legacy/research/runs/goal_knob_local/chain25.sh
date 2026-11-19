#!/bin/bash
# Exp 23a: 4B base rates (task-only and "gives up easily"), then read decision states for the SAE analysis.
cd "$(dirname "$0")"
while pgrep -f chain24.sh >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
KNOB_MODEL=4b $PY knob.py episodes exp23_4b_plain --fams countdown,subset,squares,twosq,coding --per-fam 6 --samples 2 --batch 4 --fresh > exp23a_plain.log 2>&1
KNOB_MODEL=4b $PY knob.py episodes exp23_4b_giveup --fams countdown,subset,squares,twosq --per-fam 6 --samples 3 --batch 4 --fresh --system "$MINUS" > exp23a_giveup.log 2>&1
KNOB_MODEL=4b $PY knob.py read exp23_4b_plain > exp23_read_plain.log 2>&1
KNOB_MODEL=4b $PY knob.py read exp23_4b_giveup > exp23_read_giveup.log 2>&1
echo CHAIN23_DONE
