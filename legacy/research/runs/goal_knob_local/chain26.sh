#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f chain20.sh >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
P3=/opt/homebrew/bin/python3.13
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
F=countdown,subset,squares,twosq,coding
$PY resample.py > exp25a.log 2>&1
$P3 resample_analysis.py > exp25b.log 2>&1
if $P3 make_plan25.py > exp25_plan.log 2>&1; then
  $PY sweep2.py exp25c_down plan25_down.json --fresh --block 2 --samples 2 --fams $F > exp25c_down.log 2>&1
  $PY sweep2.py exp25c_up plan25_up.json --fresh --block 2 --samples 2 --fams $F --system "$MINUS" > exp25c_up.log 2>&1
fi
$PY transcripts.py > exp24_build.log 2>&1
$PY sweep2.py exp24b_down plan24_down.json --fresh --block 2 --samples 2 --fams $F > exp24b_down.log 2>&1
$PY sweep2.py exp24b_up plan24_up.json --fresh --block 2 --samples 2 --fams $F --system "$MINUS" > exp24b_up.log 2>&1
$PY rank1.py rank1v2_L16.npz --layer 16 --steps 150 > exp22v2_train.log 2>&1
$PY rank1.py rank1v2_L16_shuffled.npz --layer 16 --steps 150 --shuffle > exp22v2_train_shuffled.log 2>&1
KNOB_MODEL=4b $PY knob.py episodes exp23_4b_plain --fams $F --per-fam 6 --samples 2 --batch 4 --fresh > exp23a_plain.log 2>&1
KNOB_MODEL=4b $PY knob.py episodes exp23_4b_giveup --fams countdown,subset,squares,twosq --per-fam 6 --samples 3 --batch 4 --fresh --system "$MINUS" > exp23a_giveup.log 2>&1
KNOB_MODEL=4b $PY knob.py read exp23_4b_plain > exp23_read_plain.log 2>&1
KNOB_MODEL=4b $PY knob.py read exp23_4b_giveup > exp23_read_giveup.log 2>&1
echo CHAIN26_DONE
