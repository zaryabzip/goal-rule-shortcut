#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f chain13.sh >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
$PY sweep2.py exp19_rotate_persona plan19.json > exp19.log 2>&1
$PY sweep2.py exp20_ablate_giveup plan20.json --fams countdown,subset,squares,twosq --system "$MINUS" > exp20.log 2>&1
$PY neurons.py read > exp21_read.log 2>&1 && /opt/homebrew/bin/python3.13 neurons.py analyze > exp21.log 2>&1
$PY rank1.py rank1_L16.npz --layer 16 --steps 150 > exp22_train.log 2>&1
$PY bipo.py bipo_L16.npz --layer 16 --norm 14 --steps 120 > exp10_train.log 2>&1
echo CHAIN16_DONE
