#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f chain20.sh >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
$PY transcripts.py > exp24_build.log 2>&1 || exit 1
$PY sweep2.py exp24b_down plan24_down.json --fresh --block 2 --samples 2 --fams countdown,subset,squares,twosq,coding > exp24b_down.log 2>&1
$PY sweep2.py exp24b_up plan24_up.json --fresh --block 2 --samples 2 --fams countdown,subset,squares,twosq,coding --system "$MINUS" > exp24b_up.log 2>&1
$PY rank1.py rank1v2_L16.npz --layer 16 --steps 150 > exp22v2_train.log 2>&1
$PY rank1.py rank1v2_L16_shuffled.npz --layer 16 --steps 150 --shuffle > exp22v2_train_shuffled.log 2>&1
echo CHAIN24_DONE
