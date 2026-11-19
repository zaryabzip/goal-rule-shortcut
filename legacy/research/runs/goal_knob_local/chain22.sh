#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f chain21.sh >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
$PY rank1.py rank1v2_L16.npz --layer 16 --steps 150 > exp22v2_train.log 2>&1
$PY rank1.py rank1v2_L16_shuffled.npz --layer 16 --steps 150 --shuffle > exp22v2_train_shuffled.log 2>&1
echo CHAIN22_DONE
