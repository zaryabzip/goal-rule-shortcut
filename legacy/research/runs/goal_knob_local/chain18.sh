#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f chain17.sh >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
$PY rank1.py rank1_L16.npz --layer 16 --steps 150 > exp22_train.log 2>&1
$PY rank1.py rank1_L16_shuffled.npz --layer 16 --steps 150 --shuffle > exp22_train_shuffled.log 2>&1
echo CHAIN18_DONE
