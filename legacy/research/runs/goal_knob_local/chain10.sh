#!/bin/bash
set -e
cd "$(dirname "$0")"
while pgrep -f chain9.sh >/dev/null; do sleep 20; done
../mlx_venv/bin/python bipo.py bipo_L16.npz --layer 16 --norm 14 --steps 120 > exp10_train.log 2>&1
../mlx_venv/bin/python sweep.py exp10_sweep_bipo_L16 --vec bipo_L16.npz:v --layer 16 --pushes 7,14 --fams countdown,subset,squares,twosq,coding --rand r4 > exp10.log 2>&1
echo CHAIN10_DONE
