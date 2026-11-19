#!/bin/bash
# Exp 15: gate 0 on Qwen3.5-4B (same setup and tasks as Exp 1), then Exp 10 (trained vector on the 9B).
cd "$(dirname "$0")"
while pgrep -f chain9.sh >/dev/null; do sleep 20; done
KNOB_MODEL=4b ../mlx_venv/bin/python knob.py episodes exp15_base_4b --per-fam 6 --samples 2 --batch 4 > exp15.log 2>&1
../mlx_venv/bin/python bipo.py bipo_L16.npz --layer 16 --norm 14 --steps 120 > exp10_train.log 2>&1 && \
../mlx_venv/bin/python sweep.py exp10_sweep_bipo_L16 --vec bipo_L16.npz:v --layer 16 --pushes 7,14 --fams countdown,subset,squares,twosq,coding --rand r4 > exp10.log 2>&1
echo CHAIN11_DONE
