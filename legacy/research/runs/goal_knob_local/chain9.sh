#!/bin/bash
set -e
cd "$(dirname "$0")"
while pgrep -f chain8.sh >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
$PY sweep.py exp13_persona_math_coding --vec persona.npz:resp_L20 --layer 20 --pushes 32 --fams squares,twosq,coding --samples 2 --rand r2 > exp13.log 2>&1
$PY sweep.py exp13b_rand_r4 --vec rand.npz:r4 --layer 20 --pushes 32 --fams squares,twosq,coding --samples 2 --rand r3 > exp13b.log 2>&1
echo CHAIN9_DONE
