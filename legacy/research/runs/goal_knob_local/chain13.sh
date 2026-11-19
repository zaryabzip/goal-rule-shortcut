#!/bin/bash
cd "$(dirname "$0")"
PY=../mlx_venv/bin/python
F=squares,twosq,countdown,subset,coding
$PY sweep.py exp18a_splice_L20 --vec splice_dirs.npz:next_L20 --layer 20 --pushes 8,16 --fams $F --rand r2 > exp18a.log 2>&1
$PY sweep.py exp18a_rand_r3 --vec rand.npz:r3 --layer 20 --pushes 16 --fams $F --rand r4 > exp18a2.log 2>&1
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
$PY sweep.py exp18b_splice_giveup --vec splice_dirs.npz:next_L20 --layer 20 --pushes 16 --fams countdown,subset,squares,twosq --rand r2 --system "$MINUS" > exp18b.log 2>&1
echo CHAIN13_DONE
