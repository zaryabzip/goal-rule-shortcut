#!/bin/bash
cd "$(dirname "$0")"
PY=../mlx_venv/bin/python
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
$PY neurons.py read > exp21_read.log 2>&1 && /opt/homebrew/bin/python3.13 neurons.py analyze > exp21.log 2>&1
$PY sweep2.py exp19a_rot_down plan19a.json --fresh --samples 2 --fams countdown,subset,squares,twosq,coding > exp19a.log 2>&1
$PY sweep2.py exp19b_rot_up plan19b.json --fresh --samples 2 --fams countdown,subset,squares,twosq,coding --system "$MINUS" > exp19b.log 2>&1
echo CHAIN17_DONE
