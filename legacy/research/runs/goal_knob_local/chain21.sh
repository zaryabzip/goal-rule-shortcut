#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f chain20.sh >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
$PY sweep2.py exp19d_rot22_down plan19d_down.json --fresh --block 2 --samples 2 --fams countdown,subset,squares,twosq,coding > exp19d_down.log 2>&1
$PY sweep2.py exp19d_rot22_up plan19d_up.json --fresh --block 2 --samples 2 --fams countdown,subset,squares,twosq,coding --system "$MINUS" > exp19d_up.log 2>&1
echo CHAIN21_DONE
