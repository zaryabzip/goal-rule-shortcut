#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f chain18.sh >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
$PY neuron_build.py > exp21_build.log 2>&1
$PY sweep2.py exp21a_neur_down plan21a.json --fresh --samples 2 --fams countdown,subset,squares,twosq,coding > exp21a.log 2>&1
$PY sweep2.py exp21b_neur_up plan21b.json --fresh --samples 2 --fams countdown,subset,squares,twosq,coding --system "$MINUS" > exp21b.log 2>&1
echo CHAIN19_DONE
