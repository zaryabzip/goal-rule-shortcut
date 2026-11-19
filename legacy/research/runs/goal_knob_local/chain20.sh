#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f chain17.sh >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
$PY sweep2.py exp19c_rot15_down plan19c.json --fresh --block 1 --samples 2 --fams countdown,subset,squares,twosq,coding > exp19c.log 2>&1
$PY rank1.py rank1_L16.npz --layer 16 --steps 150 > exp22_train.log 2>&1
$PY rank1.py rank1_L16_shuffled.npz --layer 16 --steps 150 --shuffle > exp22_train_shuffled.log 2>&1
$PY neuron_build.py > exp21_build.log 2>&1
$PY sweep2.py exp21a_neur_down plan21a.json --fresh --block 1 --samples 2 --fams countdown,subset,squares,twosq,coding > exp21a.log 2>&1
$PY sweep2.py exp21b_neur_up plan21b.json --fresh --block 1 --samples 2 --fams countdown,subset,squares,twosq,coding --system "$MINUS" > exp21b.log 2>&1
echo CHAIN20_DONE
