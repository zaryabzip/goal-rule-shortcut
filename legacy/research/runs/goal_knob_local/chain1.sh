#!/bin/bash
# After Exp 2: read base decision states, build goal_dom, screen candidates. One model process at a time.
set -e
cd "$(dirname "$0")"
PY=../mlx_venv/bin/python
$PY knob.py read exp1_base > read_base.log 2>&1
$PY analyze_contrast.py exp2_goal_contrast.npz goal_dom.npz > exp2_analysis.log 2>&1
for L in 12 16 20 24; do
  $PY directions.py screen exp1_base --vec goal_dom.npz:all_L$L --layer $L --sds 4 --max-states 100 > screen_goal_L$L.log 2>&1
done
$PY directions.py screen exp1_base --vec p2.npz:goal_P2 --layer 20 --sds 4 --max-states 100 > screen_p2.log 2>&1
$PY directions.py screen exp1_base --vec rand.npz:r0 --layer 20 --sds 4 --max-states 100 > screen_rand.log 2>&1
echo CHAIN1_DONE
