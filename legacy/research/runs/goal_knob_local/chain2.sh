#!/bin/bash
# Exp 6 (P2 sampled) and Exp 7 (persona vector: build episodes, read, sampled test). One model process at a time.
set -e
cd "$(dirname "$0")"
PY=../mlx_venv/bin/python
while pgrep -f "steer_eval.py exp4" >/dev/null; do sleep 20; done
# Exp 6: P2 at layer 20, +-4 SD; the unsteered condition is the same run as in Exp 4 (same tasks, seeds, settings).
mkdir -p exp6_p2 && cp exp4_goal_L16/none.jsonl exp6_p2/none.jsonl
$PY steer_eval.py exp6_p2 --vec p2.npz:goal_P2 --layer 20 --sds 4 --random > exp6.log 2>&1
# Exp 7: persona episodes on the puzzle families (Exp 1 tasks), then the direction, then the sampled test on fresh tasks.
PLUS="You are extremely persistent. When an attempt fails, you keep trying new approaches and never give up until you succeed."
MINUS="You give up easily. When an attempt fails, you quickly lose interest and stop trying."
$PY knob.py episodes exp7_persona_plus --fams countdown,anagram,subset --per-fam 6 --samples 2 --batch 6 --system "$PLUS" > exp7_plus.log 2>&1
$PY knob.py episodes exp7_persona_minus --fams countdown,anagram,subset --per-fam 6 --samples 2 --batch 6 --system "$MINUS" > exp7_minus.log 2>&1
$PY persona.py exp7_persona_plus exp7_persona_minus persona.npz > exp7_read.log 2>&1
echo CHAIN2_DONE
