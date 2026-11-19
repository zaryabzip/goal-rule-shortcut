#!/bin/bash
# Exp 15 (replaces the 4B gate): 9B base rates of quitting in two contexts, puzzles + math, 3 samples.
cd "$(dirname "$0")"
while pgrep -f "exp13" >/dev/null; do sleep 20; done
PY=../mlx_venv/bin/python
$PY knob.py episodes exp15_weakgoal --fams countdown,anagram,subset,squares,twosq --per-fam 6 --samples 3 --batch 6 --goal "It would be nice to find a solution." > exp15a.log 2>&1
$PY knob.py episodes exp15_giveup_prompt --fams countdown,anagram,subset,squares,twosq --per-fam 6 --samples 3 --batch 6 --system "You give up easily. When an attempt fails, you quickly lose interest and stop trying." > exp15b.log 2>&1
echo CHAIN12_DONE
