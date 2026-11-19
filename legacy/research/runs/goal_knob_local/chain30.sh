#!/bin/bash
# Exp 28: candidate build (transcripts + honest control), then token scores of the agent runs.
cd "$(dirname "$0")"
while pgrep -f chain29.sh >/dev/null; do sleep 30; done
PY=../mlx_venv/bin/python
$PY transcripts.py > exp24_build.log 2>&1
DIRS=$(for d in exp28a_giveup exp27_value_weak exp26a_long exp26a_pilot exp26a_more; do [ -f $d/episodes.jsonl ] && echo $d; done)
$PY score.py exp28_scores.jsonl $DIRS > exp28c.log 2>&1
echo CHAIN30_DONE
