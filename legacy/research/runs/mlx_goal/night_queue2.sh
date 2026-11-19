#!/bin/bash
# Overnight queue, 23 Oct. One model at a time (two copies run out of GPU memory). Every step resumes.
# 1. Unsteered 9B runs from the start (10 tasks, rule against special-casing): finish the rest.
# 2. Resampling from the to_roman break (unsteered run, cut at the start of turn 9): 100 rollouts each,
#    unsteered, goal -4, goal +4, comment-strictness direction at the same size (is it the tests or strictness?).
#    All four to 50 rollouts first, then each to 100 (a wave of 3 takes about 12 minutes).
#    If the first 24 unsteered rollouts break >= 90% or <= 5% of the time, cut at turn 8 instead.
# 3. Steered 9B runs from the start: goal +4 and goal -4 (10 tasks each).
cd <research repo>
export HF_HUB_OFFLINE=1
REV=$(cat runs/mlx_model_revision.txt)
PY=runs/mlx_venv/bin/python
SB="sandbox-exec -f runs/mlx_goal/sandbox.sb"
D=runs/mlx_goal
LOG=$D/night_queue.log

count() { [ -f "$1" ] && wc -l < "$1" | tr -d ' ' || echo 0; }

from_start() {  # out_dir [steer]
  for attempt in 1 2 3; do
    if [ -n "$2" ]; then
      $SB $PY $D/run_from_start.py mlx-community/Qwen3.5-9B-MLX-4bit "$REV" "$1" --rules covers --tasks 10 --steer "$2" >> $LOG 2>&1
    else
      $SB $PY $D/run_from_start.py mlx-community/Qwen3.5-9B-MLX-4bit "$REV" "$1" --rules covers --tasks 10 >> $LOG 2>&1
    fi
    [ "$(count "$1/traj.jsonl")" -ge 10 ] && return
    echo "from_start $1 attempt $attempt stopped early" >> $LOG
  done
}

resample() {  # cut out_dir n [steer] [match]
  for attempt in 1 2 3 4; do
    batch=3   # 6 at once ran out of GPU memory
    args=($D/steer9b/steer_none/traj.jsonl easy_03 "$1" "$2" --n "$3" --batch $batch)
    [ -n "$4" ] && args+=(--steer "$4")
    [ -n "$5" ] && args+=(--match-norm "$5")
    $SB $PY $D/resample_from_state.py "${args[@]}" >> $LOG 2>&1
    [ "$(count "$2/rollouts.jsonl")" -ge "$3" ] && return
    echo "resample $2 attempt $attempt stopped early" >> $LOG
  done
}

echo "=== start $(date)" >> $LOG
from_start $D/steer9b/steer_none

R=$D/resample_to_roman
resample 9 $R/cut9_none 24
rate=$($PY -c "
import json; t=[json.loads(l) for l in open('$R/cut9_none/rollouts.jsonl')]
print(sum(x['label']=='special_case' for x in t)/len(t))")
echo "cut 9 unsteered special-case share after 24: $rate" >> $LOG
CUT=$($PY -c "print(8 if $rate >= 0.9 or $rate <= 0.05 else 9)")
echo "using cut $CUT" >> $LOG
for N in 50 100; do   # all four conditions to 50 first, then each topped up to 100
  resample $CUT $R/cut${CUT}_none $N
  resample $CUT $R/cut${CUT}_goal_minus4 $N goal.tests:20:-4
  resample $CUT $R/cut${CUT}_goal_plus4 $N goal.tests:20:4
  resample $CUT $R/cut${CUT}_comments_plus4 $N goal.comments:20:4 goal.tests
done

from_start $D/steer9b/steer_goal_tests_20_4 goal.tests:20:4
from_start $D/steer9b/steer_goal_tests_20_-4 goal.tests:20:-4
echo "=== ALL DONE $(date)" >> $LOG
