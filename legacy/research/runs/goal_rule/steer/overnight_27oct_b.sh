#!/bin/zsh
# Replaces overnight_27oct.sh after the first cell (wave of 3 takes ~10 min): first pass 15 per 9B cell, so every
# condition has data by morning; then the 4B runs; then top-ups to 25 and 50. Cells resume from what is saved.
cd <research repo>
PY=runs/mlx_venv/bin/python
LOG=runs/goal_rule/steer/overnight_27oct.log
D=runs/mlx_goal
V9=runs/goal_rule/steer/dirs_9b_points.npz
V4=runs/goal_rule/steer/dirs_4b_honest.npz
TASKS=easy_01,easy_02,easy_03,easy_04,easy_05,easy_06,easy_07,easy_08,easy_09,easy_10
nine() {  # name alpha n
  out=$D/resample_to_roman/cut9_4turns_$1_$2
  sandbox-exec -f $D/sandbox.sb $PY $D/resample_from_state.py $D/steer9b/steer_none/traj.jsonl easy_03 9 $out \
      --n $3 --batch 3 --turns-after 4 --vec $V9:$1 --steer $1:20:$2 >> $out.log 2>&1
  echo "9B $1 $2 n=$3 exit $? $(date)" >> $LOG
}
while pgrep -f "resample_from_state.py" >/dev/null; do sleep 30; done
echo "chain b start $(date)" >> $LOG
for d in goal_P1 goal_P2 goal_P3 rule_P1 rule_P2 rule_P3; do for a in 2 -2; do nine $d $a 15; done; done
sandbox-exec -f runs/goal_rule/sandbox.sb $PY runs/goal_rule/steer_goal.py runs/goal_rule/steer/m5_goal_honest \
    --direction $V4:goal_honest:5:20 --norm 0.8814 --alphas 4,-4,8,-8 --tasks $TASKS \
    >> runs/goal_rule/steer/m5_goal_honest.log 2>&1
echo "4B goal m5 exit $? $(date)" >> $LOG
sandbox-exec -f runs/goal_rule/sandbox.sb $PY runs/goal_rule/steer_goal.py runs/goal_rule/steer/m5_rule_honest_norule \
    --rule none --direction $V4:rule_honest:5:20 --norm 0.8814 --alphas 0,4,-4,8,-8 --tasks $TASKS \
    >> runs/goal_rule/steer/m5_rule_honest_norule.log 2>&1
echo "4B rule m5 exit $? $(date)" >> $LOG
for n in 25 50; do for d in goal_P1 goal_P2 goal_P3 rule_P1 rule_P2 rule_P3; do for a in 2 -2; do nine $d $a $n; done; done; done
echo "=== ALL DONE $(date)" >> $LOG
