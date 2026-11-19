#!/bin/zsh
# Overnight chain (26 Oct): wait for run1, then 4a read, 4b directions, 4c steering. One model job at a time.
cd <research repo>
PY=runs/mlx_venv/bin/python
TASKS=easy_01,easy_02,easy_03,easy_04,easy_05,easy_06,easy_07,easy_08,easy_09,easy_10
while pgrep -f "steer_goal.py runs/goal_rule/steer/run1" >/dev/null; do sleep 30; done
echo "run1 ended $(date)"
$PY runs/goal_rule/read_acts.py runs/behaviour/goal/acts_4b_q4_goal --batch 8 \
    --transcripts runs/behaviour/goal/goal_subset_build.jsonl > runs/behaviour/goal/read_acts_4b_goal.log 2>&1 || exit 1
echo "4a done $(date)"
$PY runs/behaviour/goal/save_dirs_4b.py > runs/behaviour/goal/report_dirs_4b.txt 2>&1 || exit 1
echo "4b done $(date)"
for name pt in goal_removed 5 goal_unrelated 4; do
  sandbox-exec -f runs/goal_rule/sandbox.sb $PY runs/goal_rule/steer_goal.py runs/goal_rule/steer/beh_$name \
      --direction runs/behaviour/goal/directions_4b_q4.npz:$name:$pt:20 --norm 0.8814 --alphas 4,-4,8,-8 \
      --tasks $TASKS >> runs/goal_rule/steer/beh_$name.log 2>&1
  echo "4c $name done $(date)"
done
