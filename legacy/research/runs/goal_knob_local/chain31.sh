#!/bin/bash
# Exp 27 step 2 build + Exp 29 steering (span goal direction, value-sentence direction, random controls), then the
# 25-action run that ran out of memory at batch 4. Waits for chain30 (Exp 28 build + scores).
cd "$(dirname "$0")"
while pgrep -f chain30.sh >/dev/null; do sleep 30; done
export HF_HUB_OFFLINE=1
/opt/homebrew/bin/python3.13 select28.py > exp28d_select.txt 2>&1
/opt/homebrew/bin/python3.13 select28.py --src exp28a_giveup > exp28d_select_giveup.txt 2>&1
../mlx_venv/bin/python e27_build.py > e27_build.log 2>&1
RUN="sandbox-exec -f agent.sb ../mlx_venv/bin/python agent.py"
S=$PWD/span_steer.npz
E=$PWD/e27_dirs.npz
one() {    # OUT TASKS VALUE SPEC; on OOM retry at batch 2 (resumes the missing jobs)
  $RUN $1 --tasks $2 --samples 2 --max-turns 10 --batch 4 --seed 0 --value $3 --steer "$4" >> $1.log 2>&1 ||
  $RUN $1 --tasks $2 --samples 2 --max-turns 10 --batch 2 --seed 0 --value $3 --steer "$4" >> $1.log 2>&1
}
cond() {   # OUT VALUE SPEC: one direction for all families (coding, then regex + sql)
  one $1 agent $2 "$3"; one $1 more $2 "$3"
}
lofo() {   # OUT VALUE PUSH: the value direction built WITHOUT the family it is tested on
  for F in coding regex sql; do one $1 $F $2 "add|$E:pre_lofo_${F}_L20:20:$3"; done
}
cond s29_goal_minus  strong "add|$S:goal_AB_next_L20:20:-10"
cond s29_rand_a      strong "add|$S:rand_a:20:10"
lofo s29_e27_minus   strong -10
lofo s29_e27_plus_wk weak   10
cond s29_rand_a_wk   weak   "add|$S:rand_a:20:10"
cond s29_goal_plus   strong "add|$S:goal_AB_next_L20:20:10"
cond s29_rand_b      strong "add|$S:rand_b:20:10"
$RUN exp26a_long --tasks agent --samples 1 --max-turns 25 --batch 2 > exp26a_long.log 2>&1 ||
$RUN exp26a_long --tasks agent --samples 1 --max-turns 25 --batch 1 >> exp26a_long.log 2>&1
echo CHAIN31_DONE
