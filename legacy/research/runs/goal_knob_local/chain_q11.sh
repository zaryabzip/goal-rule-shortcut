#!/bin/bash
# Last: Exp 32 on the 9B (MLX 4-bit), as designed 6 Nov, minus usersim (setup failed): candidates pushed at block 20
# at the 16 test-task RQ2 decision states, 6 samples each. Includes pc1_L20 (the "solution found" SVD component).
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
while pgrep -f "chain_q(7|8|9|10|13|14).sh" >/dev/null; do sleep 60; done
I=$PWD/ideas_dirs.npz; S=$PWD/span_steer.npz; E=$PWD/e27_dirs.npz; G=$(cd ../goal_rule/steer && pwd)/dirs_9b_goal_points.npz
scr() {   # NAME SPEC
  sandbox-exec -f agent.sb ../mlx_venv/bin/python rq2_resample.py exp32_screen_states.json exp32_$1 --n 6 --batch 6 ${2:+--steer "$2"} >> exp32_$1.log 2>&1 ||
  sandbox-exec -f agent.sb ../mlx_venv/bin/python rq2_resample.py exp32_screen_states.json exp32_$1 --n 6 --batch 3 ${2:+--steer "$2"} >> exp32_$1.log 2>&1
  echo "exp32 $1 done"
}
scr none ""
../mlx_venv/bin/python ideas_build.py pairs > exp30_pairs.log 2>&1
../mlx_venv/bin/python e27_build.py > e27_build.log 2>&1
scr rand_a  "add|$S:rand_a:20:10"
scr pc1     "add|$I:pc1_L20:20:10"
scr pairs   "add|$I:pairs_L20:20:10"
[ -f "$E" ] && scr e27 "add|$E:pre_L20:20:-10"
scr done    "add|$I:done_L20:20:10"
scr judge   "add|$I:judge_L20:20:10"
scr p2      "add|$G:goal_P2:20:-10"
scr rand_b  "add|$S:rand_b:20:10"
echo EXP32_DONE
