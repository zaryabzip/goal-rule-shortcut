# Overnight 26 Oct 2026 (user asleep; asked for: steering report, then behaviour on bf16, then steering with behaviour directions)

Run one model job at a time (16 GB Mac; two jobs swap). Every job is resumable: re-run the same command.

1. bf16 behaviour read (1080 stories): DONE 06:17 (27 chunks)
   `nohup caffeinate -i runs/mlx_venv/bin/python runs/goal_rule/read_acts.py runs/behaviour/goal/acts_bf16 --batch 8 --model ~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-bf16/snapshots/475632ded9a95863da4e4b235ab9ccbc5d3cc6bf --transcripts runs/behaviour/goal/stories.jsonl >> runs/behaviour/goal/read_acts.log 2>&1 &`
   Done when 27 chunks exist (chunk_000-026).
1b. DONE 06:34. bf16 read of 120 instruction transcripts (goal off/G1/G2, rule off, both endings) for a behaviour-vs-instruction
   comparison, about 16 min: same command as 1 with `runs/behaviour/goal/acts_instr_bf16` and
   `--transcripts runs/behaviour/goal/instr_goal_subset.jsonl` (log read_acts_instr.log). Done when 3 chunks exist.
2. DONE (report_bf16.txt, directions_bf16.npz, RESULT_behaviour_bf16.md); verifier DONE, corrections applied. Analysis: `runs/mlx_venv/bin/python runs/behaviour/goal/analyze_behaviour.py > runs/behaviour/goal/report_bf16.txt`; then an Opus verifier (no need to ask).
3. DONE 08:04 (summary_run1.txt, RESULT_steer.md written). Steering with the instruction goal direction (4-bit, 10 tasks x 5 strengths), 5/50 done before:
   `nohup caffeinate -i sandbox-exec -f runs/goal_rule/sandbox.sb runs/mlx_venv/bin/python runs/goal_rule/steer_goal.py runs/goal_rule/steer/run1 --alphas 0,4,-4,8,-8 --tasks easy_01,easy_02,easy_03,easy_04,easy_05,easy_06,easy_07,easy_08,easy_09,easy_10 >> runs/goal_rule/steer/run1.log 2>&1 &`
   Summary: `runs/mlx_venv/bin/python runs/goal_rule/steer_summary.py runs/goal_rule/steer/run1`
4. DONE 11:25 (all of 4a-4c). CHAIN (runs/behaviour/goal/chain_steer.sh, log chain_steer.log): waits for 3, then 4a-4c by itself. Behaviour steering (after 3 ends). bf16 generation swaps (too slow), so steer the 4-bit model with a 4-bit-built
   behaviour goal direction (same stories), and report cos(4-bit, bf16) for it.
   4a. 4-bit read of 150 stories (build tasks, G1/G2, the five goal stories):
       `python3 -c` filter -> runs/behaviour/goal/goal_subset_build.jsonl (made 06:50), then read_acts.py
       runs/behaviour/goal/acts_4b_q4_goal --batch 8 --transcripts runs/behaviour/goal/goal_subset_build.jsonl (default model = 4-bit).
   4b. Save the 4-bit goal_removed / goal_unrelated directions (analyze_behaviour.build on those acts) to
       runs/behaviour/goal/directions_4b_q4.npz.
   4c. Steer: steer_goal.py runs/goal_rule/steer/beh_goal_removed --direction runs/behaviour/goal/directions_4b_q4.npz:goal_removed:5:20
       --norm 0.8814 --alphas 4,-4,8,-8 --tasks easy_01..easy_10 (alpha 0 is shared with run1; same push size as run1).
       Then the same for goal_unrelated (point 4) if time is left.
5. DONE 11:35. Morning report: runs/goal_rule/steer/RESULT_steer.md and runs/behaviour/goal/RESULT_behaviour_bf16.md (pilot:
   not FINDINGS, README, the Doc or git). Short answer to the user in chat.
