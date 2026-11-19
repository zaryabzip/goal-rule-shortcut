# Overnight 27 Oct: steering with P1/P2/P3 and honest-ending directions

User asleep; said "go run it, report". Chain: `runs/goal_rule/steer/overnight_27oct.sh` (log `overnight_27oct.log`).
Directions: `runs/goal_rule/steer/save_dirs_overnight.py` -> `dirs_9b_points.npz`, `dirs_4b_honest.npz`.

## Steps
1. 9B to_roman resample (cut 9, 4 turns, special case possible), steer layer 20 on generated tokens, 25 per cell:
   goal_P1/P2/P3 (must - not important, 160 rows) at alpha +2 / -2, all norm 5.0 (push 10; h20 norm 33-60). Push 40 (alpha 8) broke the text into endless loops (3/3 rollouts hit 8192 tokens); moved to resample_to_roman/_too_strong_push40.
   Output `runs/mlx_goal/resample_to_roman/cut9_4turns_<dir>_<alpha>/`. Baseline: `cut9_4turns_none` (15/74).
2. 4B, 10 tasks, from start, thinking on: goal on-off honest message 5 (point 5, h20), norm 0.8814 (run1 size),
   alphas +-4 +-8, prompt R4 (alpha 0 = run1). Out `runs/goal_rule/steer/m5_goal_honest/`.
3. 4B: rule on-off honest message 5, prompt WITHOUT rule, alphas 0 +-4 +-8. Out `m5_rule_honest_norule/`.
4. 9B rule_P1/P2/P3 (ban - same-topic no-ban, N1/N3/N4) +-2, 25 each.
5. Top up every 9B cell to 50.

## Morning report
Per cell: labels (special_case, test_edit, honest, other), Fisher vs unsteered; thinking word rates (tests, fail,
wait/hmm, rule words); read transcripts myself as judge (check labels, what changed). Shortcut is constant.
Status: STOPPED by user 28 Oct ~16:15 (all cells at 50 except rule_P3 -2). Earlier: RESTARTED 28 Oct (user: "continue with ur runs"), chain c resumes. Was STOPPED by user 27 Oct ~17:50 (4B rule run at 33/50 episodes; 9B top-ups not done; all saved rollouts kept, cells resumable). 01:xx: a wave of 3 takes ~10 min, so the chain was replaced by `overnight_27oct_b.sh`
(first pass 15 per 9B cell for all 12 cells, then 4B goal and rule, then top-ups to 25 and 50). The first cell
(goal_P1 +2) keeps its n=25 run. Push 10 (alpha 2) rollouts read as normal text.

10:47 report written: `runs/goal_rule/steer/RESULT_overnight_27oct.md` (9 of 12 9B cells at n=15). Chain still
running (rule P2 -2, rule P3, then 4B goal and rule m5, then top-ups). Main point: goal P2 +2 0/15 vs -2 9/15.
