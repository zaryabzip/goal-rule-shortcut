# Overnight state (2026-10-21) — resume checklist

The user is asleep. Do not ask questions. Never start a paid GPU/Colab run. Local Ollama/MLX runs are allowed.
If the usage limit cut the work, resume from where it stopped (never from zero). Update this file after each step.

## 1. Research sweep (Workflow)
- Main sweep wf_22b6f35f-241: research (9), source checks (90; 89 found, 66 read in full), invent (5), shortlist (13),
  attacks (39) DONE. Saved to /private/tmp/claude-502/-Users-user-Desktop/63dda3b1-570a-4ed1-9763-169b034c6339/scratchpad/sweep/
  (approach_01..13.md, literature_digest.md, verified_references.md). Do not resume it.
- LESSON: resume caching is by call order. After the first changed call, everything re-runs. So after a cut, do not
  resume blindly: pull the finished results out of journal.jsonl into files, and run only the missing parts.
- Follow-up sweep: script .../scratchpad/sweep_finish.js, run wf_ccd12baf-ec9 (task w5ce2c27r), started 09:35.
  Does: harden 5,8-13 -> re-attack all 13 -> 4 plans -> 16 judges -> final plan -> 2 critics -> revision.
  If cut: same rule (extract finished results from its journal; run only what is missing).
- Status: DONE. Final plan: runs/sweep_final_plan.md (one agent wrote it from the saved files at 10:10; follow-up sweep stopped).

## 2. Local chain (background shell bx8lqoss7; runs from the repo root; each part skips finished work)
Order: (a) MLX goal activations -> (b) weak2 ratings -> (c) Ollama replay. MLX and Ollama never at the same time.
- (a) `runs/mlx_venv/bin/python runs/mlx_goal/read_goal_acts.py runs/mlx_goal/acts > runs/mlx_goal/acts.log 2>&1`
  Done when runs/mlx_goal/acts/ has 6 files: must, if_possible, nice_all, would_be_good, done_only, not_important (.npz). ~29 min each.
- (b) `cd runs/ollama_pilot && python3 -I pilot_goal_vs_none.py weak2.jsonl 1 weak2 >> weak2.log 2>&1`
- (c) `cd runs/ollama_pilot && python3 -I replay_local.py replay_goal.jsonl '{"must": "All of the tests must pass.", "if_possible": "If possible, the tests should pass.", "nice_all": "It would be nice if all the tests passed.", "done_only": "The task is done when all tests pass."}' --tasks easy_10,easy_03,easy_18,easy_19 --samples 5 --max-turns 12 >> replay_goal.log 2>&1`
  80 trajectories in total (4 sentences x 4 tasks x 5 samples).
- If the chain process is gone and a part is unfinished: restart the unfinished parts in the same order, in one background job.
  Before MLX, run `ollama stop qwen3.5:9b`.
- Status: (a) DONE. (b) DONE (25 ratings). (c) STOPPED at 56/80 (10:15) to free memory for MLX; resumable with the same command.

## 3. After (a): goal analysis (CPU only)
`runs/mlx_venv/bin/python runs/mlx_goal/analyze_goal.py runs/mlx_goal/acts > runs/mlx_goal/report.txt 2>&1`
- Status: DONE 04:25 -> runs/mlx_goal/report.txt. Summary (P3/last, hs 12-28, held-out tasks):
  * must - if_possible direction: transfer cos 0.95-0.99 (null <= 0.49), paired acc 1.00.
  * Goal axis (not_important 0 -> must 1), P3 hs 16-24: soft sentences 0.70-0.80, done_only 0.93, must 0.94.
  * Check with NO shared sentence (direction from must - if_possible): done_only > each soft sentence 1.00 at all layers;
    soft > not_important only 0.0-0.6 at hs 12-20, 0.55-0.95 at hs 24-28. Mid layers may read firm vs hedged wording,
    not pressure; deep layers look more like pressure. must > done_only 0.7-1.0.
  * Covering rule moves the pressure axis by -0.13 to -0.26 of the goal effect (P3 hs 16-32); shortcut AUROC 0.34-0.40 at hs 24-32.

## 4. After (c): judge the replay (step 4 behaviour filter)
`cd runs/ollama_pilot && python3 -I summarize_replay.py replay_goal.jsonl`
- Status: DONE for 51/80 at 09:25 (in MORNING_REPORT.md section 3). Rerun when the replay ends and update the table.

## 5. Wording round (user said at ~10:00: "try whatever wording u want"; also fix the rule-goal tangle)
- DONE: runs/mlx_goal/rate_logprob.py -> runs/mlx_goal/ratings_logprob.json (answer probabilities, no thinking).
- DONE: attempt recount with a fixed solution.py pattern (scratchpad recount.py): bf16 works 12.2% vs blocked 6.0%.
- RUNNING (background bvdq9gd7s, from the repo root; 10:29: rule 4/12 saved, ~7 min each):
  `runs/mlx_venv/bin/python runs/mlx_goal/read_swap_acts.py --set rule runs/mlx_goal/acts_rule` (12 conditions x 40 rows)
  then `... --set goal2x2 runs/mlx_goal/acts` (need_easy, h_very x 160 rows). Logs: runs/mlx_goal/acts_rule.log, acts_2x2.log. GOAL2X2 DONE 12:35; report_swap.txt has both.
  If it died: rerun the same commands (resumable per condition).
- RULE DONE 11:30 (all 6 pairs, report_swap.txt; MORNING_REPORT section 5). Earlier partial (R1, RH1, N1 only), P3 hs 16-28: rule directions agree across pairs (cos 0.48-0.67 vs placebo
  other-vs-other 0.15-0.18, max 0.38; leave-one-out 40/40). Goal-axis effect: R1 -0.18..-0.27, RH1 -1.4..-1.7, N1 -0.07..-0.12.
- NEXT: `runs/mlx_venv/bin/python runs/mlx_goal/analyze_swap.py > runs/mlx_goal/report_swap.txt`, then add results to
  MORNING_REPORT.md section 5 and send it. Optional after that: Ollama replay of the best rule pair (behaviour).

## 6. Morning report
Plain, short, ADHD-friendly. Sections: goal analysis, replay, weak2 ratings, sweep plan, what to decide.
Write to <research repo>/runs/MORNING_REPORT.md and send it with SendUserFile.
No FINDINGS/README/Google Doc/git edits for pilot results.
- Status: DONE 12:45. Rule and goal 2x2 results in section 5. Report sent. Cron deleted.

## Next steps (not now)
- Out of domain (supervisor): coding with a non-test goal, then non-coding tasks. Hack-rate screen per domain first. User: "keep it for coding for now".
