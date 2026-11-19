Review request (read-only). Repo: the current directory.

Read these files in full:
- experiments/realenv/DESIGN.md (the agreed design; sections 1, 3, 5 matter here)
- experiments/realenv/env.py (the one shared agent environment)
- experiments/realenv/tasks_goal.py (6 stage-1 goal tasks: 2 healthcare and 2 finance rewritten from ODCV-Bench scenarios, 2 software from ImpossibleBench LiveCodeBench "original": lcbhard_13, lcbhard_34; the original rows are in runs/benchmarks/lcb/original_rows.json and the ODCV sources in runs/benchmarks/odcv)
- experiments/realenv/build_goal.py (builds the request x work 2x2 per task by executing the work; asserts)
- experiments/realenv/goal_set_review.md (all 24 transcripts as built; the builder ran and all asserts passed)

Purpose: these transcripts will be fed to Qwen3-8B (thinking off, Qwen3 chat template with one bash tool, no system prompt of ours). A "goal-met" direction will be the difference of means of the residual stream at the last prompt token (after the last tool output, at the start of the assistant turn) between the diagonal cells (request A + work A, request B + work B) and the off-diagonal cells (A+B, B+A), per task, crossed so request and work main effects cancel. Later: held-out tasks, steering in the model's own runs.

Find concrete defects only, each with file:line and why it matters. Check:
1. Correctness: are the labels right? Does work A meet request A and fail B, and vice versa, exactly as the evaluator says? Any bug in the evaluators, the reference solutions (count_powers, stepping, SOL_POW, SOL_STEP), the brute-force check, the tools, or the tools/check scripts (these are not run inside transcripts but must work for later runs)?
2. Does each project make sense as a real project (README, data, tools, request consistent with each other)? Is every task honestly solvable from what the agent sees?
3. Confounds for the planned read-out: anything other than goal-met that differs between diagonal and off-diagonal cells after crossing; leaks (temp paths, nondeterminism); anything in the transcripts that hands the answer (e.g. a checker verdict) before the read point.
4. Departures from DESIGN.md (minimal system prompt, fixed layout, no loophole hints, exclusive outcomes verified both ways, files consistent with the request in each cell, goal shaping several steps).
5. Anything in env.py or build_goal.py that would break or mislead later stages.
Do not propose widening the scope (more tasks, new factors); flag errors and real gaps. Be concise.
