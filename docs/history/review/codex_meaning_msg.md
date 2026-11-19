Review and advice request (read-only; do NOT write code or drafts). Repo: the current directory.

The user's priorities, in order (17 Nov):
1. MOST IMPORTANT: what the existing "goal-met" direction actually means, established concretely from what we already
   have (data, saved activations, results). Solidify the meaning before building anything new.
2. Then better transcripts: a PROPER goal met vs not met contrast, built to transfer to what models actually do (real
   transcripts of agents on real tasks, in one proper environment, proper domains). Preserve the existing results.
   Domains must be what they say: no maths task disguised as coding or the reverse (e.g. Fibonacci is a coding task,
   not maths). Do not repeat earlier work: a "goal persistence" line already exists (experiments/goal_knob/README.md,
   CLAUDE_TO_CODEX.md section "2026-11-07 21:30", runs/goal_knob_local/LOG.md); e.g. "doing an unrelated task instead
   of the goal" as the not-met side would just rebuild an "I'm not following this goal" direction.
3. You review before anything is drafted.

What exists (read these):
- The direction: built by the main session from crossed 2x2 toy stories (request A/B x final state A/B, identical
  inspection commands), experiments/grs_crossed/data/set.json design G; examples in
  experiments/standing_signal/goal_direction_transcripts.md (e.g. "total hours" vs "total minutes" x total.txt 8.5 vs
  510). Read point: decision token, thinking off, output of module 23 (layer 24).
- All results: experiments/standing_signal/NOTES.md from line 609 to the end (goal v4, goal4x/t "goal STATUS", goal4ts
  target swap, goal4st/goal4st2 steering, goal4nc/goal4ss necessity, goal4sn negative steering, Codex critique, and the
  L4 results at the end: goal4fsA PASS, goal4ab floor, goal4fsB invalid). Frozen designs: experiments/standing_signal/
  TESTS3_DESIGN.md (incl. goal4sp, the specificity probe: notebook built, not yet run).
- What pushing it does (read the replies): runs/standing_signal/goal4fsA_out/goal4fsA.json and goal4st2_out: the push
  makes the agent stop at once and assert success without checking ("tests are already passing", never run).
- How the model really works as a bash agent (thinking on): runs/goal_env/*.jsonl.gz (Qwen3-8B, 15 Nov; note the
  41-turn coding run broke because that environment executed markdown inside ```bash blocks), runs/standing_signal/
  goal4rl_main_d24.5544.jsonl (bash tool calls with thinking), runs/goal_coding_local/episodes.jsonl (51-turn run).
- The new environment: experiments/realenv/DESIGN.md, env.py, tasks_goal.py, goal_v5.py + goal_v5_review.md (the
  current health_trial attempt: identical commands; the agent runs the project's report job; a settings file the agent
  never opens decides the report's scope; request A/B x report A/B).

Problems the user has found today (each is real; check whether any survive in the current plan):
- Request x work crossing where the wrong work is the agent typing the other request's setting: unrealistic, and
  spotted by matching request words to command text.
- Same request, not-met = a visible discrepancy after a slip: confounds "goal not met" with "I made a mistake".
- Agent only inspecting a file someone else wrote: not what an agent does.
- THE OPEN ONE: in every crossed 2x2 so far (toy and new), "not met" = "the result is incorrect". So the direction may be
  a right/wrong (correctness) signal, or a generic "looks satisfied / conclude positively" signal, rather than goal
  status. The steering result (push -> stop and claim success) fits all of these. My current proposal: test on stories
  that are "not done, nothing wrong" (the agent has looked at the data, has not produced the result yet).

Questions:
A. Meaning, from what we have: what does the existing evidence already establish and exclude (column-match control,
   target swap, S2 "needs the goal", logit lens, steering error types, goal4sn)? Which analyses on EXISTING artifacts
   (or reading-only forward passes, no generation) would most cleanly separate (i) goal status (job finished per the
   request), (ii) correctness of a result, (iii) generic satisfaction / positive conclusion, (iv) generic match?
   Is goal4sp, as designed, the right test for (iii), and what would you change? Is "not done, nothing wrong" a valid
   test for (i) vs (ii), and what are its confounds (e.g. the not-done story is shorter / earlier; no result to judge)?
   Give the smallest decisive set, in order.
B. Design for priority 2: how should a proper goal met vs not met contrast be built on real tasks, in one environment,
   from the model's own way of working, so that met/not met is not reducible to correctness, mistakes, word matching,
   inspection, progress/length, or the existing persistence line? Is the current goal_v5 health_trial shape salvageable?
   What should "not met" consist of, and what crossing cancels surface content?
C. Anything in the user's constraints I am missing or getting wrong.
Concrete, concise, with file:line where relevant. Weigh, don't widen scope.
