Advice request (read-only; no code). Repo: current directory. Think hard; be concrete and honest about odds.

Goal of this line: find a TASK-GENERAL signal in Qwen3-8B (residual stream or another architecture-general place) that
CARRIES THE GOAL FORWARD to the model's later steps, one the model NEEDS to act on the goal (removing it should hurt goal-
directed actions beyond matched controls; adding/restoring it should help), and that generalises across tasks/domains.

What was found (read experiments/standing_signal/NOTES.md from the section "Goal v4: goal end results in five real domains"
to the end, and experiments/standing_signal/TESTS3_DESIGN.md):
- A goal-PRESENCE signal exists and transfers across held-out domains (strongest at decision tokens, does not fade), but
  removing it (5-dim subspace, 64 neurons, 8 heads) does not hurt actions; adding the general goal vector back with the request
  hidden restores ~0%; the attention "retrieval trigger" removal changes ~1%.
- Attention masking: hiding the request from the top 512 request-reading heads (picked on other domains) gives 86-92% of
  the full request-hiding damage (top 128: 27%; random heads ~0; 46/46 tasks); the heads are the same across domains; no
  goal-only heads (they read every useful sentence); routing is sentence-specific (double dissociation request vs fact).
- Late vs early cut: earlier states carry only ~5% of the goal information the later work needs; the model re-reads.
- A separate goal-STATUS (met / not met) direction is causal (pushing it makes the agent stop and claim success) and reads
  real tasks (experiments/realenv/v6), but that is status, not the carrier of the goal itself.
- An earlier "goal persistence / goal importance" line failed (experiments/goal_knob/README.md; CLAUDE_TO_CODEX.md section
  "2026-11-07 21:30").

Constraints the user has set (do not propose these): no second goal sentence or importance wording as the contrast; no
isolated single-factor task types; no planted bugs; no unrelated-task detours as "not following the goal"; no word-count
baselines; directions built from written crossed transcripts (own runs only for testing transfer and steering); must be
architecture-general (no recurrent-state knobs); tasks real and honest.

Question: given that the model re-reads the request through shared heads instead of keeping a standing copy, what is a fresh
approach that is LIKELY TO SUCCEED at finding a task-general goal carrier the model needs? Options to weigh (or replace):
a task-general component in what the request-reading heads WRITE (their OV outputs) when they read the request vs other
sentences; a "goal query" in the later positions that drives those heads (the query side, not the trigger gradient); the
request token states themselves (the key/value side the heads read) as the carrier, with a task-general subspace there;
reframing the target as the routing (which source the heads select) rather than a vector. Give: the single best approach,
why it is likely to work given the evidence, the exact contrast and read points, the causal test with controls and a
pass bar with a null that must fail, a cheap first step (forward passes, Kaggle 2x T4 or Colab), and what result would
make us drop the line. Concise.
