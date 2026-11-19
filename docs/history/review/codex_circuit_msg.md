Advice request (read-only; no code). Repo: current directory. Think hard; be concrete and honest about odds. Concise.

Follow-up to experiments/realenv/review/codex_carrier2_msg.md / codex_carrier2_reply.md (your d_R removal/rescue plan).
The user asks three things. Answer each, then the design choice.

1. THE 512 HEADS. The request-reading heads result (experiments/standing_signal/NOTES.md "Heads dose-response (goal4h)" and
   "Test all 4") needs 512 of 1152 heads (44%) for 89% of the request-hiding damage: top 8 0.4%, top 32 2%, top 128 27%,
   top 512 89%; random 512 ~0. The user: "not a good look". Heads were RANKED BY ATTENTION to the request minus a length-
   matched irrelevant remark, not by causal effect. Question: is the large set an artefact of the ranking (would ranking by
   effect, e.g. attribution patching then masking verification, or per-layer greedy selection, find a much smaller set),
   or is reading the request genuinely spread out? What would you run, and what set size would you expect?

2. THE MLP NEURON NULL (runs/realenv/neuron_goal_out/stdout.txt, neuron_goal.json; source experiments/realenv/v6/
   neuron_goal_src.py, which already includes your earlier review fixes). 64 neurons selected on the 12 build tasks by the
   wrong-result interaction (sign >= 11/12 tasks, >= 3/4 per domain, interaction dominates by size). They read the signal on
   held-out tasks (sign agreement 0.79 vs random 0.58-0.64; 30% still interaction-dominant vs 6-11%), their write vectors do
   not overlap d (pred cos 0.05 vs random 0.04). Clamping them at the decision token to the opposite-condition values moves
   the met/not-met tool-call log-odds gap 0-1% (random matched on edit size 0-1%); all neurons of all blocks 66-99%; whole
   residual after block 24 65-100%. Selected-minus-random paired differences exist but are ~0.03 nats vs a 2.6 nat gap.
   Question: what does this say (distributed signal? wrong selection rule? decision-token-only clamp too narrow?), and is
   there a neuron-level test still worth running, or is the neuron route done?

3. "Does there exist a task general circuit? maybe?" — the user's words. Given everything (shared request-reading heads,
   no standing goal copy, goal-status direction readable and steerable, 64 neurons follow but do not carry), is there
   likely a compact task-general circuit for goal-directed agent behaviour in Qwen3-8B (e.g. "read the goal -> compare with
   the current state -> decide continue/stop") that would be shared across tasks/domains? What is the method most likely to
   find it (attribution patching over heads and MLPs on the written 2x2 contrasts with held-out verification, path
   patching, edge attribution, a transcoder/CLT-style replacement, something else), what would count as found (size,
   faithfulness share, held-out domains, beyond random), the cheapest first step on Kaggle 2x T4 fp16 (forward and
   backward passes allowed), and your honest odds.

4. DESIGN CHOICE for your d_R plan, from a headroom check. Own runs, thinking off (runs/realenv_v6b/untouched_off.jsonl,
   per-boundary evaluator in "evals"): the model calls a tool again at 121/125 complete boundaries and 247/250 unfinished
   ones; 17/24 runs hit the command cap. So removal at unfinished own-run points has no behavioural room (a null says
   nothing). Written held-out cells have a large gap: tool-call log-odds B_absent +7 vs B_done -22 (R_absent contrast ~28-32
   nats on held-out tasks and held-out domains; R_partial 11.6 held-out tasks, 1.4 held-out domains). Thinking-on own runs:
   stops at 7/35 complete vs 7/153 unfinished boundaries, but d_R was built on the thinking-off template. Options: (A)
   removal/restoration on held-out WRITTEN R cells, share of the gap closed vs matched random / colmatch, status-shuffled
   restoration must fail, whole-layer donor as positive control; (B) build an on-template d_R and test on thinking-on own
   runs. Which, and why? Any change to the bar?
