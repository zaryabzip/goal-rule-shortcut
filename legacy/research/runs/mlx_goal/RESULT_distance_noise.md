# Pilot: is distance from the changed sentence a big source of noise? (25 Oct 2026)

Pilot, CPU only, saved second-try activations, no model run. Not for FINDINGS, README or the Google Doc. Script `distance_noise.py`, output `report_distance_noise.txt`. Checked by an independent verifier (no code bugs, numbers reproduce; corrections below applied; its scripts in the session scratchpad `verify_distance/`).

## Result

- Distance alone does not explain the pattern, and its own effect cannot be separated here: from p1 to p2 the distance (~20 -> ~1,000 tokens), ~1,000 tokens of task-specific text and the read token all change together.
- Goal, within one wording: strongest at p1, falls p1 -> p2 -> p3 (leave-one-task-out d 15-29 / 7-10 / 3-6). Pooled over the 6 goal wordings, p2 looks best (d 4.7-5.9 vs 2.6-3.1 at p1, h12-24) only because the wordings' changes point in different directions at p1 (mean cosine 0.04-0.36) and agree more at p2 (0.56-0.69).
- The large drop from p2 to p3 over only ~150 tokens (within one wording, d ~10 -> ~3 at h20) shows that what sits at the read point matters.
- Rule: pooled held-out d 2.2-3.8 at p1, 0.8-1.1 at p2/p3; within one wording d 12-28 / 5-9 / 2.4-7. Rule wording directions at p1 are almost orthogonal (cos ~0.05).
- Shortcut: weak even ~56 tokens away (AUROC ~0.72 at p2; ~0.80 at p3). Its change is consistent within a task (snr 1.3-2.2) but points a different way in each task (snr ~0.3 across tasks): the tie line is task-specific content. Never tested beyond ~290 tokens.
- Within p3 (task distances 979-1,446 tokens, only ~1.5x range): no detectable relation between distance and task-level d for the goal (p 0.60-1.00) or the shortcut (p >= 0.18); rule r -0.33 to -0.39, p 0.09-0.15, not significant. With 20 tasks only |r| > ~0.44 reaches p < 0.05.

## Limits

- Before p1 all tasks have identical text except the task name, so the held-out-task test at p1 is close to trivial.
- A clean test needs the same read token with filler text of different lengths (a model run).
