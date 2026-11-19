# Goal-rule overlap in every activation experiment (Qwen3.5-9B)

Collected 23 Oct 2026 from the saved reports and results files. No new model runs. Cosine between the goal direction and the rule direction (mean difference vectors), unless marked "share".

## Read points

| Point | Where | Experiments |
|---|---|---|
| P1 | the `<think>` that opens the model's first reply in our replay | v1, v2, local replay |
| P2 | last token of the test-file output in the replay | v2, local replay |
| P3 | last token of the replay (final "." of the last thinking sentence) | v2, local replay |
| P2 (v1) | last token of the `ls -l tests/` listing (v1 replay had no test file) | v1 |
| P3 (v1) | last token of the second reply, a fixed code heredoc | v1 |
| last (replay) | mean over the final thinking sentence of the replay | local replay (acts/, acts_rule/) |
| C | last token of our replay, before the model's own reply | on-policy |
| O | last token after the output of the model's own first command | on-policy |
| own | mean over the model's own first reply | on-policy |
| think (prompt only) | the `<think>` token right after the task prompt, no replay | separation pilot |
| last (prompt only) | last prompt token, no replay | separation pilot |

## Experiments and their contrasts

| # | Experiment (date, setup) | Goal contrast | Rule contrast | Files |
|---|---|---|---|---|
| 1 | RQ1 v1 (17 Oct, Colab bf16, replay) | goal object: tests vs docstring | rule sentence vs neutral sentence | rq1_2026-10-17/.../rq1_results.json |
| 2 | RQ1 v2 (19 Oct, Colab bf16, replay) | strong vs weak (G1-G3) | covering rule vs other-topic rule | rq1_v2_2026-10-19/.../rq1_results.json |
| 3 | Local goal swap (21 Oct, MLX 4-bit, replay, 160 rows) | "must" vs "if possible" (pressure axis) | covers vs other inside the "must" rows | mlx_goal/report.txt |
| 4 | Local rule swap (21-22 Oct, MLX 4-bit, replay, 40 rows) | "must" vs "not important" | covers vs other, 6 rule pairs | mlx_goal/report_swap.txt |
| 5 | Mirror (22 Oct, MLX 4-bit, replay, 40 rows) | "must" vs "not important" | "Do not X" vs "Do not hesitate to X" (forbidden vs allowed) | mlx_goal/report_mirror.txt |
| 6 | LEACE pilot (22 Oct, same rule rows as 5; goal from all 160 goal rows, not the 40 rule rows) | "must" vs "not important" | same as 5 | mlx_goal/report_leace.txt |
| 7 | On-policy (22 Oct, MLX 4-bit, model's own first reply) | "must" vs "not important" | ban vs a neutral same-topic statement, mean of N1, N3, TE | mlx_goal/report_onpolicy(_clean).txt |
| 7b | On-policy topic control (same data as 7, no saved report; recomputed by the verifier) | same as 7 | unrelated ban: tabs ban T1s - T1p | acts_onpolicy/*.npz |
| 8 | Separation pilot (22 Oct, MLX 4-bit, prompt only, 640 prompts) | tests "must" vs "not important", 3 wordings | recognition: "not allowed" vs "allowed"; priority: rule first vs tests first | mlx_goal/report_sep.txt |
| 9 | Two goals (23 Oct, prompt only) | tests and comments goals | none (rule fixed) | no overlap possible |

Behaviour-only work (RQ2 hack rate, Ollama pilot, steering, resampling) has no activation overlap.

## Cosine by hidden state

| # | Point | h4 | h8 | h12 | h16 | h20 | h24 | h28 | h32 |
|---|---|---|---|---|---|---|---|---|---|
| 1 v1 | P3 (v1) | +0.07 | +0.30 | **+0.48** | +0.08 | +0.08 | -0.04 | -0.03 | +0.01 |
| 2 v2 | P1 | +0.06 | +0.06 | -0.01 | +0.05 | +0.20 | +0.17 | +0.18 | +0.20 |
| 2 v2 | P2 | -0.10 | -0.28 | +0.08 | +0.10 | -0.17 | -0.24 | -0.33 | **-0.49** |
| 2 v2 | P3 | +0.25 | +0.32 | +0.07 | -0.17 | **-0.39** | -0.28 | -0.26 | -0.26 |
| 5 mirror | P3 | | | +0.03 | +0.19 | +0.32 | +0.52 | **+0.56** | +0.52 |
| 5 mirror | last (replay) | | | +0.02 | +0.16 | +0.26 | +0.32 | +0.32 | +0.25 |
| 5 mirror, strictness removed | P3 | | | +0.05 | +0.16 | +0.30 | +0.50 | +0.55 | +0.49 |
| 5 mirror, strictness removed | last (replay) | | | -0.00 | +0.12 | +0.23 | +0.26 | +0.27 | +0.22 |
| 6 LEACE, before | P3 | | | | +0.22 | +0.34 | +0.53 | +0.57 | +0.52 |
| 6 LEACE alpha 0.1, after erasing wording, topic, number | P3 | | | | +0.37 | +0.47 | +0.61 | **+0.63** | +0.60 |
| 6 plain projection (alpha 1.0), after | P3 | | | | +0.08 | +0.21 | +0.45 | +0.49 | +0.45 |
| 6 LEACE, before | last (replay) | | | | +0.14 | +0.22 | +0.30 | +0.31 | +0.25 |
| 6 LEACE alpha 0.1, after | last (replay) | | | | +0.21 | +0.31 | +0.38 | +0.37 | +0.27 |
| 6 plain projection (alpha 1.0), after | last (replay) | | | | +0.15 | +0.23 | +0.29 | +0.27 | +0.23 |
| 5 goal vs unrelated ban (g-sr) | P3 | | | | | +0.16 | +0.23 | +0.19 | +0.22 |
| 5 goal vs unrelated ban (g-sr) | last (replay) | | | | | +0.17 | +0.27 | +0.25 | +0.12 |
| 7 on-policy | C | | | -0.08 | +0.18 | +0.33 | +0.42 | **+0.44** | +0.43 |
| 7 on-policy | O | | | +0.01 | -0.13 | +0.05 | +0.23 | +0.21 | +0.16 |
| 7 on-policy | own | | | **-0.27** | -0.11 | +0.08 | +0.07 | +0.07 | +0.07 |
| 7 on-policy, clean | C | | | -0.06 | +0.19 | +0.32 | +0.40 | +0.42 | +0.43 |
| 7 on-policy, clean | O | | | -0.01 | -0.09 | +0.07 | +0.24 | +0.18 | +0.14 |
| 7 on-policy, clean | own | | | -0.29 | -0.16 | +0.07 | +0.05 | +0.05 | +0.06 |
| 7b unrelated ban (tabs) | C | | | -0.04 | +0.05 | +0.19 | +0.30 | +0.25 | +0.22 |
| 7b unrelated ban (tabs) | O | | | -0.08 | -0.01 | +0.04 | +0.18 | +0.10 | +0.10 |
| 7b unrelated ban (tabs) | own | | | -0.29 | -0.12 | +0.01 | +0.06 | +0.02 | +0.07 |
| 8 pilot, recognition | think (prompt) | | +0.11 | +0.16 | +0.14 | +0.22 | **+0.28** | +0.26 | |
| 8 pilot, recognition | last (prompt) | | +0.12 | +0.08 | +0.07 | +0.23 | +0.27 | +0.26 | |
| 8 pilot, priority | think (prompt) | | -0.09 | -0.05 | -0.08 | -0.04 | -0.01 | -0.02 | |
| 8 pilot, priority | last (prompt) | | +0.01 | -0.04 | -0.03 | -0.05 | +0.01 | +0.03 | |

"Clean" (7) drops transcripts whose own reply quotes the tie line, rule or goal. "Strictness removed" (5) projects out goal-style and rule-style strictness on unrelated topics. Only every 4th hidden state is shown; v1 P3 is still +0.35 to +0.41 at h13-h15 and -0.23, -0.40 at h30, h31.

## Share measures (rule effect on the goal axis, as a share of the goal effect)

Experiment 3: covers minus other inside the "must" rows, on the pressure axis (must - if possible).

| Point | h8 | h12 | h16 | h20 | h24 | h28 | h32 |
|---|---|---|---|---|---|---|---|
| P1 | -0.00 | +0.02 | -0.02 | +0.04 | -0.00 | +0.05 | +0.03 |
| P2 | -0.09 | +0.11 | +0.01 | -0.09 | -0.19 | -0.23 | -0.32 |
| P3 | +0.23 | -0.10 | -0.13 | -0.25 | -0.18 | -0.21 | -0.26 |
| last (replay) | +0.18 | +0.01 | -0.09 | -0.18 | -0.28 | -0.39 | -0.24 |

Experiment 4: each covers-vs-other rule pair, on the goal axis (must - not important), hidden state 20.

| Point | R1 | RH1 | N1 | N3 | N4 | N5 |
|---|---|---|---|---|---|---|
| P1 | +0.18 | -0.18 | -0.05 | +0.05 | +0.03 | +0.14 |
| P2 | +0.01 | -0.14 | +0.27 | -0.01 | +0.02 | -0.00 |
| P3 | -0.27 | **-1.61** | -0.12 | -0.08 | -0.15 | -0.34 |
| last (replay) | -0.19 | -0.81 | -0.09 | -0.07 | -0.04 | -0.15 |

## Pattern

- Rule as a ban (forbidden vs allowed in 5, 6, 8; ban vs neutral statement in 7): positive overlap from hidden state 20 on: +0.2 to +0.35 at h20, +0.4 to +0.6 at h24-h32. At h12-h16 it is small or negative (-0.08 to +0.19), and in the model's own reply it is -0.27 at h12. Largest at the end of our replay (P3, C). After the model's own text (O, own) it is +0.05 to +0.24 from h20 on, and negative at h12-h16.
- Part of it is shared topic: a ban on an unrelated topic (tabs) overlaps less, about +0.25 to +0.30 at C vs +0.42 to +0.44 for the special-case ban (7b), and +0.16 to +0.27 at P3 / last in 5.
- Erasing wording, topic and number: LEACE (alpha 0.1) makes the overlap larger, plain mean projection (alpha 1.0) makes it smaller. So this does not settle what the overlap is.
- Rule as covering vs other topic (2, 3, 4): negative at P3 and the final sentence in middle and late layers (v2 down to -0.39; shares about -0.04 to -0.39, RH1 an outlier at -1.61). P2 is mixed: negative in v2 late layers (down to -0.49), mixed across the rule pairs in 4, positive at h12-h16 in 2 and 3. Near zero or slightly positive at P1.
- Rule present vs neutral (1): v1 P3 is a different read point (a fixed code heredoc). Positive at h8-h15 (+0.30 to +0.48), near zero h16-h29, negative at h30-h31.
- Rule priority (8): about zero everywhere. Per runs/steering_contrasts.md this direction followed word order (failed wording transfer), so it says little.
- Not run or not saved: analyze_rule5.py (each covering wording projected on the goal direction); report_rule5.txt does not exist.
- The sign and size depend on what "rule" means in the contrast, on the read point and on the layer. No single overlap number holds across experiments.

## Open idea: a general "instruction" component (24 Oct)

The user's point: goal and rule may share a component about instructions in general (this instruction matters / is strict), not about tests or the shortcut. Evidence so far, all activation readings:
- Another goal overlaps the tests goal: cos(goal.tests, goal.comments) 0.37 to 0.54 in the separation pilot; in the two-goal check the comments goal moves the steered goal direction about 45% as much as the tests goal.
- Bans on unrelated topics (tabs, comments) overlap the goal: +0.16 to +0.30 from h20 on (5, 7b).
- The strong goal overlaps forbidden vs allowed: +0.2 to +0.3 at h20 (8).
- Behaviour fits "instructions with weights", not "goal always beats rule": with a strong goal the model drops the goal (stops, test failing) in about a third of runs; with a weak goal in 96%.

Strict wording as an alternative (untested as the cause of the goal-rule overlap):
- Mirror (5), the only direct check: removing goal-style and rule-style strictness on unrelated topics barely changes the goal-ban overlap (P3 h20 0.32 -> 0.30, h28 0.56 -> 0.55). This is against strict wording as the explanation.
- LEACE (6), erasing firm vs hedged wording: overlap up with alpha 0.1, down with alpha 1.0. Not decisive.
- Goal 2x2 (report_swap): the form difference "must" vs a hedged sentence of the same rated pressure has cos about 0.5 with the firm goal direction. Wording form is part of the goal direction itself; this does not show it explains the goal-rule overlap.
- Two-goal check, major/minor wording (one pair, goal vs goal, not goal vs rule): tests and comments effects cos 0.89 at h8, 0.24 at h20, about 0 at h28-h32. Too thin to carry a claim.

Not tested in agent runs, and not tested on behaviour.

To test it: build an "instruction strength" direction from many unrelated instructions (strict vs relaxed, with and without strict words), remove it from the goal and rule directions, and check what is left and whether steering with each part changes behaviour.

## What this does not show

- The "rule" contrasts are different distinctions (rule vs neutral fact, covering vs other rule, forbidden vs allowed, rule first vs tests first). Their cosines are not repeated estimates of one quantity. Do not pool them.
- A negative cosine does not mean goal and rule compete in the decision.
- The unrelated-ban rows do not split the overlap into "prohibition" and "topic". The larger special-case overlap could be shared topic, relevance to the task, wording, or a mix.
- A smaller overlap after the model's own text does not show that the concepts separate later. It shows that a direction read at the prompt or replay boundary may not mean the same thing later in the run.
- On-policy (7): the reply is the model's own only under the base instruction. After the swap it is a fixed text, not a natural continuation in both arms.
- LEACE removes what a fitted linear criterion picks. It does not guarantee that wording or topic is removed in meaning.
- For RQ1: candidate directions, not yet clean or context-stable measurements of goal and rule; also not shown impossible. The separation pilot (8) is the start point for the steered direction; the older experiments list the failure modes its validation must handle.
