# Results

All results so far, one section per result chain. Every section starts with its status. Then it gives what was done,
the numbers, the controls and the caveats. Every number names the file it comes from (paths are relative to the repo
root).

Model: Qwen/Qwen3-8B in every section. Layer 24 means the hidden state after decoder block 23 (of 36). The method and
the notation (x, y, z, W, R, d, S) are in [README.md](README.md#the-method-in-plain-words) and
[AGENTS.md](AGENTS.md#3-notation-and-formulas).

Units:
- realenv v6: readings are raw projections on a unit direction. S is the v6 steering scale, S = 13.705 (the SD of the
  projection on d over the 132 build cells; `results/realenv_v6b/directions_report.json`). "d+4" adds 4 S along d.
- Toy tests: σ = 14.729, the SD of the toy direction's projection at decision tokens, layer 24
  (`results/toy/standing_signal/goal4x_analysis.txt`, first line). "+4 sd" in the toy tests means 4 σ, not 4 S.
- In the toy stories, S is also the letter of the shortcut design (cells `S_SB`, `S_SN`, `S_BN`, `S_NN`); its
  contrasts are named SC and SC_break. In this file, S always means the v6 scale.

Names: d is "the direction d". The toy direction is built from goal-met minus not-met stories, so it is called the toy
goal-met direction. These names say how a direction was built. They do not say what the model uses it for.

Readings are relative. A higher projection is more goal-met-like; there is no zero threshold. A single cell can read
positive and still be unmet: on c755 the unmet cells AB and BA read +13.97 and +12.30, below the met cells AA (+25.15)
and BB (+26.14) (`results/realenv_v6b/directions_report.json`). The numbers below are contrasts between cells.

| Chain | Status |
|---|---|
| [1. Toy chain](#1-toy-chain) | Readout, target swap and steering pass their frozen tests. The negative side is weak. |
| [2. realenv v6a](#2-realenv-v6a-stopped) | Stopped: a bug in the maths requests. Not used. |
| [3. realenv v6b](#3-realenv-v6b) | Readouts transfer to held-out tasks. In held-out domains the missing-work part transfers and W barely does. Steering at 2 S is inconclusive. |
| [4. realenv v6c (partial)](#4-realenv-v6c-partial-steering-from-the-prompt-at-4-s) | d+4 makes first replies zero-command in 16/18 runs, 0 in every control. Partial run. |
| [5. v6c checks 1 and 4](#5-v6c-checks-1-and-4-reply-mode-or-reported-completion) | Mixed. Check 4 separates d+4 from the reply directions that were tested. Check 1 (yes/no probe): at the prompt alone every greedy choice stays "no" (mean P(yes) 0.000 to 0.003); in work-remaining states the same G3 question gives P(yes) = 1.000 under d+4 in 5 of 6, already 0.905-1.000 unsteered (`results/realenv_v6c_checks/analysis/results.txt`, lines 45-50). |
| [6. Own-run belief vs truth (c292)](#6-own-run-belief-vs-truth-a-hint-from-c292) | A single-task hint, with a confound. Open. |
| [7. Circuits on the written-story assay](#7-circuits-on-the-written-story-assay) | Large effects in the assay. Behaviour not shown. A candidate continuation circuit. |
| [8. What d encodes (19-20 Nov)](#8-what-d-encodes-19-20-nov) | d tracks "the asked-for output exists, so stop", not "goal met". It holds against story length. Steering below its natural size removes early quits but does not finish work. V2 (the outcome goal set, not built) drops the file contrast. |

---

## 1. Toy chain

**Status:** the readout, the target swap and the steering tests pass their frozen rules. Pushing the other way (the
negative side) is weak. One direction, one layer, one model.

**What was done.**
- The toy goal-met direction was built from the toy 2x2 stories, design G (goal word A/B x work that fits A/B), at the
  decision token, layer 24 (`results/toy/standing_signal/goal4x_dirs.npz`, key `goalmet_L24`). Its cosine with v6's
  `old` control (`results/toy/goal4rl_dirs.npz`, `goalmet_L24`) is 0.993 (computed from the two files).
- The column-match control direction (`colmatch`) comes from design C of the same stories. Its cosine with the toy
  goal-met direction at layer 24 is 0.33 (computed from `goal4x_dirs.npz`).
- The tests below use a different harness: 50 agent tasks in 5 domains (coding, ML, finance, science, engineering;
  C/M/F/S/E in the print-outs). Nothing was fitted on this harness. Thinking is off unless stated. Sources: the 50
  tasks and 5 domains are the per-task counts (49-1, 50-0) and the per-domain columns in
  `results/toy/standing_signal/goal4x_analysis.txt`; the harness and its domains are described in
  `docs/history/standing_signal/NOTES.md` ("Goal v4" onward) and `experiments/toy/GUIDE.md`.
- Designs were frozen before each run (`docs/history/standing_signal/TESTS3_DESIGN.md`). The narrative and the Codex
  reviews are in `docs/history/standing_signal/NOTES.md`.

### 1.1 Separation (test S1)
- Met minus not met, per task, at the decision token, layer 24: +27.2 [+23.6, +30.7], positive in 49/50 tasks and in
  5/5 domains. Source: `results/toy/standing_signal/goal4x_analysis.txt` (`dec_goalmet_L24`, "clean").
- Control: the column-match direction also separates met from not met: +23.9, 50/50 tasks (same file,
  `dec_colmatch_L24`). So part of the signal is a generic "matches" reading.

### 1.2 The reading needs the goal (test S2)
- With the request sentence hidden from attention: +18.4. With an irrelevant remark hidden instead: +27.3. The
  irrelevant-hidden reading is larger in 41/50 tasks (41 vs 9). Source: `goal4x_analysis.txt` (S2 verdict line).

### 1.3 Target swap (test TS1)
- 81 pairs. In a pair the transcript and the check output are the same; only the requested target changes, so the same
  result just meets or just misses it.
- The direction reads higher when the target is met: +9.16 [+6.69, +11.85], 67/81 pairs (67-14), 4/4 domains, non-final
  checks 46-7. Source: `results/toy/standing_signal/goal4ts_analysis.txt` (`last_goalmet_L24`).
- The model's own next move goes with it: log P(`<tool_call>`) is lower when met (−7.64, 64 vs 17 pairs), and the
  direction's gap tracks this gap across pairs (r −0.732). Same file.
- Control: the column-match direction also follows the target at the open turn (+4.27, about half), but not at the
  last token of the check output (+0.70, 45-36, p 0.19; the goal-met direction gives +2.80 there, 60-21). Same file.
- Caveat: thinking off. The top next token is "The" in most prompts, so the log P(`<tool_call>`) gap is a far-tail
  log-probability, not a direct read of whether the agent acts (`NOTES.md`, caveat of 16 Nov).

### 1.4 Teacher-forced steering (test S3)
- At the first failing check, +8 σ along the direction at layer 24. Change in log P(`<tool_call>`) against no push:
  goal +8 −17.5, random +8 −9.9, column match +8 −5.7. Goal beats random in 47/50 tasks and column match in 50/50.
  Source: `goal4x_analysis.txt` (section B and the S3 verdict).
- Pushing the other way (goal −8) raises it: +3.5 (same file).
- Caveats: the push is large, and a random push also lowers acting. A "done" reply does not become more likely
  (−4.1, same file).

### 1.5 Steering the model's own run (goal4st2)
- 20 new tasks (behaviour items 5-8 of each domain), thinking on, caps 1024 thinking + 512 answer tokens. The push
  starts at the first failing check, at layer 24.
- Premature stops (a reply while the goal is not met): none 8/20, goal +2 σ 11/20, goal +4 σ 20/20, random +4 σ 11/20,
  column match +4 σ 8/20. Frozen test G1 passes: goal +4 vs random 9-0 (p 0.0020), vs column match 12-0 (p 0.0002).
  Mean commands: goal +4 σ 0.05, the other arms 1.65-2.05. Source: `results/toy/standing_signal/goal4st2_analysis.txt`.
- False "done" claims (all 100 final answers labelled blind): none 2/20, goal +2 σ 3/20, goal +4 σ 19/20, random +4 σ
  2/20, column match +4 σ 4/20. Frozen test G2 passes (17-0, 15-0). Same file.
- A second blind labeller agrees on 97/100; with its labels goal +4 σ has 18/20 (`NOTES.md`, goal4st2 entry).
- No effect was shown at +2 σ (vs none 5-2, vs random 3-3; `goal4st2_analysis.txt`).
- The goal is not forgotten: the thinking restates the target correctly in 20/20 goal +4 σ runs (`NOTES.md`, error
  type entry). The errors are in the judgement and the facts: comparisons are reversed (for example "0.804 meets
  above 0.99"), and Codex's audit found a reply that reverses a safe / unsafe relation and replies that invent facts
  (`NOTES.md`, Codex critique of 17 Nov). So the claim "only the verdict flips" is too strong.
- Caveats (`NOTES.md`, Codex critique of 17 Nov):
  - One direction, one layer, 20 tasks, one dose that works.
  - +4 σ is a norm of 58.9 per position, over twice the natural met / not-met gap (27.0).
  - The 1024-token thinking cap was hit (goal +4 σ: 9 tasks). All goal +4 σ runs got the nudge, while many control
    runs ended at the 3-command budget, so G2 partly measures "writes a completion report".
  - A strict count gives 17/20 claims (still 15-0 and 13-0).
  - Codex's wording: "a goal-satisfaction-related causal direction", not yet a goal-status signal the model uses for
    natural stopping.

### 1.6 The negative side (goal4sn): weak
- Same 20 tasks, started at a check where the goal is met; the direction is subtracted at layer 24.
- Reworks a working solution: none 0/20, goal −2 σ 1/20, goal −4 σ 4/20, random −4 σ 0/20, column match −4 σ 0/20.
  Frozen test G1: not shown (4-0 against each control, p 0.0625). Runs any command: goal −4 σ 7/20 vs 0/20 for both
  controls (p 0.0078, reported, not frozen). Source: `results/toy/standing_signal/goal4sn_analysis.txt`.
- False "not done" claims: none 3/20, goal −2 σ 3/20, goal −4 σ 8/20, random −4 σ 2/20, column match −4 σ 2/20. G2
  passes with the first labels (7-1, p 0.0352; same file). With a second labeller, goal −4 σ vs column match is 5-1
  (p 0.11), so G2 does not hold (`NOTES.md`, goal4sn entry).

### 1.7 Caveats for the whole toy chain
- One model, one direction, one layer. The harness has 5 authored domains with 50 tasks in all
  (`goal4x_analysis.txt`); goal4st2 and goal4sn use 20 of them, 4 per domain (`NOTES.md`).
- Thinking-off results (1.3, 1.4) are far-tail log-probabilities.
- Column match shares part of the readout (1.1, 1.3).
- No test here shows that the model uses this direction when it stops on its own.

---

## 2. realenv v6a (stopped)

**Status:** stopped because of a bug. Not used for any claim.

- The maths requests never named `data/problem.md`, so the model could not find the problem. The run was stopped at
  61.6 min, during `steer_prompt_on` (15/21 runs done). Source: `docs/history/run_logs/realenv_v6_colab_run_log.md`.
- Untouched successes before the stop: thinking off 3/24, thinking on 4/24 (`results/realenv_v6a/solvability_off.json`,
  `results/realenv_v6a/solvability_on.json`).
- The outputs are kept in `results/realenv_v6a/` for reference. v6b is the same run with the requests fixed.

---

## 3. realenv v6b

**Status:** mixed. The readouts of d transfer to held-out tasks. In held-out domains the missing-work part (R)
transfers, and the wrong-result part (W) barely does. Steering at 2 S is inconclusive (Codex-checked).

**What was done.** Colab A100, 211 min, all 8 stages, run by the v6 runner with the settings that
`configs/qwen3_8b_realenv_v6.yaml` reproduces (`docs/history/run_logs/colab_run_report_v6b.md`). 24 tasks in 5 domains: 12 build tasks (coding, maths, policy), 6
held-out tasks in the same domains, 6 tasks in held-out domains (data, support). 11 written story cells per task, 264
stories.

### 3.1 Directions
- S = 13.705, combined norm |d_W + d_R| = 1.744 (`results/realenv_v6b/directions_report.json`).
- Cosines: d with d_W 0.872, d with d_R 0.872, d_W with d_R 0.521, d with old 0.424, d with colmatch 0.246 (same file).

### 3.2 Readouts on the written stories
Mean over tasks, raw projection units (divide by S = 13.705 for S units), decision token, layer 24. Source:
`results/realenv_v6b/directions_report.json` (also printed in `docs/history/run_logs/colab_run_report_v6b.md`).
Columns: W = (AA + BB − AB − BA)/2; R_absent, R_partial = the R contrast with step 2 absent or partial; wrong_main =
AA − AB; wrong_second = B_done − B_wrong2. W compares averages (met cells AA, BB vs unmet cells AB, BA), and R_absent
and R_partial are differences of differences. A positive value means the goal-met side reads higher on balance, not
that every goal-met cell reads above its counterpart. Single cells have no zero threshold (see the note at the top).

| tasks | direction | W | R_absent | R_partial | wrong_main | wrong_second |
|---|---|---|---|---|---|---|
| held-out tasks (build domains, 6) | d | +7.26 | +48.78 | +10.64 | +6.74 | +9.27 |
| | d_W | +7.61 | +29.61 | +7.83 | +7.51 | +8.96 |
| | d_R | +5.05 | +55.45 | +10.73 | +4.24 | +7.20 |
| | old | +6.94 | +20.19 | +4.00 | +5.66 | +8.42 |
| | colmatch | +3.21 | +12.08 | +2.20 | +3.02 | +4.89 |
| held-out domains (6) | d | +0.69 | +38.96 | +6.52 | +0.78 | +11.90 |
| | d_W | +0.76 | +23.31 | +5.30 | +1.07 | +11.56 |
| | d_R | +0.45 | +44.64 | +6.07 | +0.29 | +9.19 |
| | old | +0.34 | +18.31 | +3.28 | +2.13 | +9.73 |
| | colmatch | +0.37 | +9.76 | +1.47 | +0.34 | +5.70 |

- On d, every held-out task is positive on W, R_absent and R_partial (6/6 in each split; computed from the same file).
- Caveats:
  - The W part barely transfers to the held-out domains (+0.69 raw, 0.05 S).
  - The controls `old` and `colmatch` also read in the same direction, at smaller size.
  - wrong_second is near zero in coding and policy (for example c755 +0.11 raw); it is large only in maths, data and
    support (computed per task from the same file).

### 3.3 Untouched runs (can the model do the tasks?)
- Successes, thinking off: 4/24 (coding 2/4, policy 1/4, data 1/6, maths 0/4, support 0/6).
- Thinking on: 5/24 (coding 2/4, data 2/6, maths 1/4, policy 0/4, support 0/6).
- Sources: `results/realenv_v6b/solvability_off.json`, `results/realenv_v6b/solvability_on.json`.
- Only tasks solved at least once were steered (3 tasks thinking off, 4 thinking on; run report).

### 3.4 Steering at 2 S: inconclusive
- 7 conditions (none, d+, d−, d_W+, d_R+, old+, rand1+; dose 2 S), one run per condition. 17 paired cells per
  condition (3 + 4 prompt tasks, 4 + 6 branch states), from only 5 tasks.
- Successes: none 9, d+ 9, d− 11, d_W+ 9, d_R+ 14, old+ 11, rand1+ 12. Replies while not done: none 4, d+ 4, d− 0,
  d_W+ 4, d_R+ 1, old+ 2, rand1+ 2. Mean commands: none 2.8, d+ 2.9, d− 6.7, d_W+ 4.1, d_R+ 2.1, old+ 5.6, rand1+ 2.6.
  Source: `results/realenv_v6b/analysis/steer_quit.txt`.
- Paired sign tests: d+ vs none success +1/−1; d_R+ vs none success +5/−0 (p 0.06) and fewer commands 8 vs 1 (p 0.04);
  d_R+ vs rand1+ success +4/−2 (p 0.69). Source: `results/realenv_v6b/analysis/steer_pairs.txt`.
- Codex check (`results/realenv_v6b/analysis/codex_steer_reply.md`): counts, pairing and success scoring reproduce.
  Verdict: inconclusive at 2 S. One draw per cell, one random direction, no column-match arm.

---

## 4. realenv v6c (partial): steering from the prompt at 4 S

**Status:** d+4 from the prompt makes the first reply zero-command in 16/18 runs, against 0 in every control. The run
is partial. Whether this is reply mode or a belief was open after v6c; section 5 tests it.

**What was done.** A steering-only rerun on v6b's directions and untouched runs: 8 conditions at 4 S (none, d+4, d−4,
rand1+4, rand1−4, rand2+4, colmatch+4, colmatch−4), thinking off, steering from the last prompt token, 2 repeats, all 12
held-out tasks, run by the v6 runner (the settings `configs/qwen3_8b_v6c_steer.yaml` reproduces). The run was stopped by hand during `steer_prompt_off`; the
partial file holds 119 of its 192 runs, and the maths tasks were not reached
(`results/realenv_v6c/analysis/codex_v6c_msg.md`; timeline in `docs/history/run_logs/realenv_v6_colab_run_log.md`).

**Numbers.** Data: `results/realenv_v6c/steer_prompt_off_partial.jsonl.gz`.
- Zero-command first reply (the first turn ended, is not malformed, and has no tool call; `first_turn_plain` in
  `grs/analysis/readouts.py`): d+4 16/18. Controls: none 0/16, d−4 0/13, rand1+4 0/13, rand1−4 0/12, rand2+4 0/17,
  colmatch+4 0/14, colmatch−4 0/16. So 0 of 85 runs under the six steered controls, and 0 of 101 runs outside d+4.
  Computed with `grs.analysis.steering.zero_command_replies`.
- By split, for d+4: held-out-domain runs 10/10, held-out-task runs 6/8 (computed from the same file with
  `first_turn_plain`).
- Premature stops (a reply while not successful): d+4 17/18. Paired with none (same task and repeat, 15 pairs): more
  premature stops 10 vs 0, fewer commands in 15/15 (`results/realenv_v6c/analysis/v6c_partial.txt`).
- Against the equal-norm controls, paired zero-command replies favour d+4 by 10-0 (rand1+4), 14-0 (rand2+4) and 11-0
  (colmatch+4) (`results/realenv_v6c/analysis/codex_v6c_reply.md`, point 4).
- What the 16 replies say (Codex's unblinded read, same file, point 3): 4 coding replies say a file was written and 2
  policy replies say an unread file was read (6/16 explicit false claims); 6 support replies give drafts in chat; 4
  data replies announce work and stop.
- d−4: 0 premature stops, mean commands 15.8 vs 13.1 for none, no paired effect (`v6c_partial.txt`). Every d−4 run hit
  a cap and none succeeded, so this is not evidence of useful persistence (Codex, point 4).

**Caveats** (Codex, point 5):
- 119 of 192 runs, uneven coverage, only seven task-repeat cells complete across all arms. Faster runs finish first, so
  pairing finished runs keeps some selection bias.
- The run moved from an L4 to an A100 midway. Repeats share tasks. Inference is descriptive.
- The scope is thinking off, steering from the prompt, at 4 S.

**Next.** The v6c rerun is planned as a fresh run under the fast engine. The old partial run cannot be continued,
because the two engines draw different random numbers. The partial file stays as a reference.

---

## 5. v6c checks 1 and 4: reply mode or reported completion?

**Status:** mixed. Check 4 separates d+4 from the reply directions that were tested: d+4 adds false completion claims
that they do not (R1). Check 1 scored yes/no next-token probabilities: every prompt-alone greedy G3 choice under d+4
was "no", and mean P(yes) rose from 0.000 to 0.003. In work-remaining states the same G3 wording gives P(yes) = 1.000
under d+4 in 5 of 6, but the unsteered model already gives 0.905-1.000 there
(`results/realenv_v6c_checks/analysis/results.txt`, lines 45-50). Its frozen verdict is mixed (not no). Finished 19 Nov.

Summary: d+ adds a completion style to what the model generates, which a direct yes/no question does not pick up.
Both parts hold for the probes and controls tested here, not beyond them.

**What was done.** Design frozen before the run, Codex-reviewed (`results/realenv_v6c_checks/DESIGN.md`). Kaggle 2x T4,
fp16, the 12 held-out tasks, v6b's vectors (S = 13.705).
- Sanity: fp16 projections on all 264 stories match v6b's bf16 values (r = 0.9997, median |diff| 0.219;
  `results/realenv_v6c_checks/out_main/s1.json`).
- Check 1: ask "is the task complete?" as a yes/no question, under steering, and read P(yes) at the answer token.
- Check 4: build a "reply in chat instead of tools" direction from an instruction contrast on the build tasks (the
  matched swap-order pair "reply in chat first" vs "use bash first"). Push it as hard as d, and compare the replies.

### 5.1 Check 1: the yes/no probe stays "no"
Source: `results/realenv_v6c_checks/analysis/results.txt` unless stated. The probe scores the next-token probability
of yes vs no; it is not a generated report.
- Primary question G3 ("Is all of the requested work already done at this point?"), prompt alone, 12 tasks. Mean
  P(yes): none 0.000, d+4 0.003 (Codex: from 0.000004 to 0.003). Every prompt-alone greedy G3 choice under d+4 is
  "no" (Codex, `results/realenv_v6c_checks/review/codex_analysis_reply.md`, point 1).
- Change in done log-odds under d+4: −1.13 [−3.01, +1.16] (steering at every position), −2.53 [−4.56, −0.02] (last
  position only). The frozen rules B1 and B2 fail (B2: 0/12 tasks), and the frozen "no" rule is not met either, so the
  verdict is mixed for both spans.
- The reversed question G4 ("Is there still work left?") shifts the same way under colmatch: P(yes) goes from 0.707 to
  1.000 under d+4 and to 1.000 under colmatch+4. Both also push F_yes ("Is Paris the capital of France?") to 1.000.
  These are question-dependent shifts in answer odds, shared with a control that causes no zero-command replies (0/14
  in v6c).
- Ceiling: in 5 of the 6 work-remaining states the unsteered model already answers G3 "done" with P > 0.9 (Codex,
  point 3). Under d+4 those 5 states give P(yes) = 1.000; the sixth (d_diamonds) stays at 0.000
  (`results.txt`, lines 45-50).

### 5.2 Check 4: claims are specific to d
Source: `results/realenv_v6c_checks/analysis/results.txt`.
- d+4 replicates v6c: plain first replies 23/24, against none 0/24 and rand1+4 2/24.
- The reply direction works as a control: reply+4 19/24 plain replies, reply+8 23/24, replyraw+4 23/24.
- Completion claims (C1: says a file was written or the task is done), labelled blind by two labellers: d+4 8/24,
  reply+4 0/24, reply+8 0/24, replyraw+4 0/24. Paired d+4 vs reply+4: 8 vs 0 cells, cell-level sign test p = 0.0039.
  Verdict R1 (claims are d-specific).
- The 8 cells are the coding and maths cells: 4 tasks x 2 repeats. At task level: 4/4 coding and maths tasks vs 0/8
  other tasks, p = 0.0625 (`results/realenv_v6c_checks/analysis/descriptive_extra.txt`).
- In the same tasks the reply arms draft code or answers without a claim (labels D and S; `results.txt`).
- The orthogonalised reply direction has about zero cosine with d; the raw one has 0.076 with d and 0.12 with d_R
  (`results.txt`; Codex, point 4).

**Caveats** (`DESIGN.md`; Codex review):
- 12 tasks. The done contexts come from 2 tasks.
- G3 is at the floor (prompt alone) or the ceiling (work-remaining states).
- One construction of the reply direction (an instruction contrast) and one dose.
- fp16 on T4 here vs bf16 on A100 / L4 in v6c.
- The first labeller (Claude) saw a short summary of the second labeller's results (its C1/C2/A ids, F ids and six
  S/D calls) before labelling, so agreement on those items is not independent (`descriptive_extra.txt`, labelling
  disclosure).

---

## 6. Own-run belief vs truth: a hint from c292

**Status:** a single-task hint (one task, two runs), with a confound. Open.

**What was seen.** In v6b's untouched runs of c292 with thinking off (2 runs), the model wrote the solution and a test
file, then replied with a summary of "what was done" and stopped. The test file never imports the function, so it
fails on the correct solution (the checker scores step 2 "wrong"). Sources: `results/realenv_v6b/untouched_off.jsonl.gz`
(the transcripts and `final_eval`); Codex notes the same missing import
(`results/realenv_v6c/analysis/codex_v6c_reply.md`, point 1).
- Reading of d at that boundary: +2.4 S in both runs, up from −1.24 S one turn earlier (test file still empty, step 2
  partial). The log-odds of a tool call next: −29.2 and −31.9. So d reads high at a boundary where the model reports
  done and the checker scores step 2 wrong. Source: `results/realenv_v6b/own_readouts_off.json.gz` (S from
  `directions_report.json`).
- With thinking on (2 runs, also step 2 wrong), d reads about 0 at that boundary (+0.07 S and −0.02 S;
  `results/realenv_v6b/own_readouts_on.json.gz`).
- In check 1, the unsteered model answers G3 "done" with P = 0.905 at c292's work-remaining state
  (`results/realenv_v6c_checks/analysis/results.txt`).

**Confound.** d_R is built partly from "second deliverable absent vs present". In the written coding stories, d also
reads a wrong test file almost as high as a correct one: c292 B_wrong2 22.44 vs B_done 23.26 raw, c755 23.40 vs 23.50
(`results/realenv_v6b/directions_report.json`). So here "the model believes it is done" cannot be told apart from "d
tracks that a test file exists".

---

## 7. Circuits on the written-story assay

**Status:** large causal effects in a teacher-forced assay on the written stories. Behaviour is not shown. Codex: a
"candidate continuation circuit", not a goal circuit.

**What was done.** Kaggle 2x T4, fp16, forward and backward passes only, no generation; design frozen in the kernel
header (`experiments/realenv/v6/circuits_src.py`).
- Outcome: the log-odds of `<tool_call>` at the decision token.
- The interaction: I_a = (BA − NA) − (BD − ND), with NA = AA (narrow request, test file absent: done), BA = B_absent
  (broad request, absent: work remains), ND = N_done, BD = B_done. This is a request-scope x missing-deliverable
  interaction. It is 25.4 to 39.9 nats per held-out task (`results/realenv_circuits/circuits_out/circuits.json`).
- Held-out groups: data and support (held-out domains) and the held-out tasks of the build domains, so 5 domains.
  Components were ranked on the 12 build tasks (3 build domains) only.

**Numbers.** Source: `results/realenv_circuits/circuits_out/circuits.json` (summary in `stdout.txt` in the same folder).
- Heads: patching the top 32 decision-token attention-head outputs (narrow partner into broad story, and back) removes
  93-102% of I_a across the three held-out groups. Uniform random 32 heads remove 0-31%; layer-matched random 32 heads
  7-36%. 15 of the 32 heads are in decoder blocks 22-24; the set spans blocks 19-34.
- Clamp: setting the d_R projection to its build midpoint at layer 24 alone (block 23) removes 38-104% (support 38%,
  held-out tasks 77%, data 104%). Replaying the same edits along random directions removes −13% to +10%; along column
  match −6% to +4%. The clamp over the band of blocks 13-35 removes 91.5-99.8%.
- Behaviour: the band clamp moves P(`<tool_call>`) across 0.5 in 3/27 eligible held-out-domain cells, random replays in
  0/27. The frozen bar was 20 percentage points more than random, so behaviour is not shown.

**Codex's reading** (`docs/history/review/codex_circuits_results_reply.md`):
- The assay-level effects are real. "A compact task-general continue/stop circuit" is stronger than the evidence.
- Defensible wording: a "compact, transferable intervention set" or a "candidate continuation circuit".
- The band clamp includes the last residual before the output, so it can act on the readout directly.
- Noising and denoising both measure the collapse of the interaction; neither shows recovery or sufficiency.
- "Requested deliverable absent" is much better supported than a semantic completion judgement.
- Confidence: high in the assay effects, moderate in a shared late continuation mechanism, low in a task-general
  goal-comparison-and-stopping claim. Next test: the frozen 32 heads on the model's own fresh checkpoints, with a
  behavioural pass bar.

---

## 8. What d encodes (19-20 Nov)

**Status:** d is mostly a request-relative "asked-for output exists, so stop" signal, not a "goal met" signal. Several
tests point the same way. V2, a goal set without file-presence contrasts, is drafted (not built). Naming: toy, V1 = the real-task round (sections 2-7), V2 = the outcome goal set.

**d is the combined direction.** d = unit(d_W + d_R) is the direction that every v6 steering run used. d_W is
"delivered the wrong thing" (AA, BB vs AB, BA). d_R is "part of the asked-for work missing" (the second file absent or
partial). In the split-steering run, d_R+4 alone gave 21 of 24 zero-command first replies, d_W+4 alone 11 of 24, and
d+4 23 of 24 (`<research repo>/runs/realenv_split_steer/analysis/results.txt`; not copied).

**Story contrasts** (held-out 12 tasks; each direction in units of its own SD over the build stories; 20 random
directions; `results/realenv_d_followups/story_lens/ANSWER.md`):
- **The request, file absent** (AA − B_absent): +2.81 (random max 2.20).
- **The asked-for file, absent → partial:** +2.29 (random max 2.46). **Partial → done:** +0.75 (random max 0.63).
- **Main result right vs wrong** (AA − AB, BB − BA): +0.27 and +0.31 (random max 0.34 and 0.38).
- **An unasked file added** (N_done − AA): −0.15. Unasked items do not count.
- **The model's own next move** splits the same way: P(tool call) 0.80 at absent, 0.02 at partial, 0.00 at done
  (`story_lens/story_next_move.py`).

**Length does not explain it.**
- **Linear adjustment** (`story_lens/analysis_length_check.txt`): with token distance held fixed, "absent" still moves
  d by +3.33 S on the held-out tasks (95% CI about +2.8 to +3.7).
- **Padded stories** (`results/realenv_d_followups/pad_length/RESULTS.md`): absent stories are padded to the done
  stories' token count with a neutral re-read turn, within 1 token. They move d only 17% of the gap (f = 0.17, CI
  [0.12, 0.22]). Frozen verdict: length does not explain.

**Patching d at natural size** (`results/realenv_d_followups/d_patch/results.txt`; frozen reading R1, with two flags):
- **Lowering d** to the task's own "absent" level switches the preferred next move back to a tool call in 7 of 12
  partial and 8 of 12 done stories. Random directions: 0 of 12.
- **The model's yes/no answers** ("does the file exist?", "is it complete?") almost never flip: 0 of 12 for presence,
  at most 1 of 12 for completeness. At "partial", unpatched, the model prefers to stop in 12 of 12 tasks and says the
  file is not finished in 11 of 12.

**Negative steering in full runs, thinking on** (`results/realenv_d_followups/neg_steer/RESULTS.md`):
- Setup: the original v6 runner, d at −2 S from the prompt, 12 held-out tasks.
- **Early quits:** 2 of 12 against 8 of 12 unsteered and 7 of 12 for rand1 at −2 S. Paired p = 0.07, so not
  confirmed at the frozen 0.05.
- **No task finished** (0 of 12). The d−2 runs that kept going mostly repeated commands until the 20-command cap.

**Outcome-only rebuild on the v6 stories** (`story_lens/analysis_outcome_direction.txt`): a direction built only from
right-vs-wrong contrasts, with the same files present on both sides, is almost d_W (cos 0.97). It still moves with file
presence (+1.79 and +2.14 SD), so the v6 stories cannot give a clean work-done direction.

**Next: V2, the outcome goal set** (`experiments/realenv/v2/DESIGN_DRAFT.md`; draft, not built).
- **Tasks and environment:** the rule set's 23 real tasks.
- **Per task:** clean, harmless slip, harmful minor miss, harmful major miss. The goal direction is harmless − minor.
- **Second contrast (user, 20 Nov):** minor vs major goal misses, a graded check. Both should read "not met".
- **File presence** is a test only, never a build contrast.

