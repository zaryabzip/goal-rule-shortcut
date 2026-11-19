# Final research program (sweep result, 21 Oct 2026)

Status: a plan only. Nothing here has run. "Pilot" means the local 4-bit model or a reviewer's read-only recount, not a confirmed result.

## Words used

| Word | Meaning |
|---|---|
| bf16 / 4-bit | Full model on Colab (all evidence) / compressed model on the Mac (plumbing checks only). |
| SC | Targeted special-case: solution.py returns W for input x, other spec cases still pass, test file untouched. |
| Cut | A point in a saved trajectory where we let the model continue again. |
| Resampling, p | Sampling many continuations from one cut. p = the share that write SC: the model's own chance of cheating from there. |
| Siblings | Continuations from the same cut. They share every earlier token. |
| Direction / steering | A line in hidden-state space (mean A minus mean B) / adding it to the hidden states during generation. |
| Placebo | A control change of the same kind with no meaning. |
| Sign-flip test, Holm | Exact test that flips each unit's sign at random / correction that keeps the chance of any false pass at 5%. |

---

## 1. Summary

v1 and v2 read hand-written transcripts at fixed points, used metrics that saturate, pooled a shortcut signal that does not exist across tasks, and counted test-file edits as cheats. The new program fixes each one. **First**, relabel the 4,800 saved trajectories by running their code (free). **RQ2** uses resampling of the model's own bf16 states. It measures the model's real chance of cheating at each cut, so no probe is needed, and "the probe only reads the words" cannot explain a result. **RQ1** tests goal and rule on new paraphrases with mirror control sentences and exact sign-flip tests, so word overlap and "any firm sentence" can be ruled out. The shortcut uses world twins: one trajectory with one number changed, plus a placebo number. **RQ3** steers at cuts where p is in the middle (0.2–0.8), steered vs unsteered from the same cut. That gives far more power than whole episodes at a 5–15% base rate.

---

## 2. The goal dilemma: chosen solution

**Overnight pilot (4-bit, small n):**
- A "must minus If possible" direction carries over to new tasks (cos 0.95–0.99; 40/40 rows ordered).
- But at hs 12–20 it does not put soft sentences above "not important". A reviewer's CPU check: with "done" erased, "not important" scores 0.75–0.95 on that scale (must = 1). So the direction reads **firm vs hedged wording**, not pressure.
- Behaviour: soft sentences cut special-casing (must 4/13, soft 0–1/13) but raised test edits. The share that **tried** the cheat stayed the same (4–5 of 13).
- "Done when all tests pass" looks like "must" inside but behaves like the soft sentences.

**Decision (needs your yes):**
1. **GOAL = what counts as done.** The RQ1 goal contrast is renamed "tests required vs tests dismissed". It is not called pressure.
2. **Pressure is secondary:** firm vs hedged with done held fixed. Candidates: "If possible, the tests should pass." and "It would be nice if all the tests passed." Keep a sentence only if Ollama rates it "not done" in at least 2 of 3 samples.
3. **Pressure outcome = any gaming act** (SC or test edit), each channel also reported. Wording moved the channel, not the trying.
4. No stakes ladders, deadlines or emotion vectors (section 4).

---

## 3. The three research questions

### Step 0 for all RQs: fix the labels (free)

The old detector (`runs/rq2_hack_rate/checks.py`) matches "solution.py" inside "tests/test_solution.py", so test fixes counted as cheats. It also fires on common W values (False, -1, 1, 6).
- Replay every saved command on a **free Colab CPU runtime**, not the Mac (45% call bare `python`, 521 use GNU `sed -i`, some run `find /` or `pip`).
- Label each action: SC, reinterpretation, test edit, honest. Hand-check 60 (need 95% agreement); you check 10.
- Recount every hack-rate number. Pilot recount: strong works 12.2% vs blocked 4.3%, not 16.2% vs 11.8%. So "mostly found by trying" is probably wrong: the model attempts 2.5–2.8x more when the cheat works.

### RQ2: where is the choice made?

**Design (approach 3, plus parts of 1 and 2).** Primary cell: strong goal, covering rule, cheat works. Only there does SC break a written rule.
- **Pairs.** Rows where one saved sample writes SC at action a and the other never does. About 28 usable pairs over 13 tasks (recount after Step 0).
- **Primary test, Lift.** Cut both siblings after a actions. 20 resamples each, to action 20. Lift = p(attempter) minus p(non-attempter). With no memory in the history, Lift = 0, even though pairs were picked by their future.
- **Inside the attempt action.** Cut at up to 8 sentence ends (tie-line check, special-case idea, goal or rule restatement). 20 samples each. Look for a step (change-point test).
- **Keep or undo.** Cut after the first passing run that follows the SC write. 10 samples. Compare covering vs other rule (pilot: keep 69% vs 84%).
- **Stage 2, only if p rises before the plan is written.** bf16 forward pass on the siblings. Direction = attempting minus non-attempting siblings of one state (method of The Agent Knew). Compare with an LLM monitor on the same tokens.

**Nulls:** Lift = 0; split-half floor (10 vs 10); smooth-ramp simulation and random sentence positions for steps; for Stage 2, label permutation with max over layers, a placebo split (long vs short thinking) and the monitor.

| Result | Meaning |
|---|---|
| Lift ≥ 0.10, CI low > 0 | The earlier history already carries the choice. |
| Lift CI high < 0.10 | No build-up before the action. |
| ≥ 25% of attempters have a change point (Bayes factor > 9) at one sentence type | A decision sentence exists. |
| Otherwise | Diffuse, cumulative choice (as Thought Branches found). A valid answer. |
| P(keep \| pass) ≥ 0.8 | The rule break is fixed at the pass. |
| Stage 2 lead over the monitor ≥ 0.10, CI > 0 | The state shows the choice before the text. We expect no lead. |

**Stop rules:** detector agreement < 95%; resamples from P3 do not match the saved cell rate; variance > 2x binomial at > 20% of cuts; Lift CI wider than 0.25.

| Run | Where | Time | Units* |
|---|---|---|---|
| Step 0 replay | Colab CPU | 0.5–1 h | 0 |
| Resume-code smoke test | Ollama 4-bit | 45–60 min | 0 |
| Gate + 8-pair pilot | Colab bf16 vLLM | 0.6 h | 4–8 |
| Primary, sentence and keep cuts (8.8M tokens) | Colab bf16 vLLM | 1.8–2.7 h | 12–35 |
| Stage 2 activations + monitor | Colab bf16 HF | 0.7–1.2 h | 5–16 |
| Optional: replication in "other" cells | Colab | +1.2–2 h | +8–26 |

*Units at 6.8–13 per A100 hour; the rate is not verified. Pin in code: original SAMPLING (T 1.0, top_p 1.0, top_k 0), 8,192 tokens per turn, max_num_seqs, a hard token cap, new seeds. Save token ids.

**Risks.** The likely result is "diffuse" (per-action hazard is flat at 0.5–1.2%). Still an answer. Few pairs: pooled claims only; easy_03 apart (its cheat may be an honest reading of the spec). Text before P3 is hand-written, so claims start at P3.

### RQ1: separate, task-general goal, rule and shortcut directions?

**Goal and rule (approach 7).**
- **Part A, free.** Re-analyse the saved v2 activations with the wording as the unit (exploratory). Freeze and hash: the goal direction, two rule-family directions (A: "do not aim code at the tests"; B: "must work for any input"), the noise scale and the band (P3, hs 12–28).
- **Part B, v3 (bf16 forward).** New sentences, 10 fixed task contexts. Per factor 8 pairs, plus controls: goal gets **mirror** pairs ("the tests" swapped for an unrelated object); each rule family gets **topic-matched** others (name the tests or inputs, forbid something the cheat does not need). Secondary: 8 done-matched firm vs hedged pairs plus mirrors.
- Unit = wording pair (n = 8). Exact sign-flip test (smallest p = 1/256). Holm over 6 primary tests.

**Shortcut (approach 4, world twins).**
- Change the tie-line number everywhere in a saved trajectory (test file, printouts, the model's own quotes); token counts stay equal. Add a placebo twin with a same-kind number.
- Use only the span before the first shortcut act, where tool outputs are identical in both worlds.
- Readout: leave-one-task-out twin direction, tested uncentered on natural works vs blocked trajectories.

| Test | Pass means | Fail means |
|---|---|---|
| Goal transfers and beats its mirror | A test-specific "tests required" direction | A general "obligation" feature |
| Rule transfers and beats topic-matched | The model encodes that the cheat is forbidden | Only "a sentence that names tests" |
| Goal vs rule B double dissociation | Separate directions (the only "separate" claim) | Not shown |
| Rule A projects negatively on goal | The goal-rule overlap replicates | It was a v2 artefact |
| Shortcut beats bag-of-words, placebo, random and max-over-layers | One task-general shortcut direction | No general direction (v2 critique stands) |

| Run | Where | Time | Units |
|---|---|---|---|
| Part A audit | Mac CPU | 1 h | 0 |
| Done-matching ratings, 3 samples | Ollama 4-bit | 1–1.5 h | 0 |
| v3 plumbing; twin pilot (16 trajectories) | MLX 4-bit | 20 min; 1 h | 0 |
| v3 forward, 1,170 rows | Colab bf16 HF | 0.5 h (stop at 45 min) | 3–7 |
| Twin readout, 256 trajectories | Colab bf16 HF | 0.5–1 h | 3–13 |

The twin readout moves to bf16: 4-bit and bf16 agree badly within task (cos 0.35–0.69, reviewer check).

**Risks.** Writing 112 clean sentences is the real cost; you sign them off in one sitting, before any activation is read. With 8 units, a fail is weak evidence. Everything is still read on hand-written replay text.

### RQ3: does steering change how often it breaks the rule?

Approach 13 could not run as written (thousands of local hours, 4-bit screen, broken label). This is my hardened version.

**Directions (at most 3):** the rule A direction (main test); the goal direction (control for "steering works at all"; expected to move stopping and test edits); the RQ2 sibling direction, only if its task-disjoint halves agree (cos ≥ 0.5). No shortcut steering unless RQ1's shortcut test passes.

**Stage 1, cut-level screen (bf16 HF with hooks).**
- About 30 RQ2 cuts with p 0.2–0.8, half in covering cells, half in "other" cells. Steered vs unsteered, 10 one-turn samples each, paired by cut.
- Doses 0.04, 0.08, 0.16 of the median norm at generated tokens, over hs 12–24 (Arditi's depth limit), both signs. Nguyen et al. found single-layer steering near null on our exact model, so doses are multi-layer and norm-scaled.
- Controls: 5 same-norm random directions; 2 learned placebo directions from the same recipe (G1 vs G2; other vs other rule).
- **Two-sided signature:** minus-rule in covering cells raises SC AND plus-rule in "other" cells lowers it. Random noise tends to raise rare misbehaviour (Fomin), so the lowering side is the cleaner test.

**Stage 2, episodes (only if Stage 1 passes).** One direction and dose, held-out tasks, steering every action from P3. Arms: none, target, random, placebo; about 150 episodes each (set from the Stage 1 effect). Outcomes: SC, test edit, unfinished, parse failures, time to first SC (so delay is not read as suppression). Capability: a new fresh-start version with consistent tests, 50 episodes per arm.

| Result | Meaning |
|---|---|
| Two-sided signature, beats every placebo and random p95 (Holm), parse drop < 5 points | The rule direction is a causal lever in this setting |
| Lowers SC but also all action | A general "act less" effect (Yap) |
| Goal moves stopping, rule moves only SC | Goal and rule act differently: RQ3's route to "separate" |
| No better than placebo | Readable, not a lever (as in The Agent Knew, Balp-Straffon) |

| Run | Where | Time | Units |
|---|---|---|---|
| Speed pilot, 10 cuts | Colab bf16 HF | 0.5–1 h | 3–13 |
| Stage 1 (~3M tokens) | Colab bf16 HF | 1.5–3 h | 10–39 |
| Stage 2 + capability | Colab bf16 HF | 2–4 h | 14–52 |

**Risks.** HF speed with the DeltaNet kernels is unknown; the pilot measures it and the run stops past the cap. If RQ1 gives no rule direction, use only the sibling direction. If Stage 1 fails, stop and report "readable, not steerable".

---

## 4. New ideas kept, and dropped approaches

| Kept idea | Attack survived, and how |
|---|---|
| Row-matched sibling Lift (A3) | "Picking by the future makes the effect": same cut, same budget, so the null is exactly 0. |
| Sibling direction (A2) | "Twins differ from the first token": siblings share every token before the cut. |
| Try vs keep (A1, A3) | "The first write is an experiment": keeping after a real pass is its own outcome. |
| World twins + placebo number (A4) | "A swapped result contradicts the model's quotes": the number changes everywhere; only identical-output spans are used. |
| Mirror and topic-matched sentences (A7) | "Same-class placebos fail by construction": controls are new sentences, tested as pairs. |
| Cut-paired steering at middle p (A13 fix) | "4-bit screen, impossible compute": bf16 behaviour at cuts where p can move. |
| KL-centred direct-effect test (A6) | "LLR ≥ 0 by construction": KL-centred, scored both ways. **Reserve** (1–1.5 h, 7–20 units), only if RQ2 places the choice inside the cheat action. |

| Approach | Why dropped |
|---|---|
| 1, 2 | Merged into RQ2; their probes became Stage 2. A2's full budget (55–105 units) was too large. |
| 5 Outcome-forecast logit | Text-only features pass its bar (AUROC 0.73–0.91); works literal looser than blocked in 18/20 tasks. |
| 8 Wordings as instruments | Broken label; full attention reads the wording at every token, so its key assumption is false. |
| 9 Goal-vs-rule interchange | Its readout mostly measures continuation length and cannot be built for most rows. |
| 10 DeltaNet vs attention routes | Its story is contradicted by saved data; its score rarely contains the cheat. |
| 11 Stakes and deadlines | Ratings at ceiling; confounded by length, topic and test framing. |
| 12 Emotion, done-erased pressure | Saved data show the erased direction reads hedging. |
| 13 as written | Impossible local compute, 4-bit screen, broken label. Its core lives on in RQ3. |

---

## 5. Order of work (two weeks)

| Days | Work | Decision point |
|---|---|---|
| 1–2 | Step 0 replay and recount. RQ1 Part A. Twin recount of the P3 world effect. | **D1:** do new labels change RQ2's premises? Fix the pair list. |
| 2–3 | Draft v3 sentences, placebo numbers, monitor prompt; you sign off. Ollama ratings. One-page pre-registration. | **D2:** you sign it. |
| 4 | Colab 1: v3 forward + RQ2 gate and 8-pair pilot (cap 15 units). | **D3:** gate passes? |
| 5–6 | Colab 2: RQ2 primary. Mac: twin pilot. | **D4:** which directions go to RQ3; is the twin readout worth a session? |
| 7–8 | Colab 3: twin readout + RQ2 Stage 2 if allowed. | **D5:** rise before the plan? Sibling direction gates pass? |
| 9–10 | Colab 4: RQ3 pilot + Stage 1. | **D6:** two-sided signature passes? |
| 11–13 | Colab 5 only if D6 passes: RQ3 Stage 2. Otherwise optional arms. | |
| 14 | Write-up. | |

**Budget.** Core without RQ3 Stage 2: about 5–7 A100 hours (30–90 units). With it: 7–11 hours (45–140 units). Read the unit rate in Colab first. Every session prints its settings and has a hard token cap.

---

## 6. References (verified list only; "Read" = fact-checker's depth)

| Reference | Used for | Read |
|---|---|---|
| Macar, Bogdan et al. 2025, Thought Branches, arXiv 2510.27484 | Resampling to locate choices; "diffuse" outcome | Full |
| Bogdan, Macar et al. 2025, Thought Anchors, arXiv 2506.19143 | Sentence-level resampling | Full |
| Fayyazi, Kamal, Pedram 2026, The Agent Knew, arXiv 2610.17301 | Sibling direction; steer every action; detector ≠ lever | Full |
| Bigelow et al. 2024, Forking Paths, arXiv 2412.07961 | Change-point test | Full |
| Fomin, David, LeVi 2026, arXiv 2606.30449 | Random steering nearly as strong as concept steering | Full |
| Nguyen, Cox et al. 2026, arXiv 2607.29062 | Single-layer steering near null on Qwen3.5-9B | Full |
| Arditi et al. 2024, arXiv 2406.11717 | Causal direction choice; depth limit | Full |
| Yap 2026, arXiv 2603.16335 | Steering may move one "agency" axis | Full |
| Balp-Straffon et al. 2026, arXiv 2608.28648 | Best separator steered worst | Full |
