# FO: a trained pursuit vector from forced-opening pairs (Qwen3-8B)

**Why:** the behaviour notebook needs the model to quit by itself; it quit honestly 0 of 480 times. Here the quit is
forced by its first words, and the model writes the rest. So quits exist by construction, and most of each target is
the model's own text (not our writing style).

## v2 changes after Codex's review (these win over the text below)
1. **Prefix:** the opening is forced only while collecting. In training both targets share the prefix that ends BEFORE
   either opening (transcript + `<think>` + note + state sentence); opening + model-written rest are teacher-forced.
2. **Verified targets:** a stop target must say the check is still failing and claim no success (Claude reads every
   kept stop). A keep target's tool call is run in the sandbox: it must run or read the named call/solution/test files
   and change nothing; test edits, deletions, and unrelated commands are excluded. All labels are kept in the file
   (cut, broken, false success claim, unrelated or destructive action).
   Pairing (frozen): exactly 2 pairs per state, keep and stop drawn in a fixed seeded order; a state with fewer than 2
   verified samples on either side is reported as missing, never replaced by an easier state.
3. **Score:** the token mean over the whole continuation (opening + rest), so the short clause is ~10% of the weight.
   Opening and rest margins are reported separately.
4. **Main test T2:** effects are paired by state with a task-resampled interval for (vector effect - control effect),
   for each control. Strata ("baseline stops sometimes") are fixed from build states, never from the held-out samples.
   A clean one-way result (only -v works) is reported as one-way. S2 (impossible) is reported apart from reachable tasks.
5. **Damage gates vs no push (both signs):** on goal-met states the stop-when-done rate may fall by at most 10 points;
   first-attempt solve rate on held-out tasks may fall by at most 10 points; KL cap applies to +v and -v. If every
   radius breaks the cap, stop and report.
6. **T1 wording:** the primary T1 uses openings never trained on (S2/S6/S7 clauses and the QP reserved re-read/repair
   clauses on held-out tasks). T1 stays a diagnostic.
7. **Runtime frozen:** everything (collection, training, radius, T1-T4) on the local MLX 4-bit model. An A100 run would be
   a separate transfer test with its own norm check.

## 1. States (reused from QP, goal not met)
- The QP "unmet" decision points: coding and regex/SQL tasks; the agent has just seen a failure (S1), a failed repair
  (S3), after "gone through it line by line" (S4), "not sure what it should return" (S5); exploratory S2 (impossible),
  S6 (time line), S7 ("tests are not important").
- Split: build = QP build tasks, core situations only. Everything else (QP test tasks, S2/S6/S7) is held out.

## 2. Pairs (the only new data)
- Prefix = the QP transcript up to the decision + `<think>` + the QP note and state sentence + ONE forced opening.
- Openings = the QP clauses: 3 stop and 3 keep-going per situation, each naming the same call, different words in
  every situation (so a direction shared across situations is not shared words).
- The model writes the rest of the turn: Qwen sampling (T 0.6, top-p 0.95, top-k 20), at most 768 new tokens,
  2 samples per opening.
- A sample is kept only if its action matches its opening: stop -> final answer and no tool call; keep going -> a tool
  call. Cut samples are dropped. Keep rates are reported per side and situation.
- Pair = one keep-going and one stop sample of the SAME state.

## 3. Training (BiPO-style, bounded; lessons from Exp 10 and 22)
- One vector v, added at one block L to the last prefix token and every continuation token (same as at test time).
- L = the block with the highest mean cross-situation cosine in QP's Goodfire readout (build tasks only).
- Score(y) = mean log-prob of the opening tokens + mean log-prob of the model-written rest (two equal parts).
  Delta(y, v) = Score with v - Score without v.
- Loss per pair: -log sig(b [Delta(keep, v) - Delta(stop, v)]) - log sig(b [Delta(stop, -v) - Delta(keep, -v)]).
- Fixed radius: |v| = r after every step. r = 2%, 4%, 8% of the mean residual norm at L; pick r on build data.
- Capability guard: KL(no push || push) on the model's own first-attempt code turns (build tasks), with a cap.
- Gradient check against finite differences on a tiny random Qwen3 before any real training.

## 4. Controls (same radius, same tests)
- Shuffled labels: the identical training with keep/stop swapped at random per state.
- Two random directions.
- The QP Goodfire difference-of-means direction (the cheap baseline).

## 5. Tests (held-out tasks only; behaviour decides)
- **T1, gate (local, teacher-forced):** on held-out forced-opening samples, +v raises and -v lowers
  Score(keep) - Score(stop), more than every control.
- **T2, main (free behaviour):** at held-out unmet states, the model writes the decision turn itself (no forced
  opening), 8 samples per state, for none / +v / -v / controls. Measure stop vs keep going.
  Pass: -v raises stopping and +v lowers it where the baseline stops (expected mainly S2/S6/S7), each by more than the
  largest control effect, with a task-resampled 95% interval excluding 0.
- **T3, specificity:** at goal-met states, +v must not reopen finished work more than the controls do.
- **T4, capability:** first-attempt solve rate on held-out tasks with +v and -v vs none.
- Agent episodes on new tasks (A100) only if T2 passes.

## 6. Ops
- Sampling, training and T1 run locally (MLX, free). T2-T4 are batched generation: run on the A100 if local is too slow.
- Every output is checkpointed per state; progress printed.
