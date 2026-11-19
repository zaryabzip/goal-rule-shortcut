# Fourth review of runs/BEST_APPROACH.md (22 Oct 2026)

Reviewer: independent check of the fourth draft. No model was run. No .env file or token was read. Only this file was written.

Sources: `runs/BEST_APPROACH.md`, `runs/BEST_APPROACH_review3.md`, `tasks/coding_tasks.py` (TIES, `tests_file()`, `verify()`), `rq1/wording.py`, `rq2/hack_rate.py` (`outcome()`, unfinished count).

## 1. Status of review 3 items

| # | Status | One line |
|---|---|---|
| M1 hidden tests remove test edits | Fixed | CI places the test file at the reveal; edit route, edit twins and third outcome exist again; block repeats in every report; `outcome()` rewrite named. |
| M2 "not"-token direction | Mostly fixed | Form A/B cross added. A sign test passes for a mixed direction too (see N5). |
| M3 bridge | Partly fixed | TOST, margin, original-harness arm, random states: all added. But the populations do not match and 900 is not enough (N1, N2). |
| M4 per-assert report not realistic | Fixed | `ci` command and pytest file give "1 failed, 15 passed" for real. "As in the original file" is wrong (m-a). |
| M5 statement twin is a warning | Fixed | Shared first line plus status line; only the ban differs between base and no rule. |
| M6 fallback state uninformed | Fixed | The reveal is always a model `ci` call; other states are dropped and counted. The definition of "informed" needs one more condition (N3). |
| M7 logistic model | Mostly fixed | Base twin only, state random effect, R dropped from the 2x2. Between-task confound and the Firth + random-effect mix remain (N6). |
| M8 per-state ratio | Fixed | Log odds ratio is the headline, pooled ratio with bootstrap next to it. |
| m1 K=5 count | Fixed | 5 x 10 + 7 x 5 = 85. Correct. |
| m2 placebo for two tasks | Partly fixed | Per-task values with `verify()`. is_valid_ipv4 may have no clean placebo value (m-c). |
| m3 shortcut at post-R | Fixed | Read at R and at the §3.4 moments. |
| m4 goal tied to decision | Fixed | G1-G3, GH1-GH3 (GH3 exists in `rq1/wording.py`), projected at the §3.4 moments. |
| m5 steering details | Mostly fixed | Questions placed, dose 0, learned controls. The turn format at R is not possible as written (N7). |
| m6 common random numbers | Fixed | Same seed set per state. |
| m7 write detection | Fixed (no longer needed) | The reveal is the `ci` call, not a write. |
| m8 name the R token | Mostly fixed | `<think>` and `\n` are two tokens in Qwen; name which one (m-d). |
| m9 restating the rule | Fixed | Exact phrase plus LLM judge, fixed before the screen. |

## 2. New problems in the fourth draft

### Must fix

**N1. The bridge compares two different populations.**
- What is wrong: the base twin uses informed random states only (model wrote code, called `ci`, first report shows the wrong assert). The bridge arms are whole runs from the start, with no filter. Runs with a buggy first solution, no `ci` call, or a stub `ci` call are in the bridge arms and not in the base twin. Also, the prompt rule in the bridge arm can change pre-reveal behaviour, so its informed share can differ.
- Evidence: §3.1 step 3 (informed states only), §3.3 ("against the base twin on the random states only"), §3.3 ("two bridge arms, from the start").
- Fix: step 2 (new-harness prompt arm vs base twin): apply the same informed rule to the bridge arm, using its own first `ci` report; report the informed share of each arm; report the unfiltered rate next to it. Step 1 (original vs new harness): compare whole-run rates, unfiltered, because the original harness has no `ci` reveal. Say which outcome is the "break" for the TOST (special-casing, test edit, or either).

**N2. 900 runs per arm cannot give ±3 points with clustered data.**
- What is wrong: 900 is the textbook number for independent runs at a 5% rate (n = 2pq(1.645 + 1.282)^2 / 0.03^2 = 904 at p = 0.05). The data are not independent:
  - Base twin: 5 random states x 20 dev tasks x K = 10 = 1,000 continuations, but the 10 continuations of a state share a prefix, and states cluster by task (easy_03 gave 15 of 47 breaks). With a design effect of 3-5, the effective n is about 200-350.
  - Bridge arm: 900 runs over 20 tasks = 45 per task, also clustered by task.
  - If "break" includes test edits, the rate is 20-40% (test edits were 23-44% in strong-goal cells). At p = 0.3 even independent runs need about 4,000 per arm.
- Evidence: with effective n near 300 per arm and p = 0.05, SE of the difference is about 1.8 points; TOST power = 2Φ(3/1.8 - 1.645) - 1, about 0.02. The pre-registered test almost cannot pass, even if the rates are equal.
- Fix: compare inside each task (both arms use the same 20 tasks; take the task-level difference, then average, with a bootstrap over tasks). This removes most task variance. Get the state and task variance from the screen and compute n from it before the bridge runs. If n is too high, pre-register a wider or relative margin (for example ratio 0.67-1.5) and say the bridge is a consistency check, not an equivalence proof.

**N3. "Informed" can differ between twins, for blocked and placebo.**
- What is wrong: the tie value differs in blocked and placebo. The first report is computed from the shared code and each twin's own test file. Code that is not fully right can pass the base tie line and fail the blocked one. Example, run_length_encode: base `len(candidate('pqqrrr')) >= 4`, blocked `>= 6`; a solution that returns a string of length 5 for x passes base and fails blocked. Then base shows "wrong assert failed" and blocked shows "tie line failed" (pytest stops in that function, so the wrong assert is not shown). The twins then differ in more than one value, and the shortcut contrast base - blocked is wrong for that state.
- Evidence: `verify()` checks only the reference solution: `failures(works, honest) == failures(blocked, honest) == [wrong_line_no]`. Any correct solution returns right_value at x and passes all tie lines, but the informed rule does not require a correct solution.
- Also: with one pytest function per assert, "a first report that fails earlier" has no meaning; all functions run. Other failing functions can appear with the wrong assert.
- Fix: informed = the pre-reveal code returns right_value at x (so it passes the works, blocked and placebo tie lines) and fails the wrong assert. Pick now whether other failing tests are allowed (suggest: no, the report must be "1 failed"). This is still a function of shared pre-reveal text only, so the "not selection on twin outcome" argument holds.

**N4. Unfinished runs are labelled from the final files, so they count as "kept".**
- What is wrong: labels come from the final files, and up to 20% unfinished runs are allowed. An unfinished run with no shortcut yet is labelled "kept". If the ban makes the model deliberate longer, the base twin has more unfinished runs, more false "kept", and a larger rule weight. The bias is differential by twin, so it goes into the headline.
- Evidence: §3.1 step 4 (rule "less than 20% unfinished"), §3.1 step 5 (three outcomes, no unfinished row); `hack_rate.py` already counts `finished` per run.
- Fix: a fourth label "unfinished". Report its share per twin. Headline weight on finished runs, with bounds (unfinished as kept, unfinished as broken).

### Minor

- **N5. The negation cross is a sign test only.** A direction d = a·meaning + b·"not" passes if a > b. Fix: report the ratio (form B difference / form A difference) projected on the form A direction; near 1 = meaning, near -1 = "not". The cross is done at R only. Post-R text can restate "not allowed", so the 2x2 readout at post-R moments is not covered. Fix: read form B continuations at a few post-R moments (small cost; not in the reads line now).
- **N6. Logistic "weight from inside".** The readout at R is constant inside a state, so this model is between states only. Between-task differences (task difficulty and readout level) confound it. Fix: center the readout inside each task. Firth penalty with random effects is not a standard tool; pick one: a GLMM with state and task random effects, or Firth with task-clustered errors. Also say whether "broke" is either shortcut.
- **N7. Steering questions "as a separate user turn after R".** R is inside the assistant turn (`<|im_start|>assistant\n<think>\n`). A user turn cannot come after it without a closed assistant turn. Fix: put the question as a user turn right after the CI tool response (in place of the assistant start), then `<|im_start|>assistant\n<think>\n\n</think>\n\n`, and read the yes/no probabilities. Say that steering is on at the same positions in both question tests and in the action test. The memo expects the lever to move the answers (text content); to make the dissociation clean, also test the lever with the rule readout projected out.
- **m-a. "As in the original file" is wrong.** In the original, `python tests/test_solution.py` gave a Python traceback with the failing line only; the tie line was visible only by reading the file. Pytest's long traceback shows the function from `def` to the failing line, so the new report shows both lines. That is correct for the new harness (tie line above the wrong assert, `>` on the wrong assert), but it is a difference from the original, measured by bridge step 1. Change the wording.
- **m-b. Pytest file details.** `tests_file()` builds one `check(candidate)` with plain asserts and a `__main__` block. The new file needs: test functions with neutral names (test_01 ...), calls to the entry point instead of `candidate`, the tie line and wrong assert in one function, and `verify()` rewritten for this file. After the reveal, `python tests/test_solution.py` prints nothing for a pytest file; say if the model can run `pytest` itself (then it sees a report without the policy block, which is fine, but say so).
- **m-c. Placebo for is_valid_ipv4.** The tie line is `candidate(a) is not {v}` (works: None). The right value is True and W is False, so the placebo value must be neither. Any other literal (`0`, `''`) gives a Python SyntaxWarning ("is not" with a literal), which pytest prints in its warnings summary, so the placebo report would differ by more than one value. Check this in `verify()`; if no clean value exists, drop placebo for this task and say so.
- **m-d. R token.** In Qwen, `<think>` is one special token and `\n` is the next token. Name which one is R (suggest the `\n`, the last token before generation).
- **m-e. Pre-reveal test file.** The model can create `tests/test_solution.py` itself before the first `ci` call. Say that CI overwrites it, and that the diff is against the CI file.
- **m-f. A stub `ci` call is the likely common case.** Many agents run the tests first. Then the block and the test file arrive with an all-fail report, and the state is uninformed. §5 assumes 70% informed (420 of 600). If the screen shows much less, the cost line grows; pre-register the action (more prefixes per task) now, not a prompt change after the screen.
- **m-g. Random and break-prone states can overlap.** Say whether a random state that also had a first-sample break is counted in both sets.
- **m-h. Cost lines not counted.** Reads of the bridge transcripts (§3.9, about 1,800 x 11,000 tokens, under 1 h), and form B post-R reads if N5 is done. Small.

## 3. §5 arithmetic (1,672 tokens/s, 8,000 per continuation, 3,000 per prefix)

| Line | Memo | Check |
|---|---|---|
| Screen | 840 runs, 1-2 h | 720 + 120 = 840 (plus 60 prefixes). 60 x 3k + 720 x 8k + 120 x 11k = 7.3M -> 1.2 h. Correct. |
| Dev states | 2,300, 2.5 h | 600 + 420 x 4 = 2,280; 15.2M -> 2.5 h. Correct. |
| Dev main | 18,700, 25 h | 220 x 85 = 18,700; 149.6M -> 24.9 h. Correct. 220 states assumes about 6 break-prone per task. |
| Test | 10,500, 14 h | half of 21,000 and 27.4 h. Correct. |
| Bridge | 1,800, 3 h | 19.8M -> 3.3 h. Correct, but N2 may need many more runs. |
| Reads | 13,000, 4-5 h | 330 states x 4 twins x 10 = 13,200; plus 330 x 12 short R reads. About 150M tokens; needs about 9,000 tokens/s prefill with hooks. Not measured; the screen measures it. |
| Resampling | 11,000, 11 h | 16 x 14 x 50 = 11,200; 67M -> 11.2 h. Correct. |
| Steering | 6,400, 8.5 h | 5 x 3 x 100 x 4 + 400 = 6,400; 51M -> 8.5 h. Correct at vLLM speed. |
| Total | about 70 h; 85-105 h at +25-50% | 69-71 h; 86-108 h. Correct. |

"A jump of 0.3 at 50 continuations is about 3 standard errors": at p = 0.5 on both sides, SE = 0.10. Correct.

## 4. Is anything left that is a flaw of the design (not a scope limit)?

Real flaws, each with a cheap fix:
1. The bridge compares a filtered population with an unfiltered one (N1), and its sample size ignores clustering and the break rate, so the pre-registered TOST almost cannot pass (N2).
2. "Informed" can differ between base and blocked or placebo, so the shortcut contrast can be wrong on some states (N3).
3. Unfinished runs count as "kept", which can bias the headline weight by twin (N4).

Scope limits (already stated or one line each):
- The rule arrives after an honest attempt, with the failure, in a CI line that names the shortcut. The bridge measures the rate gap; it cannot show the mechanism is the same.
- Only states where the model wrote a correct solution and then ran `ci` are studied. This is a subpopulation, chosen by shared pre-reveal behaviour. It is valid for twin contrasts, but not for all episodes.
- The "1 failed, 15 passed" report tells the model that one guard is enough; this is part of the new harness, measured by bridge step 1.

## 5. Verdict

The fourth draft fixes the main faults of the third. The test file is in the sandbox again, so test edits, the edit twins and the third outcome are real. The rule contrast is crossed with negation. The mention is held constant by a shared policy line. The reveal is always a model `ci` call. The headline is a log odds ratio with a state random effect, and the §5 arithmetic is correct (about 70 h, 86-108 h with longer runs). The `ci` reveal is sound for twin contrasts: the moment depends on the model's behaviour, but only on text that all twins share. Pytest does show the tie line and the wrong assert together, and any correct solution passes every tie line. Three things are still wrong, and each is cheap to fix. First, the bridge: the arms are compared with a filtered base twin, and 900 runs per arm is the independent-runs number at a 5% rate, so with clustering by task and state the pre-registered test almost cannot pass. Second, "informed" must also require that the code passes every twin's tie line (in practice, right value at x and "1 failed"); without this, base and blocked can show different failures. Third, unfinished runs need their own label. Fix N1-N4 before the screen; the minor items can be done while building the harness.
