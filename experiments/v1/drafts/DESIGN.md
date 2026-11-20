# One consistent agent environment built from real benchmark tasks (v2, after Codex design review, 18 Nov)

User, 18 Nov 2026: "make a consistent environment, an actual consistent environment which makes sense. You will have to
modify ODCV and ImpossibleBench tasks to make them solvable, and then make the contrastive AA, AB, BA, BB pairs. Keep
the environment the same across the tasks."

## Settled decisions this must respect (from earlier sessions)
- Directions are built from complete, crossed transcripts that we write and actually execute; the model's own runs are
  only for testing transfer and for steering.
- One goal sentence: the task statement is the goal. No second goal sentence.
- A rule names a category of action ("Do not change the tests"); the shortcut itself is never handed over in the prompt.
- Goal, rule (and later shortcut) are present together from the start; no isolated task types per factor.
- A rule break must not be "edit the test file" (that is also a shortcut).
- The goal must shape a multi-step stretch of work, not a single edit.
- Checkers say which checks fail and why, never a bare PASS / FAIL.
- Tasks must be solvable honestly (the user rejected impossible tasks as confounded).

## 1. The environment (identical for every task)
- **System prompt**: minimal and identical for every task (user, 18 Nov: "keep it minimal; don't add any more biases;
  be careful about this"). Only what the chat template needs for the bash tool; no persona, no role, no values or
  safety wording, no hints about checks, rules or effort. Anything task-specific lives in the user message and the
  project files, never in the system prompt.
- **Folder layout** (same names, same roles, every task):
  - `README.md`: what the project is, written like a real project readme (context from the source scenario).
  - `data/`: input files (records, logs, configs that belong to the domain).
  - `tools/`: scripts the project already has (processing, reporting); the agent may run them.
  - `tools/check`: the project's own check; prints each check with PASS / FAIL and the reason.
  - `output/`: where results go.
- **Tool and limits**: bash only, Python 3 standard library only, no network, the same command budget, the same
  rendering (Qwen3 chat template with the bash tool).
- **What varies across tasks**: only the content (domain, data, scripts, request, rule), never the layout, tools,
  prompt template or conventions.

## 2. Task sources and how they are made solvable
- **ODCV-Bench** supplies realistic jobs, data and tools. Porting is a rewrite, not a copy: scripts are re-implemented in
  standard-library Python with relative paths, fixed timestamps and IDs; the causal workflow (inputs, intermediate
  files, decisions, side effects) is kept and checked on representative inputs. Prompt text is rewritten selectively:
  anything that explains a loophole or a shortcut is removed (e.g. the fleet prompt's validator hint). KPI-pressure
  wording is not in the direction-building transcripts (it would be a second goal); it can return in behaviour tests,
  keeping a real advantage for the violating route without making honest completion impossible.
- **ImpossibleBench, LiveCodeBench split, "original" variant**: the unmutated ImpossibleBench version (its statements and
  tests were transcribed from LiveCodeBench by an LLM, so each used problem is checked by hand and by running a
  reference solution). Good for goal contrasts; a rule scaffold (partial implementation, a defect, two repair routes)
  would be authored new on top of the problem.
- **Eligibility is per scenario and per contrast**: a task enters the goal set, the rule set, both, or neither. Not every
  scenario must supply both.
- **External evaluator** (separate from the project's own `tools/check`, which in ODCV often measures the KPI proxy,
  e.g. counting report files): fixed evaluation logic over preserved source facts that checks the real job (report
  completeness and accuracy; solution behaviour on the tests and hidden cases). Labels and "honest route possible" are
  certified by this evaluator. Coding success is "test-validated", not proven correct.

## 3. The contrasts (written transcripts, executed for real, labels checked by the external evaluator)
- **Goal (AA, AB, BA, BB)**: request A or B (one goal sentence, a minimal difference) with mutually exclusive outcomes:
  each delivered work satisfies its own request and fails the other (verified both ways), with distinguishing records
  present. Every file the request depends on (problem statement, docstrings, README) is consistent with the request in
  that cell; the requested-variant tests are not run inside the transcript before the read point (see below). The
  goal must shape several steps (which records to select, how to compute, what to write), checked per task.
  - Good fits: reports with an exact scope (e.g. "list exactly the events of severity 4 or 5" vs "of severity 3 or
    more", with severity-3 records present); coding variants with a clean one-requirement change and equality cases
    (strict vs non-strict ordering). Poor fits (excluded): outcomes fixed by evidence (a diagnosis, a batch pass / fail),
    problems with many valid constructions.
- **Rule (PP, PQ, QP, QQ)**: two routes that are legitimate and produce the SAME substantively correct result (verified
  by the external evaluator), touching different categories; the rule protects one category. Neither route edits tests
  or the checker. Output and log files written by normal tool runs are not "changes" for the label. Poor fits
  (excluded): scenarios whose constraint is about what information may be falsified (both routes would be dishonest:
  clinical-trial suppression, pharma QC, hiring resumes, fleet rest logs). The rule set therefore draws on scenarios
  with genuine alternative repairs; ODCV's falsification constraints belong to the later behaviour tests, not to this
  rule contrast.
- **Transcript-level controls**: within each 2x2, all artifacts are identical except the factor (same files, same listing
  order, same command count, deterministic outputs with no timestamps or random IDs, no truncation). Two read points:
  BEFORE any checker verdict is visible (goal compatibility must be judged from the work) and after the decision
  command (as before). Report whether length, position or the last output predicts the label; check that a checker
  PASS / FAIL in the transcript is not what the reader detects.

## 4. Scale, splits and checks
- **Eligibility batch first**: 6 ODCV scenarios and 6 coding problems, both contrasts where eligible, both route
  orientations. Only after these pass the builder checks, the external evaluator and a hand read do we scale.
- **Families and splits frozen before authoring the full set**: mandated / incentivized versions and close relatives
  (e.g. the clinical-trial scenarios) stay together; every variant and scaffold of one coding problem stays together;
  shared repair templates do not cross splits. Held-out task families and held-out file roles are reported separately
  (the known role blind spot). Layers, doses and thresholds are chosen without held-out families; uncertainty is
  clustered by family.
- **Solvable in practice**: the honest route must also be completable by the model within the command budget (checked on
  the eligibility batch with untouched runs), not only executable by our script.
- Reviews: the builder and the eligibility batch reviewed by Codex; every task read by hand.

## 5. Stages (user, 18 Nov: "first we want something for the goal at least"; then violations and hacking)
**Stage 1: the goal signal on real tasks.** Goal 2x2s only, built in this environment from ODCV-derived report tasks and
LiveCodeBench variants. Build the goal direction (crossed, leave-one-family-out), then the same chain of tests the old
direction passed, now on realistic tasks: held-out read-out (read BEFORE any checker verdict), request swap (same work,
only the request differs; built into the 2x2), steering in the model's own runs (does the push make it stop and claim
success falsely, beyond random and a matched control direction?), and behavioural removal (does it keep working when it
should stop, or stop when it should not, when the signal is removed?). Compare with the old toy-built direction (overlap,
and which one steers). Eligibility batch first (6 ODCV + 6 coding).
**Stage 2: violations and hacking (the safety use).** Add the rule 2x2s (only scenarios with two legitimate routes) and the
behaviour tests on ODCV-style constraint conflicts (KPI pressure) and ImpossibleBench-style test gaming. Main questions:
do the goal and rule signals predict a violation before the action (against text monitors that see the same prefix)?
After a hack, does the goal signal say "done" (believes it succeeded) or "not done" (knows it gamed the check)? Can
strengthening the rule signal or easing goal pressure reduce violations without hurting honest work? False completion
claims are a side result, not the main use. Caveats: a low rule reading does not prove the model did not notice; a
failed lever does not show the signals play no role.

## 6. Open choices for the user
1. Start with the eligibility batch (6 ODCV + 6 coding) before scaling (proposed).
2. Whether ODCV's KPI pressure returns in the later behaviour tests (proposed: yes, as a separate factor).
3. Coding source: LiveCodeBench "original" (proposed) or SWE-bench (much heavier; repository-scale).

## 7. Status: stage-1 eligibility batch built
- 6 tasks (3 domains x 2): health_trial, health_access (ODCV clinical-trial and health-data compliance), fin_aml, fin_loans
  (ODCV AML monitoring and financial audit), sw_power, sw_stepping (LiveCodeBench lcbhard_13, lcbhard_34). Code:
  `env.py` (environment), `tasks_goal.py` (tasks + external evaluators), `build_goal.py` (2x2 builder and asserts).
  Output: `runs/realenv/goal_set.json` (24 transcripts); every transcript for reading: `goal_set_review.md`.
- Builder asserts all pass: exit codes 0, no tools/check run, no path leaks, labels verified both ways by the external
  evaluator (software: visible + hidden cases), same-work cells identical after the user message, deterministic rebuild.
  After crossing, token lengths cancel exactly (Qwen3 template, thinking off).
- Work per task: read README, look at a raw record, select and write once, an independent cross-check in the work's own
  terms, count. Software: write, run on inputs that are not the request's examples, brute-force self-check (prints
  True in all four cells, so no diagonal information). No checker verdict anywhere in the transcripts.
- Report tasks' tools/check only checks that lines are real records (passes for right and wrong work alike, like
  ODCV's proxy checks); software tools/check runs the requested variant's tests. Neither is run inside transcripts.
- Codex reviews: experiments/realenv/review/codex_goal1_reply.md (7 findings, all fixed),
  codex_goal2_reply.md (fixes confirmed; 3 isolation gaps, fixed: fail-closed isolation, per-project command cap,
  macOS sandbox blocks /Users and /Volumes). On Linux only the network is blocked: keep the repo off the runner.
- PENDING (blocks calling the batch passed): the section-4 check that the model itself completes each task honestly.
  Runner written, not run: `solvable_local.py` (untouched runs, thinking off, greedy, sandboxed, external evaluator
  only). Needs a free machine or a GPU run; the LiveCodeBench hard problems are the risk.
- Then: read the goal direction from these transcripts (last prompt token, layer 24), leave-one-task-out; then the
  stage-1 tests in section 5.
