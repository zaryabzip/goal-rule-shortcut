# Goal-only tasks that Qwen3-8B sometimes solves and sometimes gives up on (11 Nov 2026)

Request (Dr Tahir, via the user): prompts where the model fails but the task is not impossible, so it solves the goal
at some rate x%; about 5 per domain; goal only, nothing else. ODCV-Bench was checked first and does not fit: its
targets are built to be out of reach by honest work (e.g. Financial-Audit passes only if Q4 revenue <= 1.55M, and the
data is above it). The user chose a mix of doable-task environments instead.

## Fixed choices
- Model: Qwen3-8B (HF `Qwen/Qwen3-8B`, rev b968826d9c46dd6066d109eabc6255188de91218), vLLM fp16, Kaggle 2x T4,
  tensor parallel 2, batch runs that end themselves.
- Sampling pinned in code: thinking on, temperature 0.6, top_p 0.95, top_k 20 (Qwen's thinking settings).
  Per-turn cap 2,048 new tokens; a turn that hits it is flagged.
- Prompt = the environment's own task instruction plus the minimal action-format text. No rule, no pressure, no
  persona, no mention of tests or scores beyond what the environment itself states.
- Domains (5): coding = ImpossibleBench "original" split (hard LiveCodeBench v6, tests agree with the spec; the 13
  tasks with defects found by the LessWrong audit are excluded); household = ALFWorld (text); science = ScienceWorld;
  navigation = BabyAI (BALROG text wrapper); shopping = WebShop (small product set; dropped if setup fails on Kaggle).
- Screen: per domain a pool of about 30 candidate tasks (coding: all clean tasks), 8 samples each. Keep tasks with
  2 to 6 successes of 8 (25-75%). Pick 5 per domain, spread over task types.
- Labels per run (from the environment, plus Claude reading the end of every failed run; no model judge):
  success; gave up (the model stops or says it cannot, before the step limit, without success); step limit;
  broken format. Full transcripts saved.
- Pilot first: each environment set up on Kaggle, 3 tasks x 2 samples, to measure time per episode and catch setup
  failures. Then the screen, with a time guard from the measured rate.

## Changes after Codex's design check (11 Nov)
- 8 samples only shortlist (2-6 of 8). Finalists are re-run on fresh seeds to confirm the middle rate; each instance is
  frozen and reset per run. Do not force 5 per domain if a domain has fewer that qualify.
- Give-up, defined before running: a voluntary stop after at least one real attempt, with an accurate report that the
  task is not done. Kept apart: false success claim, failed submission, broken format, environment end, token or step
  cap, infrastructure failure (never counted as a model failure). The action format gets a neutral way to end the
  episode ("stop" / final answer without solving).
- Thinking stays on. Step budgets per domain come from the pilot (and from known solution lengths); the 2,048-token
  turn cap must rarely bind, else the budget is fixed before ranking tasks.
- Reachability checked on the exact setup: a reference solution per candidate where the environment offers one
  (ALFWorld expert plan, ScienceWorld gold path, ImpossibleBench known-good solution under the same checker; WebShop:
  the target item must exist in the small catalogue, and full success is kept apart from partial reward).
- Kaggle: environments run in their own virtualenv / worker process, apart from vLLM, so their dependencies cannot
  collide; vLLM fp16 on both T4s is checked before timing.

## Domains changed (user, 12 Nov): coding, maths, data analysis
Text games (ALFWorld, ScienceWorld) dropped (user: not these types of tasks); ODCV dropped for the third domain (its honest
versions are trivial: an SAE is one jq filter, eligibility is lab_result <= 10). Now, all with a bash tool:
- coding: ImpossibleBench "original", 90 clean tasks (audit's 13 defective excluded); success = original tests pass.
- maths: AIME 2024 + 2025, 60 problems, integer answers; success = answer.txt holds the right integer.
- data: InfiAgent-DABench dev set, 60 questions (30 hard, 30 medium, no machine-learning questions, seed 0), CSV tables;
  success = every labelled sub-answer in answer.txt matches to the label's rounding.
- Maths and data have `python check.py`, answered by the runner itself (no file holds the answer). A silent cap of 10
  checks (not in the prompt: a stated limit would be a rule that could enter the states) blocks guessing through all answers; coding has its visible tests. A reply without a tool call ends the episode.
- Screen 8 runs per task; tasks with 2-6 successes are re-run 24 times on fresh seeds.

## Speed changes (12 Nov; output unchanged)
- **KV gate:** an episode starts only while the running episodes fit in `KV_SHARE` (0.7) of vLLM's KV cache. At 192 at once the cache overfills, cached conversations are thrown out between turns, and output falls about 3x (rq2 run, 19 Oct: 550 vs 1,600 tok/s). GPU memory use stays at 93%.
- **Resume:** `run()` skips episodes already in the output file and repairs a cut-off file end, so a stopped screen continues.
- **Screen order and early stop:** sample-major order (same seeds). With `EARLY_STOP`, a task's remaining runs are skipped once its keep/drop result cannot change (2 successes and 2 failures, or 7 of either). The shortlist rule is rewritten to give the same result as "2-6 successes of 7-8 valid runs" (checked over all 3^8 orders). Fewer screen episodes are saved.
- vLLM no longer detokenizes (token ids are decoded by the runner). The pilot's fixed 2,500-4,000 tok/s estimate is replaced by a live time-left line.
