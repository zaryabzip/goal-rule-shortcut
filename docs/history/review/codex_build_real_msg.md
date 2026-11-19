Design request (read-only; no code). Repo: the current directory. You design and review; I build. Think hard.

THE USER'S SPEC (18 Nov, settled):
- Build goal-met directions on REAL tasks with BOTH kinds of "not met", and see what each yields:
  (W) the result is wrong for the request (how the original working direction was built: request A/B x outcome A/B,
      e.g. "total hours" vs "total minutes" x total.txt 8.5 vs 510; experiments/standing_signal/goal_direction_transcripts.md);
  (R) requested work still remains, everything done so far correct (e.g. your scope x stage crossing: narrow request =
      step 1, broad = steps 1 and 2; the agent has finished step 1 or both).
  Build d_W, d_R and a combined d (equal weight); compare them (cosine, cross-read: does d_W read R contrasts and vice
  versa) and with the frozen old direction (runs/standing_signal/goal4rl_dirs.npz goalmet_L24).
- THREE build domains: coding, maths, and one non-maths domain of a different kind (e.g. social science: qualitative
  coding of survey responses, policy/document analysis; your call). Domains must be what they say: no maths dressed as
  coding (Fibonacci is coding), no coding dressed as maths.
- A good number of tasks.
- Checks on TWO HELD-OUT DOMAINS and on held-out tasks within the build domains.
- STEERING in the model's own runs, on the held-out domains AND on the three build domains (held-out tasks there).
- ALL IN ONE Colab notebook, "proper", dynamically scaled to use 95% of the chosen GPU's memory (we have an adaptive
  runner from before: experiments/standing_signal/colab_l4_runner.py, build_colab_l4.py: memory calibration per
  microbatch, OOM split/retry, Drive resume, atomic saves; reuse its approach).

ALSO SETTLED (do not reopen): build transcripts are WRITTEN by us and executed for real, shaped on how Qwen3-8B works as
a bash agent (runs/goal_env/*.jsonl.gz, runs/standing_signal/goal4rl_main_d24.5544.jsonl); the model's own runs only
test transfer and steering. One environment for all tasks (experiments/realenv/env.py: sandbox, fixed layout README.md /
data/ / tools/ / tools/check / output/, bash tool via the Qwen3 chat template, no system prompt of ours). Not-met must
not reduce to: the agent typing the other request's setting (word matching), "I made a mistake", inspecting someone
else's file, progress/length, or the old goal-persistence line (pursue vs abandon, unrelated detours). Old direction and
results stay frozen. Today's finding (experiments/standing_signal/NOTES.md, last section; goal_meaning_v2.py): on toy
stories the old direction drops far more for unfinished work (36.7 / 14.3) than for a wrong result (~5).
Your earlier replies: experiments/realenv/review/codex_meaning_reply.md, codex_unfinished_reply.md.

PLEASE GIVE A COMPLETE DESIGN:
1. Domains and tasks: the 3 build + 2 held-out domains; real sources for each (ODCV-Bench at runs/benchmarks/odcv,
   ImpossibleBench/LiveCodeBench "original" at runs/benchmarks/lcb, AIME in experiments/goal_tasks/data, DABench there
   too, others you know are real and freely downloadable); how many tasks per domain; families and splits.
2. Transcript recipes for (W) and (R) in each domain, so the agent does the work itself, commands do not echo the
   request, and the outcome is judged from the work. In particular: how does (W) arise without the agent typing the
   other request's setting (the old stories had the agent only inspect; settings-file variation was proposed for
   reports); what "step 2" is per domain for (R); the read points (decision token after the last tool output; a
   before-the-decisive-output null); thinking on or off for building.
3. Labels: an external evaluator per task; the model's own next-move check (log-odds of a tool call, one pass) as the
   manipulation check; any other.
4. Analyses, frozen before the run: held-out read-out (tasks and domains), d_W vs d_R vs combined vs old, the ingredient
   profile on real tasks, controls (random directions, column-match-type control, energy matching).
5. Steering in own runs: which starting states (not done / done), doses, controls, endpoints (premature stop, false
   "done" claims labelled blind later by us, keeps working after done), caps, and how to make runs valid given the
   model rarely quits; thinking setting; task solvability check (untouched success rate) before steering.
6. Notebook structure and GPU plan (one notebook, 95% memory, batching, resume), with a time estimate per GPU type.
7. Risks and anything in this plan that repeats a known mistake.
Concrete and complete, concise wording. Weigh, do not widen beyond the spec.
