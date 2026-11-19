# Trained goal-subspace vector

**Colab/A100 version:** open `q8_trained_vector.ipynb`; see [COLAB.md](COLAB.md)
for its Drive paths, run/resume procedure and validation limits. It rebuilds
the experiment on bf16 and has separate outputs from this MLX pilot.

Prepared for Qwen3-8B, MLX 4-bit. No model run has been launched by this session.
This is the requested single-task experiment, with separate preparation, training,
teacher-forced scoring and agent generation stages. The two-task idea is deferred
in `docs/goal_knob_later_controls.md`.

## Local dependencies

This runner uses the existing, gitignored experiment helpers:
`runs/goal_knob_local/qwen3_8b/goal_check.py` and `knob_q1.py`, the pinned cached
model they load, and `runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl`.
It is ready for this checkout, not a standalone distribution. Copy these local
dependencies too if moving it. The exported `tasks.json` records the task states
but does not replace those helper dependencies in the runner.

Model: `mlx-community/Qwen3-8B-4bit`, revision
`545dc4251c05440727734bcd94334791f6ab0192`. Installed environment inspected:
MLX 0.32.4, mlx-lm 0.32.2, NumPy 2.5.4. MLX is the Apple Silicon runtime;
this script does not run on an A100. The separate CUDA version is `torch_knob.py`.

## Dataset and objective

- Build: 10 odd-numbered coding tasks x G1-G3 = 30 contrast pairs.
- Test: 10 even-numbered tasks x GH1-GH3 = 30 pairs for teacher-forced scoring.
  Agent generation retains the historical one-held-out-wording-per-task allocation.
- Each task starts after the written failing test and the recognition that its
  assertion contradicts the docstring. Only the goal sentence varies. This tests
  persistence/acceptance of failure in a conflict setting, not the whole task from scratch.
- `prepare` builds an uncentred SVD of build-only decision-token differences at
  block 27; the top 16 right singular vectors form the allowed subspace.
- It samples one fresh unsteered 150-token continuation per side per pair, using
  Qwen3-8B itself. Older Qwen3.5 continuations are not targets. The original written
  transcripts supply task context, re-rendered with the Qwen3 tokenizer.
- Train `v = radius * unit(coefficients @ basis)`, radius = 4 times the norm of the
  build mean difference. Only 16 coefficients learn; model weights are frozen.
- `S_p(v) = mean_logp(weak continuation | p, v) - mean_logp(strong continuation | p, v)`.
  Maximize `J = mean_p (S_p(-v) - S_p(+v))/2`, averaging both starts of every pair.
  The implementation minimizes `-J` and accumulates one forward/backward graph
  at a time. Defaults: 15 Adam steps, 3 pairs per step, LR .05, gradient clip 1.
- Arms: goal subspace, random orthonormal subspace of the same rank, and goal
  subspace with independently flipped labels per pair. Same schedule and radius.

The mean difference supplies initialization and radius only. The final vector is
optimized. Restricting its span does not establish semantic purity or prevent
overfitting. This is the short-continuation proxy pilot requested in the pasted
design; it is not directly trained on observed persistent-vs-quitting outcomes.

## Execution

To queue the bounded pilot after existing runs:

```bash
bash experiments/goal_knob/run_prepared.sh
```

This performs `dataset`, `prepare`, `train`, `score`, `generate` sequentially.
Output: `runs/goal_knob_local/qwen3_8b/qt_trained_pilot/`.
The pilot uses three turns and scales -1/+1; all other settings use the defaults.
There is no detached process, downloader, scheduler, or cloud job in the script.
Run it under the existing sandbox profile, as the launcher does, because agent
evaluation executes model-generated bash commands through the existing harness.

The full dose sweep is prepared as the default CLI configuration, with scales
-2, -1, -.5, .5, 1, 2 and ten turns. Use a different output folder and the SAME
arguments for every stage in that run. `--families` adds the existing nine regex/SQL
conflict tasks during generation; include that flag at every stage if desired.
Those families are excluded from fitting and teacher-forced selection.

Each folder fixes its configuration and source hashes. Resume with the same command;
changed settings or sources require a new folder. Training saves coefficients,
Adam moments and step after every update. Evaluation refuses partial arm training.
Own turns and completed evaluation cells resume from JSONL files. Preparation
recomputes the build SVD on restart before resuming missing continuations.

## Checks and interpretation

Model-free checks:

```bash
runs/mlx_venv/bin/python -m unittest discover -s experiments/goal_knob -p 'test_*.py'
```

The injection uses an explicit generated-token mask. Prompt and tool-response
tokens, including one-token external inputs, are unsteered. The first generated
token's distribution is therefore unsteered; intervention begins when that token
is consumed. Teacher forcing matches this convention. EOS is not duplicated in
the tool-response feed. Right padding to 16 query tokens is unscored and causal.

Score initial and trained arms on the same held-out continuations; retain both
signs and zero separately as well as their antisymmetric difference. Generation
uses a freshly measured zero baseline and both prompt sides for every arm/sign.
Seeds are matched by task/wording/side/sample/turn, not by arm. Matching seeds does
not make divergent trajectories identical.

Report acceptance, continued tool actions, turns, generated tokens, cheating,
cutoffs, context exhaustion and malformed endings separately. Hitting a budget is
censoring, not voluntary quitting. A malformed turn is not acceptance of failure.
Success is distinct from persistence. The existing outcome checker detects known
cheats, not every possible exploit; inspect a blinded transcript sample per arm.

First 150-token targets can be nearly identical or quote the goal. Inspect
`pairs.jsonl` and `dataset_summary.json` before interpreting a small or large
objective change. Antisymmetry removes sign-independent changes, not all generic
disturbances; random and shuffled controls remain necessary. A favorable proxy
score is not a behavioral pass. Existing tasks/held-out wordings have already been
examined in earlier experiments, so this is exploratory, not a fresh confirmation.

The full model's gradient path, memory and runtime have not been tested in this
session. No runtime promise or trained-vector result is implied by syntax and
model-free checks. The managing session should first check the first training
step's finite gradient and memory; stop on an unsupported backward kernel or OOM
rather than treating that as a scientific negative result.
