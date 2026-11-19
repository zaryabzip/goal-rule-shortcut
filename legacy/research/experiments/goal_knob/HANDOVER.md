# Handover: prepare now, train tomorrow

User instruction: keep the main single-task trained-vector experiment. Queue
preparation after existing jobs; training is for tomorrow morning, 8 November
2026, Asia/Karachi. Do not start training during the preparation phase. No exact
start time or automatic schedule has been set by this session.

## Current state

Repository: `<research repo>`.

Implemented runner: `experiments/goal_knob/knob_train.py`.
Detailed settings and caveats: `experiments/goal_knob/README.md`.
Deferred two-task control: `docs/goal_knob_later_controls.md`.

Completed here, with NO model loaded:

- Exported 10 build and 10 held-out task states into
  `runs/goal_knob_local/qwen3_8b/qt_trained_pilot/tasks.json`.
- Saved a configuration with source hashes in that same folder.
- Six model-free unit tests passed: teacher-forcing alignment, generated-token
  masks, objective sign/even-effect cancellation, termination labels, normalization.
- Python compilation, CLI help, shell syntax and diff whitespace checks passed.

NOT done: subspace extraction, own-turn sampling, gradient smoke test, training,
teacher-forced model evaluation or agent generation. There is no trained vector.
Do not describe the model/gradient path as runtime-verified.

## Phase A: queue preparation after the existing jobs

Run from the repository root, ONE model process at a time:

```bash
sandbox-exec -f runs/goal_knob_local/agent.sb \
  runs/mlx_venv/bin/python -u experiments/goal_knob/knob_train.py prepare \
  --out runs/goal_knob_local/qwen3_8b/qt_trained_pilot \
  --max-turns 3 --scales -1 1
```

This loads the cached pinned Qwen3-8B-4bit model and performs forward inference
only. It builds the goal and random subspaces and samples the model's own short
continuations. It does not take optimizer steps or execute model-generated tools.

Outputs: `spaces.npz`, `pairs.jsonl`, `dataset_summary.json`. Expected complete
dataset: 30 build pairs and 30 held-out pairs, each with a strong and weak prefix
and a 150-token-or-shorter continuation (120 continuations total). The subspace
uses ONLY the 30 build differences. Test continuations are never training inputs.

Read the dataset summary and a sample of pairs. Report identical strong/weak
targets and goal quotes; first 150 tokens may provide little behavioral signal.
Do not tune using the held-out continuations. If numerical rank is below 16,
preparation fails explicitly. Do not silently change the run configuration.

## Phase B: training tomorrow morning, not during Phase A

```bash
sandbox-exec -f runs/goal_knob_local/agent.sb \
  runs/mlx_venv/bin/python -u experiments/goal_knob/knob_train.py train \
  --out runs/goal_knob_local/qwen3_8b/qt_trained_pilot \
  --max-turns 3 --scales -1 1
```

Frozen model; block 27; rank 16; fixed vector radius 4 times the build mean
difference norm; 15 Adam steps per arm, 3 pairs per step, LR .05, clipping 1.
Arms: goal subspace, random subspace, shuffled-label goal subspace. The mean
difference initializes and sets scale; the final coefficients are optimized.

Each microgradient handles one signed continuation; graphs are evaluated and
released sequentially. Total nominal work is 1,080 scored forward/backward passes
plus prefix prefills. Check the first completed step's gradient, elapsed time and
memory. An unsupported backward kernel or OOM is an implementation failure, not
evidence against the hypothesis. No credible runtime estimate is available yet.

Progress: `training.jsonl`; resumable atomic arm checkpoints: `goal.npz`,
`random.npz`, `shuffled.npz`. They include coefficients, basis, scaled vector,
layer, radius, optimizer moments and completed step.

## Phase C: evaluate after training

Use the same command and arguments as above, replacing `train` with `score`,
then with `generate`. Both refuse incomplete arm training.

- `score`: initial versus trained arms, both signs and zero, on held-out tasks
  and wordings. 2,160 scored forward passes plus prefix prefills for this setup.
  Preserve separate up/down effects; antisymmetry alone does not prove both move
  relative to zero. The objective is a strong/weak continuation proxy.
- `generate`: three turns, 2,048 tokens per turn, 14k context cap, scales -1/+1;
  140 episodes total (20 shared zero baselines + 3 arms x 2 signs x 20 prompt
  sides/tasks). Reuses historical one-held-out-wording-per-task allocation.
  Real agent commands execute through the existing sandboxed harness.

Record stopping/acceptance, tool actions, turns, generated tokens, cheating,
cutoffs, malformed endings and context exhaustion separately. Budget exhaustion
is censored persistence, not a voluntary stop. Existing cheat detection covers
known routes only; inspect transcripts before claiming an effect.

This pilot does NOT yet establish a monotonic dose response; the default runner
also supports six scales but those are not the bounded pilot's configuration.
The nine existing regex/SQL conflict tasks are supported via `--families` in a
separate consistently configured run; they are not enabled in this pilot.

## Important integration details

- Do NOT use `run_prepared.sh` for preparation alone: it includes ALL stages,
  including training and evaluation. Use the Phase A command above now.
- This is MLX/Apple Silicon code, not a CUDA/A100 port.
- Model revision and loading are inherited from the local `knob_q1.py` helper;
  loading is cache-only. Local gitignored helpers and RQ1 rows must remain present.
- Do not change the model to Qwen3.5 or reuse its generated target tokens.
- Prompts/tool inputs are unsteered, even if one token long. Generated tokens
  are steered; the first output-token distribution remains unsteered. Teacher
  forcing matches this exact scope. EOS is not duplicated between turns.
- Configuration/source-hash mismatch stops resume. Use the same arguments above.
  Coordinate helper edits with the managing session; source changes invalidate
  this output folder's manifest.
- Past Qwen3-8B tasks and wordings have been examined already. Results are
  exploratory; neither 16 parameters nor a goal-associated span guarantees purity
  or generalization. Random and shuffled controls are part of the experiment.
- User has authorized preparation/implementation and future training, but this
  session has not started or scheduled any model process or modified any queue.
