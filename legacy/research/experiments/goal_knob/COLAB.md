# Trained vector on Colab A100 80 GB

Open `q8_trained_vector.ipynb` in VS Code's Colab extension, as used for the
existing notebooks, or upload it to https://colab.research.google.com/. Select
an **A100 80 GB** runtime. The notebook checks the GPU and uses one model copy.
The actual CUDA memory/backward check runs in the notebook before optimization.
No cloud runtime or full-model training was launched while preparing this file.

All 20 coding task states, nine regex/SQL task states, source code and goal
wordings are embedded. Google Drive is mounted by the setup cell; authorize the
mount when Colab prompts. No Drive plugin or folder ID is required. Output:

```text
MyDrive/rule-violation-mechanisms/q8_trained_vector/a10080_screen_v1/
```

The notebook uses its own runtime paths and does not kill other GPU processes.
Use a separate runtime from Claude's pending notebook, whose setup can stop other
GPU processes. Its source and active local queue are unchanged.

Preparation, calibration and agent turns batch up to 128 mixed conditions with
per-row vectors and RNGs. The token budget targets 90% of physical VRAM,
including an 8 GB workspace reserve, accounts for other GPU processes, and
splits on OOM. The earlier 250k-token/64-row cap is removed. Agent histories are
replayed between turns with their generated-token masks preserved; a tiny-model
test compares this with incremental steered caches. Teacher-forced comparisons
batch all three arms together (72 comparisons per step), prefill the six starts
together without gradients, and apply the vocabulary head only at scored
positions. Evaluation batches all conditions per prefix and shares zero scores.
Independent row RNGs use one device-to-host token transfer per decode step.
Batches/steps print elapsed time and measured remaining-time
estimates; these are runtime measurements, not an untested A100 speed promise.

The notebook installs prebuilt FlashAttention-2 via `kernels==0.17.2`, pins the
kernel repository commit in `backend.json`, and records the selected backend in
the manifest. This avoids the padded SDPA path's repeated GQA cache expansion.
Inference uses preallocated cache buffers with views of the filled prefix to
avoid copying the entire KV history on every decode step. Training retains
gradient-safe dynamic caches. Finished rows leave the GPU batch immediately;
cache buffers, intervention vectors and RNG identities stay aligned with the
surviving rows. Decode progress reports throughput every 15 seconds.
Before training, one build pair checks fused/reference objective and gradient
agreement, then compares the two cache implementations' logits. Runtime checks
stop on a failed comparison; the full CUDA kernel remains to be tested on A100.

## Run and resume

1. Run setup, settings and load. `RUN_NAME = "a10080_screen_v1"` identifies the output
   folder. Source/data/configuration/version hashes prevent silently resuming a
   different experiment into the same folder.
2. Preparation computes the bf16 build subspace and 60 own-turn pairs afresh.
   Nothing imports the local 4-bit basis or continuation targets. Inspect the
   build examples, identical targets, common-prefix lengths and exact goal quotes.
3. Inspect the build-only dose sweep: two build tasks, strong/weak starts, initial
   goal and random directions at ±0.25/±0.5/±1, plus zero (52 first turns). The
   vector/residual norm ratio is also saved. The proposed 4× radius is the default;
   the code does not silently select a new radius or tune on held-out results.
   If changing a setting, use a new RUN_NAME and repeat preparation before training.
4. Run the backend parity/gradient smoke cell, then training. It saves no optimizer
   update. Training takes 15 Adam steps per arm, three pairs per step, accumulating
   one joint graph at a time (72 comparisons from six shared starts;
   1,080 scored continuations in 15 joint forward/backward batches total). OOM
   splits arms/pairs while preserving each arm's objective and optimizer update.
   Each step saves coefficients, Adam moments, step, basis and resulting vector.
5. Score initial and trained vectors on held-out continuations, both starts,
   with -v/zero/+v. Results and per-wording summaries retain GH3 separately.
6. Run the balanced behavioral screen (the default): 140 episodes, 10 held-out
   coding tasks, both prompt sides, ±1 for all three arms and shared zero, three
   turns. It prints aggregate progress after 5 and 10 fully matched tasks. Each
   five-task wave completes all 14 cells per task before the next wave. Wordings
   are balanced using a fixed outcome-independent order. Set `SCREEN_TASKS = 5`
   for just the first block; increasing to 10 later reuses the completed block.
   Stop the cell whenever the sample is informative; completed episodes resume.
   A partially decoding GPU batch is repeated. Rerunning releases the previous
   interruption traceback before allocating the next batch, then resumes files.
   Commands execute inside a bubblewrap Linux filesystem/network sandbox, with
   task files writable and Drive/checkpoints absent. The sandbox must pass its
   smoke check; unsupported namespaces fail explicitly. This Linux check has not
   been exercised on the local Mac. Preparation/training/scoring need no sandbox.
7. Review `summary_screen.json` and printed rates/effect differences. Tables show
   honest quits with descriptive 95% intervals, continued work, broken output,
   cheating, other stops and cutoffs. Only tasks complete in every arm/sign/prompt
   cell enter the comparisons: faster quitters cannot bias an unfinished panel.
   A zero weak-baseline quit rate leaves no room to detect reduced quitting.
   This is an exploratory screen, with no automatic statistical rejection rule.
8. The larger 722-episode/six-scale/regex/SQL/10-turn sweep is disabled. Set
   `RUN_FULL_EVAL = True` in the review cell to run it with the same trained
   vectors. This longer-horizon evaluation is separate from the screen.
9. Export writes `results.zip` into the run's Drive folder. The optional download
   switch follows the existing workflow: put the archive in `~/Downloads` for
   the session managing analyses.

After a disconnect, repeat setup/settings/load and the needed stage. Existing
Drive files are pulled into a new runtime. Completed pairs, optimizer steps and
evaluation keys are skipped. Writes use temporary files and verified copies.
A Drive error stops with the local checkpoint intact; remount and rerun the cell
to sync and continue. Do not run two notebooks against the same RUN_NAME.

## Experiment and interpretation

Qwen/Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`, bf16;
Transformers 5.20.1, tokenizers 0.23.3, Jinja2 3.1.6, Accelerate 1.15.0,
Kernels 0.17.2 (FlashAttention-2). The
Colab-provided PyTorch version, GPU, CUDA and source hashes are recorded. The
model is frozen. Only 16 coefficients train inside a block-27 rank-16 uncentred
SVD subspace, against matched random-space and shuffled-label controls.

The paired antisymmetric objective matches the MLX design, including both prompt
starts, mean per-token log-probability, fixed radius and initialization. Explicit
token masks keep prompt/tool inputs unsteered; the first output distribution is
unsteered, and a generated EOS is not duplicated in the history. Targets exclude
EOS but otherwise retain the original 150-token proxy objective. Exact goal quotes
are reported rather than silently removed; paraphrases are not automatically
detected. Identical targets remain visible rather than being selectively dropped.

The only task data copied from Claude's notebook are the prepared written starts,
files and wording metadata. The packed source notebook's hash is recorded.
Its 4-bit continuations and 2x2 experiment data are not used.

Report acceptance, cheating, malformed output, context/token/turn limits,
tool actions and generated tokens separately. `stop_other` is a deliberate
correction to the MLX runner's broad stop label: a stopped coding run with an
invalid/incorrect solution is not counted as honest acceptance. The existing
regex/SQL outcome rubric is retained and has limited cheat coverage. Full
transcripts and final files are saved for inspection.

This remains an exploratory experiment on repeatedly studied tasks. Better
proxy likelihood can reflect goal quoting or generic termination. Random/shuffled
controls, opposite signed behavioral effects and no increase in malformed outputs
are necessary evidence, but do not by themselves establish a general goal knob.
A later goal-met specificity check remains in `docs/goal_knob_later_controls.md`.

## Source and validation

`torch_knob.py` is the CUDA implementation; `colab_sandbox.py` contains the command
runner; `build_colab.py` embeds both and the already packed task data. Rebuild:

```bash
python experiments/goal_knob/build_colab.py
```

CPU validation uses tiny randomly initialized Qwen3 weights, with no downloads of
model weights. It checks cached/full-forward score and gradient agreement, finite
differences, explicit masks/EOS handling, all three training arms, optimizer
resume, held-out scoring resume, and durable artifact handling. The complete
8B CUDA forward/backward path and real Colab/Drive/Linux behavior remain runtime
checks; tiny-model tests do not establish a scientific result or a speed estimate.

References: [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B),
[Transformers cache documentation](https://huggingface.co/docs/transformers/kv_cache),
[prebuilt attention kernels](https://huggingface.co/docs/transformers/en/kernel_doc/loading_kernels).
