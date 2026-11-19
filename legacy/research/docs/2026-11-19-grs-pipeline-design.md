# goal-rule-shortcut: plug-and-play pipeline for goal-status directions (design, 19 Nov 2026)

## Intent
Teammates must be able to (1) understand everything built and found so far on the "goal met / not met" signal in
LLM agents, from the toy stories to the real-environment run (v6), (2) re-analyse every result from the repo alone,
and (3) run the same method on a different model or dataset by changing a config, on Colab (main path) or a rented GPU.
The repo `zaryabzip/goal-rule-shortcut` is overwritten with this; the October course pipeline moves to `legacy/`.

## Goals
- One library (`grs/`) holding the v6 method, made model- and dataset-agnostic: written stories -> activations at read
  points -> crossed difference-of-means directions -> held-out readouts -> the model's own agent runs in a sandbox
  (untouched, steered from the prompt, steered from natural decision points) -> analysis.
- Two entry points over the same code: `make_notebook.py` writes one self-contained Colab notebook (code + data
  embedded, results on Drive, resumes after disconnects), and `python -m grs.run --config X` for a rented GPU.
- Model adapters for tool-calling chat models: Qwen3 / Qwen3.5 / Qwen3.8 (4B to 27B), Llama 3.x, OLMo, MiMo, plus a
  generic adapter driven by the tokenizer's chat template. Layers given as depth fractions.
- Datasets as plug-ins: `realenv_v6` (24 tasks, 5 domains, 264 stories, projects + checker) and `toy_crossed` (the
  goal / rule / shortcut / column-match 2x2 stories the old direction was built from).
- Full context in the repo: README.md (method, findings, how to run, how to extend), AGENTS.md (detailed reference
  for an agent: every format, stage, formula, file, result, known gotcha), RESULTS.md (toy and v6 tables with
  sources), docs/ (design history, Codex reviews, notes), results/ (raw run outputs, analysis scripts and outputs).
- Short GPU smoke test per model family before the README calls it supported.

## Non-goals
- vLLM (left for later, user 19 Nov).
- Re-implementing every toy test (goal presence, heads, SAE, target swap, clamp) inside the generic library. Their
  original scripts, inputs and outputs go in `experiments/toy/` with a guide; only the toy STORIES become a dataset.
- Multi-GPU / tensor parallel. One GPU per run (27B bf16 fits an 80 GB A100 / H100).
- Committing multi-GB activation dumps (GitHub limit 100 MB per file); those stay on Drive / local, listed in a manifest.

## Anti-goals (failure even if it runs)
- A notebook that needs a GitHub token or repo access from Colab.
- Results that silently change because a default changed: every run writes its full config + code hash; analysis
  rules are frozen in one file and imported by both the runner and the analysis.
- Claiming a model is supported without a smoke test.
- Docs that overstate findings (e.g. "a knob"): RESULTS.md states each result with its controls and caveats.

## Decisions from the user (19 Nov)
- Old content moves to `legacy/` (kept, not deleted).
- The repo carries everything teammates need to understand, re-analyse and extend: all stories, code, docs, reviews,
  and raw run outputs (gzipped), including the files over 10 MB on Drive (v6b extract.npz, the v6b zip, the v6a folder),
  downloaded via the browser. Multi-GB local activation dumps that exceed GitHub limits are listed in a manifest.
- Smoke tests before "supported": Qwen3 family (Qwen3-4B, Qwen3-8B, Qwen3.5-4B, Qwen3.5-9B, Qwen3.8-27B on an 80 GB
  GPU), Llama 3.1 8B Instruct (gated: the user adds an HF token as a Colab secret, or an ungated mirror), OLMo 2 7B
  Instruct, MiMo 7B.
- Engine speed is a blocker (v6c on an A100: 966k prefill tokens re-read for 71k generated; batch rebuilds discard the
  KV cache; DynamicCache grows by concatenation each step; per-row sampler syncs). User decision: stay on HF
  transformers and make it several times faster: keep each run's KV cache across turns and batch rebuilds (ingest only
  new tokens), preallocated per-batch cache instead of concatenation, batched sampling with one readback per step
  (per-run draws keyed by run, turn and step so batch order does not matter), tool workers sized to the load. The
  current v6 engine stays as the reference: the new engine must match its logits on fixed tokens (steered and
  unsteered, around p0, across tool turns) before any real run. vLLM is left for later.

## Constraints
- Same environment as now: Colab (A100 preferred, L4 works but is ~6x slower on long contexts), Google Drive output
  folder, bubblewrap sandbox (outer `unshare --net`, bwrap `--tmpfs /proc --unshare-pid`; Colab cannot set up a
  loopback inside bwrap), transformers >= 5, resume from Drive.
- Private repo; teammates clone it. No secrets in notebooks; the HF_TOKEN prompt is declined (public models).
- User rules: no AI co-author lines in commits (README may say "AI-assisted with Claude Code"); push only when asked
  (asked here); commit regularly.

## Approaches considered
1. **Library + notebook generator + CLI (picked).** One code base; `make_notebook.py` packs the package source and the
   dataset into a notebook (as v6 already does with DATA_B64 + RUNNER), so Colab needs nothing but Drive; the CLI runs
   the same package directly. Trade-off: notebooks are big (1-2 MB) and must be regenerated after code changes.
2. Thin notebook that pip-installs the repo. Smaller notebooks, but the repo is private: Colab would need a token.
3. Keep the October layout (run.py / probe.py / domains/) and bolt v6 on. Two methods side by side, confusing; the
   user asked to overwrite.

## Design
### Repo layout
```
README.md  AGENTS.md  RESULTS.md  requirements.txt  pyproject.toml
make_notebook.py                 config -> self-contained .ipynb
configs/                         qwen3_8b_realenv_v6.yaml (reproduces v6b), qwen3_8b_v6c_steer.yaml, smoke_<family>.yaml
grs/
  config.py                      RunConfig (model, adapter, dataset, stages, layer fractions, read points, conditions,
                                 doses, repeats, caps, sampling, out_dir, run_hours); hashing
  models/base.py                 ModelAdapter: build prompt (chat template + tools, thinking on/off), parse tool calls,
                                 turn-end tokens, tool-result block, layer list, decoder-layer module path
  models/{qwen3,llama3,olmo,mimo,generic}.py
  engine/                        hf_fast.py (KV kept across turns, preallocated cache, batched sampling);
                                 hf_reference.py (the v6 engine, for parity tests)
  sandbox.py                     bubblewrap command runner + startup check
  stories.py                     extract: forward passes over written stories, activations at read points
  directions.py                  frozen construction / read-out rules (v6_analysis.py generalised: contrasts declared
                                 per dataset); random and control directions
  agent.py                       own runs: untouched, steer_prompt, steer_branch; states; checkpoints; resume
  run.py                         stage driver (CLI + notebook)
  analysis/                      readouts, solvability, steering tables and paired tests, own-readout comparison,
                                 layer sweep, blind-label export, transcripts-for-report
  datasets/base.py               Dataset interface: tasks (id, domain, family, split), story cells per task with
                                 labels, requests, project files, evaluator (s1 / s2 / complete), success rule
  datasets/realenv_v6/           the 24 tasks: builders, stories, projects, own-run evaluator (from v6)
  datasets/toy_crossed/          the 2x2 toy stories (G, R, S, C designs) as story-only dataset (no own runs)
experiments/toy/                 original toy scripts + inputs + outputs (grs_crossed, standing_signal goal tests), with a guide
experiments/realenv/             original v6 builders, runner, reviews (history)
results/realenv_v6a, v6b, v6c/   raw run outputs (gz), analysis scripts and outputs; results/toy/ the toy outputs that fit
docs/                            designs, Codex reviews, notes, this spec, run logs
legacy/                          the October pipeline and its data, untouched
tests/                           CPU tests: adapters' tool-call parsing on recorded outputs, sandbox command building,
                                 direction rules on fake data, notebook generation round-trip, config hashing
```
### Model adapters
Each adapter answers: how to render a conversation with the bash tool (default: the tokenizer's own chat template
with `tools=`), how to switch thinking (Qwen3 `enable_thinking`; others: off / not available), how to find tool calls
in generated text (Qwen / MiMo `<tool_call>{json}</tool_call>`; Llama 3.x JSON / `<|python_tag|>`; OLMo per its template;
generic: configurable regex), which tokens end a turn, how tool results are fed back, where the decoder layers live
(`model.model.layers` for most), and the layer count. Read / steer layers are depth fractions (0.67 = Qwen3-8B
layer 24 of 36), resolved per model; the steering scale S is measured per model from its own build stories.
### Datasets
A dataset declares its tasks, story cells (messages + labels), which contrasts build which direction (v6: W =
crossed request x work, R = work missing vs done, with the narrow / broad control), splits, own-run projects and the
checker. `realenv_v6` is ported as-is (same stories, same hashes, so a Qwen3-8B run reproduces v6b numbers).
`toy_crossed` ports the toy 2x2 stories so the old direction can be rebuilt and compared on any model.
### Notebook generator
`python make_notebook.py --config configs/X.yaml [--model ...] [--dataset ...] --out X.ipynb`: cells = setup (Drive,
bubblewrap, version checks), embedded package + dataset (compressed), settings (printed, do-not-edit), run (resumes),
analysis summary, zip. Records config + code + data hashes in the output folder; refuses a folder from another version.
### Results and docs
RESULTS.md: toy chain (separation 49/50, needs-the-goal, target swap 67/81, teacher-forced steering, own-run steering
20/20 vs controls, negative side weak, caveats), v6a (maths bug), v6b (readout, solvability, steering at 2S
inconclusive), v6c partial (d+4 from the prompt: 16/18 zero-command replies vs 0 in all controls, held out; reply
mode vs belief open), own-run belief vs truth hint (c292). Each with source file and caveats.

## Calls made after the builder check (Codex)
- "Reproduces v6b" means: the deterministic stages (extract, directions, readouts) match v6b within numerical tolerance
  (direction cosine > 0.99, readouts within a stated tolerance); stochastic agent runs are not expected to match token
  for token; a replay mode reuses saved untouched runs / states so steering cohorts can be held fixed (as v6c does).
- On a new model, control directions are rebuilt on that model from the toy stories (column-match from the C design,
  the old goal direction from the G design) plus random directions; the tool-use readout uses each adapter's
  tool-call opener tokens (skipped if a format has none).

## Left to the builder
- Exact adapter details per family (verified in the smoke tests), the YAML schema, test fixtures, and how the toy
  stories map onto the dataset interface. Smoke-test sizes: 2 tasks, 2 conditions, short caps, a few minutes each.
