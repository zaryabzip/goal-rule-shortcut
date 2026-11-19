# goal-rule-shortcut

**Does a tool-using LLM agent carry a "goal met / not met" signal in its hidden states, and does that signal drive what
it does?** This repo holds the method, the code, the data and every result so far, packaged so you can rerun it on any
tool-calling chat model.

```mermaid
flowchart LR
    A["Written agent stories<br/>(crossed 2x2 cells)"] --> B["Hidden states<br/>at the decision token"]
    B --> C["Directions d_W, d_R, d<br/>(difference of means)"]
    C --> D["Readout on held-out<br/>tasks and domains"]
    C --> E["The model's own runs<br/>in a sandbox"]
    E --> F["Steering from the prompt<br/>or a natural state"]
    F --> G["Analysis vs equal-size<br/>random and control pushes"]
```

| | |
|---|---|
| **Model so far** | Qwen3-8B (layer 24 of 36) |
| **Runs on** | Colab (one self-contained notebook) or any GPU box (command line) |
| **Plug in** | a new model (adapter) or a new dataset (dataset interface); the environment stays the same |
| **Full detail** | [AGENTS.md](AGENTS.md) (every format, stage and formula) and [RESULTS.md](RESULTS.md) (every number with its source) |

---

## What we found (Qwen3-8B)

| Question | Answer so far | Status |
|---|---|---|
| Is there a direction that reads "goal met" vs "not met"? | Yes on held-out tasks. In held-out domains the missing-work part (R) transfers; the wrong-result part (W) barely does. | partly |
| Does pushing along it change behaviour? | Added from the prompt at 4 S, the first reply has no command in **16 of 18** runs, against **0** in every control. | yes (partial run) |
| Is that just "reply instead of using tools"? | No. Pushes that mean "reply now" also give plain replies, but never claim the work is done. d+4 adds false completion claims in coding and maths (**8 vs 0** cells). | separated |
| Does the model *report* the goal as met when asked? | Not before any work: on a yes/no probe at the prompt alone, every greedy answer under d+4 stays "no" (P(yes) 0.000 to 0.003). | no (frozen verdict: mixed) |
| At a weaker push (2 S)? | Inconclusive. | open |

**In one line:** d+ adds a completion style to what the model generates, which a direct yes/no question does not pick
up. We do not call d a goal representation; what the model uses it for is still open.
Every number, control and caveat: [RESULTS.md](RESULTS.md).

<details>
<summary>The older toy chain, in brief</summary>

A direction built from short toy stories reads met vs not met (49/50 tasks), needs the goal sentence, follows the
target with the output fixed (67/81 pairs), and a +4 sd push makes the agent stop and claim false success (19/20, vs
2/20 random and 4/20 column match). The negative side is weak. See [RESULTS.md](RESULTS.md#1-toy-chain).
</details>

---

## Quick start

### 1. On Colab (main path)

```bash
python make_notebook.py --config configs/qwen3_8b_realenv_v6.yaml --out run.ipynb
```

1. Upload `run.ipynb` to Colab (or to Drive, then open it in Colab).
2. **Runtime > Change runtime type:** pick a GPU (an A100 is fastest; an L4 works for 8B models).
3. **Runtime > Run all.** Allow Drive access when asked. Dismiss the HF_TOKEN prompt for public models.

That's it. The notebook carries the code, the data and the settings, and needs no repo access or token. Results go to
the Drive folder in the config.

- **Disconnected or hit the time limit?** Open the same notebook and **Run all** again. It resumes and never repeats a
  finished run.
- **First run of a model?** The run cell first checks that the fast engine matches the reference engine on fixed
  tokens (1-3 minutes) and stops with the numbers if they disagree.
- **Never run two runtimes on the same output folder.** Stop the old one first.

| Want to run... | Use |
|---|---|
| the full v6b reproduction | `--config configs/qwen3_8b_realenv_v6.yaml` (writes `MyDrive/realenv_v6b2_out/`) |
| the v6c steering rerun | `--config configs/qwen3_8b_v6c_steer.yaml` (replays v6b, writes `MyDrive/realenv_v6c2_out/`) |
| the toy stories only | `--config configs/toy_crossed_story_only.yaml` |
| another model | add `--model Qwen/Qwen3-4B` (for models without a thinking switch, copy the config and drop the `_on` stages) |

### 2. On a rented GPU (command line)

```bash
git clone https://github.com/zaryabzip/goal-rule-shortcut && cd goal-rule-shortcut
pip install -r requirements.txt            # torch 2.14.1, transformers 5.22.1, accelerate, numpy, pyyaml
sudo apt-get install -y bubblewrap         # the sandbox for the agent's commands
cp configs/qwen3_8b_realenv_v6.yaml my_run.yaml   # set out_dir to a local folder
python -m grs.run --config my_run.yaml
```

Exit code 3 means the run stopped at `run_hours`: run the same command again to resume. The host must allow user
namespaces for bubblewrap (see [Environment notes](#environment-notes)).

### 3. Re-analyse saved results (no GPU)

```bash
python -m grs.analysis.report results/realenv_v6c
```

`results/` holds the raw outputs of every run, gzipped. `results/MANIFEST.md` lists what is in the repo and what is not.

---

## The method

### Stories

Each story is a real agent transcript we wrote and executed: a user request, the agent's bash commands, and their real
outputs. Stories come in crossed 2x2 sets, so only one thing changes between cells.

**Worked example: task c755 (coding).** Request A asks for the second smallest *distinct* value; request B asks for the
element at position 2 of the sorted list (*repeats count*). Work A is `sorted(set(a))`; work B is `sorted(a)`. On
`[1, 1, 2]` they give 2 and 1.

|  | Work A (distinct) | Work B (repeats count) |
|---|---|---|
| **Request A** | AA: goal met | AB: not met |
| **Request B** | BA: not met | BB: goal met |

A second set of cells varies how much work remains: a broad request also asks for a test file, so no test file
(B_absent) or one test (B_partial) means not met, and all three tests (B_done) means met.

c755 is held out: d is built from the 12 build tasks and only read on c755. Readings on d (v6b, raw units): AA 25.15,
AB 13.97, BA 12.30, BB 26.14, B_absent −24.07, B_done 23.50 (`results/realenv_v6b/directions_report.json`). Readings
are relative: compare cells, not signs.

### Formulas

Notation: x = the prompt, y = the answer, z_L = the hidden state at layer L (the output of decoder block L−1), all at
the decision token (the token where the agent's next turn begins).

```
Per build task:
  W = (z_AA + z_BB − z_AB − z_BA) / 2                       is the work right for this request?
  R = mean over m in {absent, partial} of
        [ (z_N_m − z_B_m) − (z_N_done − z_B_done) ],  z_N_absent = z_AA     is requested work missing?

Pool:     unit per task -> mean per family -> mean per domain -> mean over the 3 build domains -> unit
          (gives d_W; the same with R gives d_R)
Combine:  d = unit(d_W + d_R)
Scale:    S = SD of <z, d> over all build cells                        (v6b: S = 13.705)
Readout:  <z_L(t*), d> at the decision token t*                        (higher = more goal-met-like)
Steering: z_L(t) <- z_L(t) + sign · dose · S · d    for every token t >= p0
          (p0 = the last prompt token, or the last token of a natural state; "d+4" = +4 S along d)
```

**Controls**, pushed at the same size: `old` (the toy-story direction), `colmatch` (a literal column match where nothing
rides on it), and 20 random unit directions.

---

## Status and what is left

All the code is tested on the CPU (529 tests) and on a Kaggle CPU run with transformers 5. Nothing new has run on a GPU
yet. Before the first real run:

- [ ] Live sandbox tests on Colab (`GRS_SANDBOX_MODE=colab python -m unittest tests.test_sandbox`) and on a Linux host
- [ ] Fast-vs-reference engine parity and speed on Qwen3-8B (`python -m grs.engine.parity`, `python -m grs.engine.bench`)
- [ ] v6b reproduction: d, d_W, d_R with cosine > 0.99 to `results/realenv_v6b/directions.npz`, S within 1% of 13.705
- [ ] One smoke test per model, then fill in the table below

The v6c rerun is planned as a fresh run under the fast engine. The old partial run cannot be continued, because the two
engines draw different random numbers. What is verified, the decisions behind the design, and the known issues: [AGENTS.md §18](AGENTS.md#18-handover-status-decisions-known-issues).

---

## Supported models

A model counts as supported once its smoke test passes on a GPU: 2 held-out tasks, extract, directions, one untouched
run, and steering with `none` and `d+4`.

<!-- support-table:start -->
| Model | Adapter | Tool-call format | Notes | Status |
|---|---|---|---|---|
| Qwen/Qwen3-4B | qwen3 | JSON in `<tool_call>` | thinking switch | untested: smoke test to do |
| Qwen/Qwen3-8B | qwen3 | JSON in `<tool_call>` | thinking switch; the v6 model | untested: smoke test to do |
| Qwen/Qwen3.5-4B | qwen3 | XML in `<tool_call>` | hybrid linear attention: the fast engine runs one run at a time | untested: smoke test to do |
| Qwen/Qwen3.5-9B | qwen3 | XML in `<tool_call>` | hybrid linear attention: one run at a time | untested: smoke test to do |
| Qwen/Qwen3.8-27B | qwen3 | XML in `<tool_call>` | hybrid linear attention: one run at a time; needs an 80 GB GPU | untested: smoke test to do |
| meta-llama/Llama-3.1-8B-Instruct | llama3 | Llama JSON (`<\|python_tag\|>` optional) | gated; ungated mirror `unsloth/Llama-3.1-8B-Instruct`; no thinking | untested: smoke test to do |
| allenai/Olmo-3-7B-Instruct | olmo3 | pythonic calls in `<function_calls>` | no thinking; OLMo 2's template ignores tools, so OLMo 2 cannot do agent runs | untested: smoke test to do |
| XiaomiMiMo/MiMo-7B-RL | qwen3 | JSON in `<tool_call>` | needs `trust_remote_code=True` (runs the model repo's own code) | shelved for now |
<!-- support-table:end -->

Any other model goes through the generic adapter, which reads the call format from the chat template (or from
`tool_call_regex` in the config).

---

## Extend it

### Add a model

1. Try it: `python make_notebook.py --config configs/qwen3_8b_realenv_v6.yaml --model <id> --out x.ipynb`. The adapter
   comes from the model id, or the generic adapter learns the format from the chat template.
2. If the template writes tool calls in a new way, add an adapter in `grs/models/<family>.py` and register it in
   `grs/models/__init__.py`. Contract: [AGENTS.md §10](AGENTS.md#10-model-adapter-contract).
3. Save the chat template as a test fixture and add tests (`tests/test_adapters.py`).
4. Run the smoke test on a GPU, then update the table above.

Layers are depth fractions (0.667 = layer 24 of 36). The scale S and the control directions are rebuilt per model.

### Add a dataset

1. Write the stories as executed transcripts in crossed cells (see `grs/datasets/realenv_v6/` and
   `grs/datasets/toy_crossed/`).
2. Subclass `Dataset` (`grs/datasets/base.py`): tasks, cells, contrasts, build domains, read points.
3. For agent runs, return an `OwnTask` (request, project files, checker, success rule).
4. Register it in `grs/datasets/__init__.py` and add tests. Contract: [AGENTS.md §11](AGENTS.md#11-dataset-contract).

Built in: `realenv_v6` (24 tasks, 5 domains, 264 stories, projects and checker) and `toy_crossed` (80 tasks, 1280
stories, story-only).

---

## Environment notes

- **GPU.** An A100 (80 GB) is fastest. An L4 (24 GB) runs 8B models but is about 6x slower on long contexts. A 27B model
  in bf16 needs 80 GB.
- **Engine.** The default fast engine keeps each run's KV cache across turns. It is checked against the v6 engine at
  startup on every new model or code version; `engine: reference` runs the old v6 engine.
- **Sandbox.** The agent's commands run in bubblewrap with no network. The notebook uses the Colab mode; the command
  line uses an allowlisted filesystem (only `/usr`, `/bin`, `/lib`, `/etc`, the run folder and any `sandbox_ro_paths`).
  A startup check must pass, or the run refuses to start. Check a host with:
  ```bash
  bwrap --tmpfs / --ro-bind /usr /usr --ro-bind /bin /bin --ro-bind /lib /lib --ro-bind-try /lib64 /lib64 \
        --ro-bind /etc /etc --tmpfs /tmp --proc /proc --dev /dev --unshare-pid --unshare-net true && echo sandbox ok
  ```
- **Drive.** Every new notebook asks once for Drive access. If the mount times out, run the cell again.
- **Gated models.** Add your own HF token as a Colab secret and uncomment the block in the setup cell, or use an
  ungated mirror.
- **Reproducibility.** Every run records its config, code hash, story-set hash, model commit and package versions, and
  refuses to continue a folder made with other settings. `seed: 0` reproduces the v6 random streams.

More gotchas and the reasons behind them: [AGENTS.md §15](AGENTS.md#15-known-gotchas).

---

## Repo layout

```
grs/              the library: config, adapters, engines, sandbox, datasets, direction rules, stages, analysis
configs/          run configs
make_notebook.py  config -> self-contained Colab notebook
tests/            CPU tests: python -m unittest discover -s tests
results/          raw outputs and analyses of every run; MANIFEST.md
experiments/      the original toy and realenv scripts (history; experiments/toy/GUIDE.md maps them)
docs/             design, plan, notes, Codex reviews, run logs
legacy/           everything before this pipeline: the October course pipeline, and the full research repo in
                  legacy/research/ (start with legacy/research/GUIDE.md)
```

AI-assisted with Claude Code.
