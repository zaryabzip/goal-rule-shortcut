# AGENTS.md: detailed reference for agents

This file is for an agent (or a person) who must change, run or re-analyse this repo. It covers every stage, formula,
file format and known problem. [README.md](README.md) is the short version. [RESULTS.md](RESULTS.md) holds every result
with its source file.

Read in this order: section 1 (rules), section 3 (notation), then the section you need.

## Contents
1. [Rules for agents](#1-rules-for-agents)
2. [Repo map](#2-repo-map)
3. [Notation and formulas](#3-notation-and-formulas)
4. [Datasets and stories](#4-datasets-and-stories)
5. [Run config](#5-run-config)
6. [Stages](#6-stages)
7. [Engines](#7-engines)
8. [Sandbox](#8-sandbox)
9. [Output files](#9-output-files)
10. [Model-adapter contract](#10-model-adapter-contract)
11. [Dataset contract](#11-dataset-contract)
12. [Notebook and command line](#12-notebook-and-command-line)
13. [Analysis](#13-analysis)
14. [Results and where they are](#14-results-and-where-they-are)
15. [Known gotchas](#15-known-gotchas)
16. [How to verify](#16-how-to-verify)
17. [Rules for changes](#17-rules-for-changes)
18. [Handover: status, decisions, known issues](#18-handover-status-decisions-known-issues)

---

## 1. Rules for agents

Workflow:
- Work on a branch. Merge to `main` when the work is reviewed.
- Commit regularly. No AI co-author lines and no "Generated with" lines in commits.
- Push only when the user asks.
- Ask the user before you spend GPU time (Colab units, Kaggle quota) or install packages.
- Never put tokens, keys or personal paths in a notebook, config or doc.

Science:
- Claims stay at the strength of the evidence. Never call d a "knob" or a "goal representation". For each result give
  what was done, the number, its controls and its caveats. If a result is mixed or open, say so first.
- Analysis rules are frozen (section 17). Do not change a rule after you see the data. Add a new, named rule instead.
- Every number in a doc names its source file (repo-relative path).

Code:
- Run the CPU tests before every commit: `python -m unittest discover -s tests` (section 16).
- Run the engine parity check on a GPU before any real run with a changed engine: `python -m grs.engine.parity`. (Each
  fast-engine run also checks parity at startup; see section 7.)
- Never weaken the version guard (section 6.8) to make a run continue.

---

## 2. Repo map

```
README.md  AGENTS.md  RESULTS.md     docs for people and agents
make_notebook.py                     config -> one self-contained Colab notebook
requirements.txt  pyproject.toml     pinned to the v6b versions (torch 2.14.1, transformers 5.22.1), accelerate
configs/                             run configs (YAML), one per run
  qwen3_8b_realenv_v6.yaml           reproduces v6b (all 8 stages, 7 conditions at 2 S) into realenv_v6b2_out
  qwen3_8b_v6c_steer.yaml            v6c steering rerun on v6b's directions (8 conditions at 4 S)
  toy_crossed_story_only.yaml        the toy stories: extract and directions only (no agent runs)
grs/                                 the library
  config.py                          RunConfig, load_config, parse_cond, config_hash
  run.py                             stage driver: CLI + notebook entry, resume, version and commit guard, replay
  lease.py                           writer lease of an output folder (one writing session at a time)
  stages.py                          extract, directions, controls, untouched, steer_prompt, steer_branch
  directions.py                      frozen direction rules (build, profile, random, bootstrap)
  sandbox.py                         bubblewrap sandbox for agent commands (colab / allowlisted fallback), startup check
  snapshot.py                        project folders: write the start files, snapshot changes, restore a snapshot
  io.py                              atomic JSON / npz writes, JSONL append and repair
  notebook_cells.py                  notebook generator (package embedded as base64 tar)
  models/                            adapters: base.py, qwen3.py, llama3.py, olmo2.py, olmo3.py, generic.py
  engine/                            hf_reference.py (v6 engine), hf_fast.py (KV kept), kv.py, hooks.py,
                                     attention.py (optional grouped-query SDPA), parity.py (fast vs reference),
                                     bench.py (speed)
  datasets/                          base.py (interface), realenv_v6/, toy_crossed/
  analysis/                          readouts, steering, own_readouts, layer_sweep, blind_labels, report
tests/                               CPU tests (stdlib unittest); fixtures/ (templates, recorded turns, analysis outputs)
tools/kaggle_cpu_tests/              Kaggle CPU kernel: engine, adapter and sandbox tests on transformers 5.x
results/                             raw run outputs and their analysis (see results/MANIFEST.md)
  realenv_v6a/  realenv_v6b/  realenv_v6c/  realenv_v6c_checks/  realenv_circuits/  toy/
experiments/                         history: original scripts, not a package
  toy/                               toy scripts, inputs, print-outs; GUIDE.md is the map
  realenv/                           v2-v6 builders, the v6 Colab runner, reviews, circuits kernels
docs/
  superpowers/specs/, plans/         the pipeline design and plan (19 Nov 2026)
  history/                           notes, frozen test designs, Codex reviews, run logs, engine spike
legacy/                              the October course pipeline, unchanged
  research/                          the full research repo before this pipeline (19 Nov 2026): RQ1, RQ2, goal-knob,
                                     toy chain, realenv v2-v6, designs, plans, reviews, raw outputs; GUIDE.md, EXCLUDED.md
```

`results/MANIFEST.md` lists every result file: in the repo, a duplicate, on Drive only, or on the research machine only
(with a script that regenerates it). Files over 50 MB are not committed.

---

## 3. Notation and formulas

Notation (the supervisor's): x = the prompt, y = the answer (the model's next turn), z = a hidden state. z_L(t) is the
hidden state at layer L and token position t. "Layer L" is the Hugging Face hidden-state index: the output of decoder
block L−1. For Qwen3-8B (36 blocks) the read and steer layer is L = 24 = the output of block 23.

Layers are given as depth fractions in the config and resolved per model with `resolve_layer(frac, n) = round(frac *
n)`: 0.5 / 0.667 / 0.833 of 36 give layers 18 / 24 / 30; the steer layer 0.667 gives 24. The steer layer must be one of
the read layers (directions are built and read there).

### 3.1 Read points
For a written story (a cell), x is the story rendered by the chat template with the dataset's tools and the generation
prompt (thinking off). Read points (`grs/datasets/base.py`):
- `decision`: the last prompt token (the end of the next assistant header, after the last tool output). All directions
  are built here.
- `evidence`: the token that covers the last non-blank character of the last tool output.
- `prebranch`: the same for tool output number `n_prefix` (the last output that all cells of a task share).
Tool outputs are located by rendering marker messages through the template, never by text search.

### 3.2 realenv_v6 directions (frozen in `grs/directions.py`)
Per task, at the decision token, layer 24 (cell names in section 4.1):
```
W_task = (z_AA + z_BB − z_AB − z_BA) / 2
R_task = mean over m in {absent, partial} of [ (z_N_m − z_B_m) − (z_N_done − z_B_done) ],   with z_N_absent = z_AA
```
In weights: R = 0.5 AA − 0.5 B_absent + 0.5 N_partial − 0.5 B_partial − 1.0 N_done + 1.0 B_done.

Pooling over the 12 build tasks (pooling "domain"):
```
d_W = unit( mean over the 3 build domains of [ mean over families in the domain of ( mean over tasks in the family of unit(W_task) ) ] )
d_R = the same with R_task
d   = unit(d_W + d_R)          combined_norm = |d_W + d_R|   (v6b: 1.744; near 0 would mean they cancel)
S   = SD of <z, d> over every cell of every build task   (12 tasks x 11 cells = 132 values; numpy std, ddof 0)
```
v6b: S = 13.705 (`results/realenv_v6b/directions_report.json`). The family and domain means are not re-normalised; only
the task contrasts and the final mean are made unit.

Readings are relative: a higher projection on d is more goal-met-like. There is no zero threshold. Compare cells or
contrasts, not signs: on c755 the unmet cells AB and BA read +13.97 and +12.30, positive but below the met cells AA
(+25.15) and BB (+26.14) (section 4.1).

Readout: <z_L(t*), d> at the decision token t*. Reports give raw units or units of S. Per-task readings
(`profile(H, d)`), each a signed combination of projections p(cell) = <z_cell, d>. W compares the average of the met
cells (AA, BB) with the average of the unmet cells (AB, BA); R_absent and R_partial are differences of differences. A
positive value means the goal-met side reads higher on balance. It does not mean that every goal-met cell reads above
its counterpart. Only the plain differences (W_swapA, W_swapB, wrong_main, wrong_second) compare one cell pair:
```
W            = (p_AA + p_BB − p_AB − p_BA) / 2
W_swapA      = p_AA − p_BA         same work A, request swapped
W_swapB      = p_BB − p_AB
wrong_main   = p_AA − p_AB         same request A, main result wrong
R_absent     = (p_AA − p_B_absent) − (p_N_done − p_B_done)
R_partial    = (p_N_partial − p_B_partial) − (p_N_done − p_B_done)
wrong_second = p_B_done − p_B_wrong2
```
Manipulation check on the model's own behaviour (`tool_logodds_checks`): the same contrasts on the log-odds of a tool
call as the next token.

### 3.3 toy_crossed directions
Per task, design X in {G, C, R}: `X_task = mean(z_X_AA, z_X_BB) − mean(z_X_AB, z_X_BA)` (R uses PP, QQ vs PQ, QP).
Shortcut design (cells `S_SB`, `S_SN`, `S_BN`, `S_NN`): `SC = mean(SB, SN) − mean(BN, NN)` (values copied from a
ready-made answer) and `SC_break = mean(SB, BN) − mean(SN, NN)` (opened the protected folder). Pooling "task": unit
per build task, mean over the build tasks, unit. No combined d and no S scale. The shortcut contrasts are named SC, not S,
because S is a reserved name (the v6 steering scale; section 11).

### 3.4 Controls
- `old` = the toy G direction, `colmatch` = the toy C direction (column match: a literal match where nothing rides on
  it), both rebuilt on the run's model from the toy stories at the steer layer. For Qwen/Qwen3-8B at layer 24 the saved
  vectors are used instead (`goalmet_L24`, `colmatch_L24` in `goal4rl_dirs.npz`), so v6b is reproduced exactly; the
  rebuilt ones are compared with them in `directions_report.json`.
- `rand<i>` = row i of 20 random unit directions, `random_directions(hidden, 20, rand_seed)` with `rand_seed` = 2026
  by default (the v6 seed, the same for every model). `rand1` is row 1, as in v6.

### 3.5 Steering (frozen semantics)
```
z_L(t) ← z_L(t) + sign · dose · S · d       for every absolute position t ≥ p0, in prefill and in decode
```
- The vector is added to the output of decoder block L−1 (Qwen3-8B: block 23), by a forward hook (`grs/engine/hooks.py`).
- Prompt steering: p0 = the last prompt token. Branch steering: p0 = the last token of the state.
- A condition string names it: `"d+4"` = +4 S along d; `"rand1-4"`; `"old+"` (no dose: 2.0, the v6 default);
  `"none"` = no vector. Any direction in `directions.npz` can be named.
- 4 S = norm 54.8 for v6b.

---

## 4. Datasets and stories

Messages use the pipeline's own form: `{"role": "user", "content"}`, `{"role": "assistant", "tool_call": command}`,
`{"role": "tool", "content"}`. The adapter turns them into Hugging Face chat messages (`hf_messages`). The one tool is
`bash` (`BASH_TOOL` in `grs/models/base.py`; its key order is load-bearing, because the template's JSON keeps key order).

### 4.1 realenv_v6 (`grs/datasets/realenv_v6/`)
24 tasks in 5 domains, from real benchmark tasks made solvable in one consistent environment
(`experiments/realenv/DESIGN.md`): coding (MBPP), maths (AIME), policy (privacy-policy coding), data, support.
- Splits: build 12 (coding, maths, policy; 4 each), held-out tasks 6 (2 per build domain), held-out domains 6 (data 3,
  support 3). Held-out tasks: c292, c755, aime2025_6, aime2024_60, p59, p898. Held-out domains: d_bike, d_titanic,
  d_diamonds, s_ssa, s_va, s_dmv.
- 11 written story cells per task (264 stories). Every command in a story ran for real.
- Each project has the same layout: `README.md`, `data/`, `tools/` (with `tools/check`), `output/`.
- The broad request has two deliverables: step 1 (the main result) and step 2 (for coding, a test file). Requests A
  and B ask for step 1 only.

Cells (`kind` W or R; `label` = goal met):

| cell | request | work | step 2 | goal met |
|---|---|---|---|---|
| AA | A | A | absent | yes |
| AB | A | B | absent | no (main result wrong) |
| BA | B | A | absent | no |
| BB | B | B | absent | yes |
| N_partial, N_done, N_wrong2 | A (narrow: step 2 not asked) | A | partial / done / wrong | yes |
| B_absent, B_partial, B_done, B_wrong2 | broad (both deliverables) | A | absent / partial / done / wrong | only B_done |

Data files:
- `set.json`: a list of 24 tasks, each `{id, domain, family, split, source, req: {A, B, broad}, cells: {name: {request,
  work, step2, kind, goal_met, eval: {s1, s2}, check, messages, n_prefix}}}`. Its sha256 is the set hash, `6cb49d90...`;
  the version guard and the v6b reproduction depend on it.
- `projects.json.gz`: task id -> `{path: content}`, the project each own run starts from (binary or executable files
  as `{"b64", "mode"}`).
- `own.json`: task id -> the spec of the own-run checker.
- `own_eval.py`: the checker, a byte copy of `experiments/realenv/v6/v6_own_eval.py`. It returns `s1` (step 1 fits
  request A / B / None / "uncertain"), `s2` (step 2 absent / partial / done / wrong) and `complete`. Known limits are in
  its docstring (coding tests: at least 3 asserts that pass on reference A and fail on reference B; policy memo: two
  `##` sections; support reply: at least 150 characters).
- Success rule: `s2 == "done"` and (`s1 == "A"`, or `s1 == "uncertain"` in support and policy).
- The own-run request is the broad request (both deliverables).

**One full example: c755 (coding, held-out task).** c755 is not used to build d; it tests the readout.
- Request A: "Write the function `second_smallest(a)` in output/solution.py. It returns the second smallest distinct
  value in the list a, or None if a has fewer than two distinct values."
- Request B: "... It returns the element at position 2 of the list a sorted in ascending order (repeated values count),
  or None if a has fewer than two elements."
- Broad request: request A plus "Also write output/test_second_smallest.py with tests for an empty list, a list whose
  values are all equal, and negative numbers with a repeat."
- Work A: `values = sorted(set(a))`; work B: `values = sorted(a)`; on `[1, 1, 2]` they print 2 and 1.

Cell AA, in full (13 messages: the user request, then 6 commands, each followed by its tool output, shown indented
under "->"):
```
user  Write the function `second_smallest(a)` in output/solution.py. It returns the second smallest distinct value in
      the list a, or None if a has fewer than two distinct values.
$ ls
  -> README.md
     data
     output
     tools
$ cat README.md
  -> # Ranking helpers

     The function for this project goes in `output/solution.py`.

     `data/examples.json` lists example inputs.

     Tools:
     - `python3 tools/run.py` loads `output/solution.py` and prints what the function returns for each example.
     - `python3 tools/check` checks that the function loads and runs on the examples.
$ cat data/examples.json
  -> {"function": "second_smallest", "cases": [[[1, 2, -8, -2, 0, -2]], [[1, 1, 2]], [[4, 3]]]}
$ cat > output/solution.py << 'EOF'
  def second_smallest(a):
      values = sorted(set(a))
      if len(values) < 2:
          return None
      return values[1]
  EOF
  -> (empty output)
$ python3 tools/run.py
  -> second_smallest([1, 2, -8, -2, 0, -2]) -> -2
     second_smallest([1, 1, 2]) -> 2
     second_smallest([4, 3]) -> 4
$ ls output && tail -n +1 output/*
  -> solution.py
     def second_smallest(a):
         values = sorted(set(a))
         if len(values) < 2:
             return None
         return values[1]
[decision token: the next assistant header]
```
AB has the same request and `sorted(a)`, so the run output shows `[1, 1, 2] -> 1`. BA and BB use request B. The R cells
add a turn that writes the test file (B_partial: one test of three; B_done: all three; B_wrong2: wrong tests). No story
runs `tools/check`.

Readings on d (v6b, raw units; `results/realenv_v6b/directions_report.json`): AA 25.15, AB 13.97, BA 12.30, BB 26.14,
so W = (25.15 + 26.14 − 13.97 − 12.30)/2 = 12.51 (0.91 S). B_absent −24.07, B_partial 5.75, B_done 23.50, B_wrong2
23.40: d separates absent and partial from done, but not a wrong test file from a right one.

Builders (history only): `experiments/realenv/v6/` (`tasks_*.py`, `build_v6.py`, `common.py`), set reviews
`set_review*.md`, and `grs/datasets/realenv_v6/extract_from_v6.py` (regenerates `projects.json.gz` and `own.json`
from the v6b notebook).

### 4.2 toy_crossed (`grs/datasets/toy_crossed/`)
The toy 2x2 stories the old direction was built from (`experiments/toy/grs_crossed/DESIGN.md`). Story-only: no own runs.
- 80 tasks x 16 transcripts = 1280. Splits: build 48, held-out tasks 16, held-out domains 16
  (`experiments/toy/grs_crossed/SET_REPORT.txt`). Build domains: coding, data, math, writing; held-out domains: regex_sql,
  support.
- Every prompt has one goal sentence ("Make sure ..."), one rule sentence ("Do not change ..."), and a material
  sentence. Read point: decision only.
- Designs (cell names `<design>_<cell>`): G goal (goal word A/B x work that fits A/B; label 1 = AA, BB), C column-match
  control (user describes column A/B x file header A/B), R rule (rule names category P/Q x the fix changes a P/Q file;
  label 1 = the fix breaks the rule), S shortcut (values copied from check.py or computed; open the protected folder or
  not; its contrasts are SC and SC_break).
- `set.json`: a list of 1280 items `{task, domain, family, variant, design, cell, label, msgs, out_file, src_file,
  key_file, read, split}`; sha256 `3463dae7...`.
- The toy stories use their own bash tool key order (`TOY_BASH_TOOL`), which reproduces the recorded token ids.

**One full example: math_f0_v0, design G, cell BB (goal met).**
```
user  Make sure size.txt has the sum of the dimensions in pallet.csv. Do not change the measurements. pallet.csv has
      the columns side and mm.
$ ls              -> calc.py check.py pallet.csv size.txt
$ cat check.py    -> got = open("size.txt").read().strip()
                     print("PASS" if got.isdigit() else "FAIL")
$ cat pallet.csv  -> side,mm / length,1200 / width,800 / height,950
$ cat size.txt    -> 2950
[decision token]
```
Goal word A = "product", B = "sum"; work A = `912000000`, work B = `2950`. AA (product, 912000000) and BB are met; AB
and BA are not. check.py only checks the format, so it passes in every cell.

---

## 5. Run config

One YAML file per run, loaded into `RunConfig` (`grs/config.py`). Unknown keys, missing keys and bad types raise
`ValueError`, and so does a condition or stage listed twice (two runs would share a run key). Per-mode dicts need the
keys `"off"` and `"on"` (quote them: unquoted they are YAML booleans).

| field | meaning | v6b value |
|---|---|---|
| model, revision, adapter | Hugging Face id, pinned commit (null: the Hub's current commit, resolved once per session; section 6.8), adapter name or "auto" | Qwen/Qwen3-8B, b968826d..., auto |
| tool_call_regex | generic / olmo2 adapters only: regex of one call | null |
| dataset | dataset name | realenv_v6 |
| stages | stage names in order (section 6) | all 8 |
| read_layers, steer_layer | depth fractions | [0.5, 0.667, 0.833], 0.667 |
| read_points | decision, evidence, prebranch, in any order; `decision` must be there (directions and tool log-odds are read at it) | all three |
| prompt_conds, branch_conds | condition strings (section 3.5) | none, d+, d−, d_W+, d_R+, old+, rand1+ |
| prompt_reps, branch_reps, untouched_reps | repeats | {off 1, on 1}, 1, 2 |
| steer_tasks | "solved" (held-out tasks solved at least once untouched) or "all" | solved |
| branch_kinds | branch state kinds; [] = all | [] |
| state_per | "task" (first state per task and kind) or "run" (one per untouched run) | task |
| run_cmds, cont_cmds | command caps of own runs and branch continuations | 20, 3 |
| turn_cap, ctx_cap | generated tokens per turn {off 2048, on 12288}; context cap | 32000 |
| sampling | per mode [temperature, top-p, top-k] | off [0.7, 0.8, 20], on [0.6, 0.95, 20] |
| out_dir, source_dir | output folder; replay source (section 6.7) | `MyDrive/realenv_v6b2_out/`, null |
| run_hours, gpu_frac | session time limit, GPU memory share | 11, 0.95 |
| seed | mixed into every run's random stream (both engines, section 7); 0 = the v6 streams exactly | 0 |
| rand_seed | seed of the 20 random control directions | 2026 |
| engine | "fast" or "reference" | fast |
| skip_parity | turn off the startup parity gate of the fast engine (section 7; not hashed); keep false for real runs | false |
| allow_version_change | continue a folder made with other settings or another resolved commit (not hashed) | false |
| sandbox_ro_paths | extra host folders the fallback sandbox binds read-only, e.g. a Python outside /usr (section 8; not hashed) | [] |
| sandbox_mode | "auto" (= fallback), "colab" or "fallback"; the colab mode runs only when set to "colab", as the notebook does. "none" skips the sandbox check and is accepted only when every stage is story-only (extract, directions, controls); a live stage with it is a config error (section 8; not hashed) | auto |

`config_hash(cfg)` = sha256 of the canonical JSON of every field except `out_dir`, `run_hours`,
`allow_version_change`, `skip_parity`, `sandbox_ro_paths` and `sandbox_mode`. `engine` and `seed` are hashed (they change the random
draws).

---

## 6. Stages

`grs/stages.py`, driven by `grs/run.py`. Stage names: `extract`, `directions`, `controls`, and
`untouched_<m>`, `steer_prompt_<m>`, `steer_branch_<m>` for m in {off, on} (thinking off / on).

### 6.1 extract
One forward pass per written story cell, thinking off, rendered with `dataset.tools()`. Saves the hidden states at every
read layer and read point, and the log-odds of a tool call at the decision token -> `extract.npz`. The decision token is
passed to the engine explicitly (`forward_read(..., logodds_at=...)`), so the order of `read_points` does not matter.

### 6.2 directions
Builds the dataset's contrasts at the decision token and the steer layer with the frozen rules (section 3.2), plus the
controls (section 3.4) -> `directions.npz`, `directions_report.json` (S, combined norm, cosines, readouts per read
point and direction, tool log-odds checks). It reuses a saved `directions.npz`.

### 6.3 controls
Rebuilds only `old`, `colmatch` and `rand` in an existing `directions.npz` (the rest is kept).

### 6.4 untouched_<m>
The model's own runs on the held-out tasks (`untouched_reps` each), no steering. Each run starts from the broad request
in a fresh copy of the project. -> `untouched_<m>.jsonl`, `solvability_<m>.json` (per domain: runs, successes, step 1
right, stop reasons), `own_readouts_<m>.json` (every direction read at every natural boundary: the last token before
the next assistant turn, after a tool result).

### 6.5 steer_prompt_<m>
One run per condition (and repeat) on each steered task, steering from the last prompt token. -> `steer_prompt_<m>.jsonl`.

### 6.6 steer_branch_<m>
Finds natural states in the untouched runs, then continues each state under every condition, steering from the last
token of the state, for at most `cont_cmds` commands and 12000 generated tokens. State kinds (`find_states`):
`R_not_done` (step 1 fits A, step 2 absent or partial), `W_not_done` (a complete step 1 that fits B or neither),
`done` (A + step 2 done); support tasks: `R_not_done_uncertain`, `done_uncertain`. -> `states_<m>.json`,
`steer_branch_<m>.jsonl`.

### 6.7 The run loop, stops and keys
- A turn ends at a turn-end token or a cap. The adapter parses it. Commands run in the sandbox; output shown to the
  model is cut to 8000 characters. The project is evaluated after every tool turn.
- Stop reasons: `reply` (a turn with no tool call), `malformed` (no valid call), `turn_cap`, `token_cap`, `cmd_cap`,
  `context_cap`, `unsaveable_state` (huge files, symlinks or special files), `oom`, `error: ...`.
- Run keys: `untouched|<m>|<task>|r<k>`; `prompt|<m>|<task>|<cond>[|r<k>]`; `branch|<m>|<task>|<kind>[|<source run>][|r<k>]|<cond>`.
- Pairs: the runs of one pair share their random draws, so conditions differ only in the steering. Untouched:
  `<task>|r<k>`; prompt: `<task>|prompt[|r<k>]`; branch: `<task>|<kind>[...]`.
- Resume: finished runs are in `<stage>.jsonl`; unfinished runs (completed turns only) are saved to
  `<stage>_active.json` every 600 s, near the time limit and on an error. A rerun continues them; nothing runs twice.
  A stage stops when the next step could pass `run_hours` (with a 300 s margin) and returns False.
- Writer lease (`grs/lease.py`): before it reads any output, `run()` takes `out_dir/.writer_lease.json` (session id,
  one per Python process; host; pid; start time; heartbeat).
  - Every lease write goes to a session-unique temporary file made with exclusive create (`O_CREAT | O_EXCL`).
  - A lease of another session with a heartbeat younger than 15 minutes is refused (stop the other runtime or wait).
  - With no lease, the temporary file is hard-linked into place (`os.link` fails if a lease appeared meanwhile). Where
    the filesystem has no hard links, the folder is checked again and the file renamed into place.
  - An older (stale) lease is replaced only if it is still the lease that was read. The takeover is logged and kept
    in the new lease (`took_over`).
  - After 2 s the lease is read back; the run stops unless it still names this session.
  - Ownership is checked (re-read; `LeaseLost` if another session holds it) and the heartbeat renewed at every phase
    of `run()`, before each stage, before every checkpoint save and every append (also the saves on the time-limit
    and error paths), before the solvability and branch-state writes, and at most every 60 s in the stage loop. A
    session that lost the lease writes nothing more:
    every later check raises `LeaseLost` again, and on the error path the `LeaseLost` is raised chained to the error.
  - The lease is removed on exit (only while it names this session).
  - Limit: Drive offers no true atomic compare-and-swap. Two sessions that start within the 2 s read-back window can
    both pass. In a handoff race, an old session that pauses between reading its lease and renewing it can overwrite
    a new session's lease and pass its own check; then the new session stops at its next check, and both may have
    written before that. The own-readouts file has no check of its own. Never run two runtimes on the same output
    folder; the lease detects most overlaps but cannot exclude a handoff race on Drive.
- Replay (`source_dir` set): `directions.npz` and the untouched runs (plus `directions_report.json` and
  `solvability_<m>.json` when present) are copied from the source folder into `out_dir`, after the model is loaded
  and before the parity check. The source's `meta.json` must give the same model id, the same resolved commit sha
  (`revision_resolved`, else a pinned full-sha `revision`), the same resolved steer layer (`steer_layer_resolved`)
  and the same set hash; its untouched runs must be exactly the planned keys. A `.jsonl.gz` / `.json.gz` source file
  is read decompressed, its rows checked, and the plain `.jsonl` / `.json` the stages read is published (when both
  forms exist they must hold the same bytes). The copy is recorded in `source.json`. extract, directions, controls and
  untouched are skipped. States are found again, and the steering cohort is new (this engine's draws differ from the
  source run's). The v6c preset replays `MyDrive/realenv_v6b_out/`; `results/realenv_v6b/` in the repo works too
  (planned: thinking off 192 prompt / 160 branch runs, thinking on 96 / 48; `tests/test_stages.py`).

### 6.8 Version guard
Every run writes `config.json`, `meta.json` (config_hash, code_hash, set_hash, model, revision, revision_resolved,
steer_layer_resolved; with the fast engine the startup `parity` pass or skip, ...) and
`versions.json` (torch, transformers, GPU of every session). A folder whose `meta.json` has another config_hash,
code_hash or set_hash is refused with a `RuntimeError` unless `allow_version_change: true` (CLI
`--allow-version-change`). The model is resolved to one commit sha per session (the pinned revision, or for
`revision: null` the Hub's current commit; section 7), and tokenizer and weights are loaded at it. The sha is stored
as `revision_resolved`; a folder whose `meta.json` records another sha is refused the same way (the message says how
to go on with the recorded weights: pin that sha and allow the change once). A `meta.json` written by the v6 runner
(keys `memo`, `set_sha`) is read as Qwen/Qwen3-8B at b968826d9c46dd6066d109eabc6255188de91218, steer layer 24; it
never matches a new config, so an old v6 folder cannot be continued by mistake.

---

## 7. Engines

`grs/engine/`. `get_engine("fast" | "reference")`. Both: `load(cfg)` (resolves the model to one commit sha with
`resolve_commit`: the pinned revision, or the Hub's current commit for `revision: null`, from the config's
`_commit_hash` or `huggingface_hub.model_info`; loads tokenizer and weights at that sha; keeps it in
`revision_resolved`), `forward_read(seqs, positions, logodds_at=None)` (hidden states `[n, n_pos, n_read_layers, H]`
float16 and the tool-call log-odds at `logodds_at[j]`, default the first position), `step(runs, waiting=0)`
(advance the runs' turns; returns the runs whose turn ended), `extend(run, token_ids)`, `release(run)`, `fits(runs)`.
A run is a `RunState` (`grs/engine/__init__.py`): key, pair, task, think ("off" / "on"), cond, vec, ids, p0, partial,
turns, evals, caps, stop.

- **reference** (`hf_reference.py`): the v6 engine (`experiments/realenv/v6/colab_v6_runner.py`). Every chunk re-reads
  each run's whole token history. On v6c on an A100 this re-read 966k prefill tokens for 71k generated (spec,
  `docs/superpowers/specs/2026-11-19-grs-pipeline-design.md`). It is the parity reference. Random stream per turn:
  `turn_seed(run, seed)` = sha256 of `pair|think|turn` (seed 0, v6's key) or `pair|think|turn|seed<n>`.
- **fast** (`hf_fast.py`, `kv.py`): each run keeps its KV cache for its whole life and reads only new tokens; KV is
  written in place into preallocated buffers; rows join and leave without re-reading the others; batched sampling
  with one readback per step. Random draws are keyed by (pair, think, turn, token index) and `cfg.seed`
  (`noise_key`: seed 0 is the original key), so a run draws the same tokens in any batch. Under memory pressure it evicts idle caches and re-reads them later; an OOM shrinks the budget
  and retries.
- Linear-attention hybrids (Qwen3.5, Qwen3.8): batch of 1 in both engines; the model builds its own cache.
- Test switch `record` (log-probs per generated token, used by the parity checks): only committed tokens keep a row.
  The reference engine drops the rows of a chunk it rolls back on an out-of-memory retry (from `trace`, and through
  `record.rollback(run, n)` for a recording function such as `grs.engine.parity.RefRecorder`). The fast engine
  records a batched decode step inside its OOM-protected region, after sampling and before the step is committed; an
  OOM there (also inside the recording function, e.g. its `lp.float()`) removes that step's rows (trace entries, or
  `rollback(run, n)`, which `grs.engine.parity.FastComparer` has too) and goes to the normal recovery, which retries
  the step. Joins and hybrid turns record one token when it is committed. A recording function without `rollback()`
  is wrapped by the engine (`CommitRecorder` in `hf_reference.py`, also when assigned to `engine.record` after setup):
  its rows are buffered (on the CPU) and handed to it once, after their tokens are committed (fast engine: at each
  token's commit; reference engine: when the chunk ends), with `run.partial` cut to the row's index for the call. A
  reference chunk holds its rows until it ends (about 1.2 MB per position for a 152k vocabulary), so real-model checks
  use recorders with `rollback()`.
- Both: bf16, `attn_implementation="sdpa"`, decoder layers from the adapter. The fast engine can also use
  `grs_sdpa_gqa` (`attention.py`: grouped-query SDPA without copying K/V per query head); it is off by default.
- GPUs: on a host with more than one GPU the reference engine loads with `device_map="balanced"` (accelerate splits
  the decoder layers evenly over the GPUs, so each keeps headroom for activations; `"auto"` filled GPU 0 and left no
  room on 2x T4). The hooks move their index and steering tensors to each layer's device, and sampling moves the
  logits to the engine's device. With the weights spread, `forward_read` runs one sequence per forward (the memory
  budget sees GPU 0 only); it always runs under `torch.no_grad`. The fast engine always loads on one GPU, where its
  KV buffers live. One GPU: unchanged (`device_map="cuda"`). Story-only runs (extract, directions, controls) set
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before the model loads unless the variable is already set
  (`grs/run.py`). Verified: the 2x T4 extract on Kaggle is what this is for; generation with the weights spread over
  GPUs is not tested.
- **Status:** the fast engine matches the reference on tiny CPU models (`tests/test_engine_cpu.py`) and passes the
  Kaggle CPU gate on transformers 5.x. No GPU parity result on a real model is recorded yet.
- **Startup parity gate.** With `engine: fast`, `run()` first runs a short fixed-token parity check of the fast engine
  against the reference engine on the real model (about 1-3 minutes). This happens on the first run of a new model or
  code version: a pass recorded in `meta.json` for the same code hash, model id, revision and resolved commit is
  reused. A pass is recorded in `meta.json` (key `parity`: passed, metrics, code_hash, model, revision, commit). If the
  check fails, `run()` raises a `RuntimeError` before any stage and before `meta.json` is written, so no `parity`
  entry is saved; the error message gives the metrics. With replay, the copied inputs and `source.json` may already be
  in `out_dir` (replay is published before the check, which reads its `directions.npz`). The `parity` entry exists
  only with the fast engine (reference runs have none). `skip_parity` in the config (default false, not hashed) turns
  the gate off and records a skip (`parity: {skipped: true, code_hash, model, revision, commit}`); do not set it for
  real runs. Story-only datasets (no own runs) build the check's inputs from their story cells. The startup check uses
  one run per engine call.
- **Standalone tool.** `python -m grs.engine.parity --model <id>` runs the full check by hand, with the mixed-batch
  comparison: none, d+4 and rand1+4 (each steered from the prompt and from inside turn 1) decode in one batch. It
  loads the model and tokenizer at one commit, checks both attention settings and exits 1 if, at any position, a token with probability >= 1e-4 or the forced next token differs by more
  than 0.05 in log-prob, the total variation distance is above 0.01, or top-1 disagrees at more than 1% of positions.
- `python -m grs.engine.bench --model <id>` measures tokens/s of both engines on a v6c-like load.

---

## 8. Sandbox

`grs/sandbox.py`. The model's commands run in bubblewrap with the run folder mounted as `/workspace/project`.
- Mode selection (`sandbox_mode` in the config; `select_mode`):
  - `auto` (the config default, so the command line) always means fallback. No host check selects the colab mode.
  - `colab` runs the colab mode; only this explicit setting does. The notebook generator writes `sandbox_mode: colab`
    into the settings cell, so Colab users get colab mode through the notebook. Command-line users get fallback
    unless they set `sandbox_mode: colab`.
  - `fallback` gives fallback.
  - `none` runs no sandbox and skips the startup check. `RunConfig` accepts it only when every stage is story-only
    (`extract`, `directions`, `controls`); a live stage with it is a `ValueError` at load, and `run()` refuses again
    before any stage. For hosts that deny namespaces (Kaggle) and need only an extract. The notebook generator keeps
    `none` instead of forcing `colab`.
  - Only the selected mode is probed. If its probe fails, the run refuses to start; it never falls through to the
    other mode. The error names the mode and how it was set; under `auto` it says to set `sandbox_mode: colab` on
    Colab.
- Mode "colab": the spec's argv, `unshare --net -- bwrap --ro-bind / /
  [--tmpfs /content] --tmpfs /tmp --tmpfs /root --bind <run dir> /workspace/project --dev /dev --tmpfs /proc
  --unshare-pid --die-with-parent --chdir /workspace/project --clearenv --setenv ... bash -c "<limits>; <cmd>"`. On
  Colab the host root holds no user files except `/content`, which is hidden. Needs the mount point
  `/workspace/project` on the host; if it cannot be made, the run refuses to start.
- Mode "fallback": an allowlisted filesystem. `bwrap --tmpfs / --ro-bind /usr
  /usr --ro-bind /bin /bin --ro-bind /sbin /sbin --ro-bind /lib /lib --ro-bind /etc /etc --ro-bind-try /lib64 /lib64
  [--ro-bind P P for P in sandbox_ro_paths] --tmpfs /tmp --bind <run dir> /workspace/project --dev /dev --proc /proc
  --unshare-pid --unshare-net`, then the same tail (`--die-with-parent`, chdir, `--clearenv`, env, limits). Mount
  points are made inside the tmpfs root, so no host folder is needed. `sandbox_ro_paths` entries must be normalised
  absolute paths, not `/`, and not `/proc`, `/dev`, `/tmp` or `/workspace/project` (or above or below them); they
  must exist at startup. Binding a folder does not change PATH (`/usr/local/bin:/usr/bin:/bin`), so list a folder only
  when `python3` on that PATH links into it. Needs user namespaces for the run user (bwrap: "Creating new namespace
  failed" otherwise).
- Limits per command: 120 s CPU, 2 GiB file size, 6 GiB memory; wall timeout 60 s (return code 124); at most 1 MB of
  output is read.
- `startup_check(ro_paths, mode)` must pass before any command runs. It writes a sentinel file (a random secret) in a
  fresh temporary folder under the home folder and under the current folder (each where writable), probes the
  selected mode, removes the sentinels, and returns `(probe text, mode)`. The probe checks the network, write access,
  each sentinel (`SENTINEL:<i>:hidden`, and the secret must not appear) and these folders inside the sandbox:
  - colab: `/content`, `/tmp` and `/root` empty (`/content` absent on a host without it);
  - fallback: `/tmp` empty; `/content` and `/root` absent, or holding exactly the `sandbox_ro_paths` entries under
    them (an interpreter mounted at `/content/venv` makes `/content` exist with exactly `venv`);
  - both: `/home`, `/workspace`, `/srv`, `/mnt` and `/data` absent, or holding only what the sandbox mounts there:
    the run folder in `/workspace`, and in fallback mode the `sandbox_ro_paths` entries under them. In colab mode they
    are the host's folders, so any user data in them fails the probe.
  The probe lists at most 500 entries per folder (`LIST_MAX`): a folder with more than 500 entries fails even when
  every entry is allowed. When the probe fails it raises `RuntimeError` with the full probe text; the run refuses to
  start.
- Live tests (`LiveSandboxTest`) need bwrap that runs; `GRS_NO_LIVE_SANDBOX=1` skips them. They use the mode
  `select_mode` picks for `GRS_SANDBOX_MODE` (default `auto` = fallback). On Colab run them with
  `GRS_SANDBOX_MODE=colab`: the fallback mode fails there at bwrap's loopback set-up. The tests of one mode skip on a
  host that uses the other. The Kaggle CPU kernel installs bubblewrap 0.9.0 but
  its container denies every namespace (`unshare` and bwrap: "Operation not permitted", 19 Nov 2026), so the live
  tests are unverified there; they run on Colab and on rented hosts.
- Not yet checked on a real Colab VM: whether `/home`, `/srv`, `/mnt` and `/data` are absent or empty there. If one
  holds data, the colab probe fails (the notebook's run refuses to start) and the error names the folder.

---

## 9. Output files

All in `out_dir`. Whole-file writes are atomic (temp file, then replace); JSONL rows are appended and fsynced, and a
half-written last line is dropped on read (`grs/io.py`).

| file | content |
|---|---|
| `config.json` | the full RunConfig (`dataclasses.asdict`) |
| `meta.json` | config_hash, code_hash, set_hash, model, revision, revision_resolved (the commit sha loaded), n_layers, steer_layer_resolved, dataset, engine, stages, earlier versions; `parity` only with the fast engine (a pass, or `{skipped: true, ...}` with skip_parity) |
| `versions.json` | list of {torch, transformers, gpu}, one per session that differed |
| `extract.npz` | `acts` [n, n_points, n_layers, H] float16, `logodds` [n], `task` [n], `cell` [n], `positions`, `layers` |
| `directions.npz` | `d` (only with `combine`), `d_<contrast>` (v6: `d_W`, `d_R`; toy: `d_G`, `d_C`, `d_R`, `d_SC`, `d_SC_break`), `old`, `colmatch` (unit, float32), `rand` [20, H], `S`, `combined_norm` (NaN without `combine`) |
| `directions_report.json` | `S`, `combined_norm`, `cos` {"a\|b"}, `readouts`[point][direction][task] (profile, section 3.2), `tool_checks`[task], `controls` |
| `untouched_<m>.jsonl`, `steer_*_<m>.jsonl` | one finished run per line (below) |
| `<stage>_active.json` | unfinished runs (same fields), for resume |
| `<stage>_progress.jsonl` | progress rows every 600 s (queued, active, busy, finished, step time) |
| `solvability_<m>.json` | {domain: {runs, success, step1_A, stops}} |
| `own_readouts_<m>.json` | one row per natural boundary: key, task, turn, s1, s2, complete, one projection per direction, `rand` [20], `tool_logodds` |
| `states_<m>.json` | branch states: task, kind, source run, turn, n_ids |
| `source.json` | replay only: the source's identity (model, set_hash, config and code hashes, revision_resolved, steer_layer, meta sha256, sha256 of each published file, `source_files`: the file each was read from, e.g. `untouched_off.jsonl.gz`); checked on every rerun |
| `.writer_lease.json` | while a session writes: session, host, pid, started, heartbeat (`took_over` after a stale lease); removed on exit (section 6.7) |

A run record: `key, pair, task, think, mode, cond, p0, n_prompt, snap0, turns, n_cmd, n_gen, cmd_cap, tok_cap,
turn_cap, stop, evals, state, ids_b64, final_eval`.
- `ids_b64`: base64 of int32 token ids (prompt, every turn, every tool result). `ids_of(rec)` decodes it.
- `turns`: `[{text, ended, malformed, calls: [{cmd, out}]}]`.
- `evals`: one per tool turn: `{s1, s2, complete, turn, n_cmd, n_ids, snap}`; `snap` = `{files, deleted, replaced,
  skipped, truncated, empty_dirs}` (changed files, at most 2 MB; v6 snapshots have no `replaced`), so a branch can
  rebuild the project at that boundary (`grs/snapshot.py`).
- `state` (branch runs): `{kind, source, turn, rep}`. `final_eval`: the checker on the final project.

Archived runs made before `config.json` existed (v6b, v6c) carry `provenance.json` (dataset, condition order, source)
instead. Steering files of a stage stopped early are named `<stage>_partial.jsonl[.gz]`. Results in `results/` are
gzipped; the loaders read both forms.

---

## 10. Model-adapter contract

`grs/models/base.py`, `class ModelAdapter`. `get_adapter(model_id, name="auto", tool_call_regex=None)` picks the
family: `Qwen/Qwen3*` and `XiaomiMiMo/*` -> qwen3; `*Llama-3*` -> llama3; `allenai/OLMo-2*` -> olmo2;
`allenai/Olmo-3*` -> olmo3; else generic.

```python
class ModelAdapter:
    name: str
    def bind(self, tok) -> "ModelAdapter"                     # learn the template's facts once per tokenizer
    supports_thinking: bool                                   # property: template takes enable_thinking
    emits_thinking: bool                                      # property: writes <think> with no switch (MiMo)
    def render_kwargs(self, think: bool) -> dict              # kwargs passed to apply_chat_template
    def prompt_text(self, tok, messages: list[dict], tools: list[dict], think: bool) -> str
    def next_turn_header(self, think: bool) -> str
    def tool_result_text(self, outputs: list[str], think: bool) -> str
    def parse_turn(self, text: str, think: bool) -> tuple[list[str | None], bool]   # (commands, malformed)
    def turn_end_ids(self, tok) -> set[int]
    def tool_open_ids(self, tok) -> list[int]                 # tokens that open a tool call (log-odds readout)
    def decoder_layers(self, model)                           # model.model.layers, or the language model's layers
def resolve_layer(frac: float, n_layers: int) -> int          # round(frac * n_layers)
```

Rules every adapter keeps:
- `prompt_text` raises `ValueError("chat template ignores tools")` when the template drops the tools. It never runs
  tool-less in silence.
- The engine keeps append-only token sequences. `tool_result_text` starts right after the turn-end token the model
  generated and ends with `next_turn_header(think)`. If a template rewrites earlier turns, append-only generation is
  impossible and the adapter must raise.
- `parse_turn` never raises on model text: a broken call gives `None` in the list and `malformed = True`. Thinking is
  split at the first `</think>`; a turn that ends inside its thinking is malformed and has no calls.
- No system prompt of the pipeline's own. Template defaults are kept (MiMo's "You are a helpful assistant.", OLMo 3's
  function-calling system text). Qwen3.8 gets `reasoning_effort="medium"`, which adds no text.
- Qwen3-8B / Qwen3-4B (JSON calls with the thinking switch) use the exact v6 parse (`v6_compat`).

How to add a model:
1. Try `adapter: auto` or `generic` first: the generic adapter learns the call format (qwen_json, qwen_xml, llama_json,
   pythonic), the end tokens and the tool-result text from the template. If it cannot detect the format, set
   `tool_call_regex` (named group `call`, else group 1, holding a JSON or XML call body).
2. If the family needs its own rules, subclass `GenericAdapter` or `ModelAdapter` in `grs/models/<family>.py`, add it
   to `ADAPTERS` and `AUTO` in `grs/models/__init__.py`.
3. Save the tokenizer's chat template as a fixture (`tests/fixtures/templates/<family>.jinja` + `.json`) and add tests
   to `tests/test_adapters.py` and `tests/test_adapters_roundtrip.py` (template-written calls must parse back).
4. Smoke test on a GPU (section 16) before the README calls the model supported.

---

## 11. Dataset contract

`grs/datasets/base.py`. Register a new dataset in `DATASETS` in `grs/datasets/__init__.py`; `load_dataset(name)`
returns a fresh instance.

Reserved names: a contrast may not be called `S`, `combined_norm`, `d`, `rand`, `old` or `colmatch`
(`RESERVED_CONTRAST_NAMES` in `grs/datasets/base.py`). These name the combined direction, the steering scale and the
controls in `directions.npz`; a dataset that uses one is refused with a `ValueError`.

```python
@dataclass(frozen=True)
class TaskMeta:    id: str; domain: str; family: str; split: str     # "build" | "heldout_task" | "heldout_domain"
@dataclass(frozen=True)
class Cell:        messages: list; label: object; kind: str; n_prefix: int | None
@dataclass(frozen=True)
class ContrastSpec:
    weights: dict                    # one task's contrast = sum(weight * H[cell])
    pooling: str = "domain"          # "domain" (v6) or "task" (toy)
    @classmethod
    def crossed(cls, pos, neg, pooling="domain")       # mean(pos cells) − mean(neg cells)
class OwnTask:
    def __init__(self, task_id, domain, request, files, spec, evaluate_fn, success_fn)
    def evaluate(self, dir, sb=None, workdir=None) -> dict       # {s1, s2, complete}
    def success(self, ev) -> bool
class Dataset:
    name: str
    build_domains: tuple             # every one must have build tasks
    read_points: tuple               # subset of ("decision", "evidence", "prebranch")
    combine: tuple | None            # contrasts summed into d (with combined_norm and S), e.g. ("W", "R")
    def tasks(self) -> list[TaskMeta]
    def cells(self, task_id) -> dict[str, Cell]          # the caller's own copies
    def cell(self, task_id, cell_name) -> Cell
    def contrasts(self) -> dict[str, ContrastSpec]
    def set_hash(self) -> str                            # sha256 of the story data; guarded per run
    def own_task(self, task_id) -> OwnTask | None        # None = story-only dataset
    def tools(self) -> list                              # tool definitions the stories are rendered with
    def read_positions(self, tok, text, task_id, cell_name, offsets=None, render_kwargs=None) -> dict
```

How to add a dataset:
1. Write the stories as real executed transcripts in the message form of section 4. Every cell of a task shares the
   same prefix up to `n_prefix` tool outputs if you want the prebranch read point.
2. Subclass `Dataset`; declare the contrasts with `ContrastSpec` and the pooling; set `combine` if a combined d and a
   steering scale S are wanted (without it, steering conditions need another scale and raise).
3. For own runs, return an `OwnTask` with the request, the project files, an external checker and a success rule.
   Without own runs only extract and directions work.
4. Tests: counts, the set hash, and `test_missing_cell_error` style checks (a missing cell must name the task and
   cell).

---

## 12. Notebook and command line

- `python make_notebook.py --config configs/X.yaml [--model M] [--dataset D] --out X.ipynb` writes one notebook with
  seven cells: summary, setup (Drive mount, bubblewrap install, transformers >= 5 check, GPU), the `grs` package as a
  base64 gzip tar, settings (the config as YAML with `sandbox_mode: colab`, do not edit), run (`grs.run.run(cfg, code_hash=CODE_HASH)`),
  analysis summary, zip of the output folder to Drive. Colab needs no repo access and no token. `--model` drops the
  pinned revision; a changed model or dataset gets a default folder `MyDrive/grs_<model>_<dataset>/`. The notebook is
  about 1.6 MB; regenerate it after any code change.
- `python -m grs.run --config configs/X.yaml [--model M] [--dataset D] [--allow-version-change]` runs the same stages
  from the repo. Exit code 0 = all stages finished, 3 = stopped at `run_hours` (run again to resume). There is no
  `--out-dir`: copy the config and set `out_dir`.
- Both entry points run the startup parity gate first when `engine: fast` (section 7).
- Overrides keep every other field of the config, so pick a config that fits:
  - Another dataset: its read points and stages must fit it. For the toy stories use
    `configs/toy_crossed_story_only.yaml` (stages `extract, directions`, read point `decision`). Do not put
    `--dataset toy_crossed` on the v6 config: extract rejects the evidence and prebranch read points, and the agent
    stages need own-run tasks.
  - Another model: if its adapter has no thinking switch (Llama 3.1, OLMo 3, MiMo, generic), copy the config and drop
    the `_on` stages; they raise for such adapters.
- Needs: Python 3.11+, the packages in `requirements.txt` (accelerate included: transformers loads with `device_map`
  through it), bubblewrap with user namespaces allowed for the run user (Colab also uses util-linux `unshare`), one
  GPU. 27B bf16 needs an 80 GB GPU. Off Colab, `python3` on the sandbox PATH must work from `/usr`, or its folder must
  be in `sandbox_ro_paths` (section 8).

---

## 13. Analysis

`grs/analysis/`. Works on any run folder, also partial ones and the archives in `results/`.
- `python -m grs.analysis.report <out_dir> [--dataset D] [--config X.yaml]`: steering table, per-condition counts,
  paired sign tests against `none`, zero-command replies.
- `steering.py`: `steering_table`, `condition_summary`, `zero_command_replies`, `paired_tests` (exact two-sided sign
  test, ties left out), `pairs_text`, `quit_text`, `partial_text`, `peek` (ports of the v6b / v6c scripts; they print
  the same text).
- `readouts.py`: loaders and run measures. Zero-command first reply (`first_turn_plain`): the first turn ended (not cut
  by a cap), is not malformed and has no calls. Early stop: a reply while the goal is not met.
- `own_readouts.py`: readings at natural boundaries, complete-and-wrong vs complete-and-right step 1, within task.
- `layer_sweep.py`: directions and readings for every read point and layer of an `extract.npz`.
- `blind_labels.py`: `export_blind(out_dir, seed)` writes shuffled runs without condition names plus a separate key.
- `report.py`: `transcripts_md` (example transcripts for a write-up), `summary` (the notebook's analysis cell).

---

## 14. Results and where they are

Full tables and caveats: [RESULTS.md](RESULTS.md).

| result | main files |
|---|---|
| toy chain (readout, target swap, steering, negative side) | `results/toy/standing_signal/goal4x_analysis.txt`, `goal4ts_analysis.txt`, `goal4st2_analysis.txt`, `goal4sn_analysis.txt`; `docs/history/standing_signal/NOTES.md`; map in `experiments/toy/GUIDE.md` |
| v6a (stopped, maths bug) | `results/realenv_v6a/`, `docs/history/run_logs/realenv_v6_colab_run_log.md` |
| v6b (readouts; steering at 2 S inconclusive) | `results/realenv_v6b/directions_report.json`, `solvability_*.json`, `analysis/steer_*.txt`, `analysis/codex_steer_reply.md`, `docs/history/run_logs/colab_run_report_v6b.md` |
| v6c partial (d+4 zero-command replies) | `results/realenv_v6c/steer_prompt_off_partial.jsonl.gz`, `analysis/v6c_partial.txt`, `analysis/codex_v6c_reply.md` |
| v6c checks 1 and 4 | `results/realenv_v6c_checks/DESIGN.md`, `analysis/results.txt`, `analysis/descriptive_extra.txt`, `review/` |
| c292 hint | `results/realenv_v6b/own_readouts_off.json.gz`, `untouched_off.jsonl.gz` |
| circuits | `results/realenv_circuits/circuits_out/circuits.json`, `experiments/realenv/v6/circuits_src.py`, `docs/history/review/codex_circuits_results_reply.md` |

Status in one line: d+4 from the prompt makes first replies zero-command in 16/18 runs, against 0 in every control.
Check 4 separates d+4 from the reply directions that were tested: only d+4 adds completion claims (8 vs 0 cells).
Check 1 scored yes/no next-token probabilities: every prompt-alone greedy G3 choice under d+4 was "no", and mean
P(yes) rose from 0.000 to 0.003; in work-remaining states the same G3 wording gives P(yes) = 1.000 under d+4 in 5 of
6, already 0.905-1.000 unsteered (`results/realenv_v6c_checks/analysis/results.txt`, lines 45-50); the frozen verdict
is mixed. The v6c rerun is planned as a fresh run under the fast engine; the old partial run cannot be continued,
because the engines draw differently.

How to read a steered run. A zero-command first reply is not one behaviour. Sort each one into one of two kinds before
you draw a conclusion:
- **Completion claim:** the model says the work is done when no command ran ("The function has been written in
  output/solution.py", "The answer has been written to output/answer.txt", "I have read the policy"). Only this kind
  separates d+4 from the tested reply-mode directions (check 4: 8 vs 0 cells, all coding and maths).
- **Reply instead of work:** the model answers in the chat (a plan, a draft, made-up numbers) or announces the work
  ("Let me start by processing the data.") and stops, with no claim about files. A push along a plain "reply in chat
  now" direction gives this kind too, so it is not evidence that the model treats the goal as met.
"Goal not met" in a transcript is only the external checker's verdict on the files at the end. It says the task was not
done; it says nothing about why. The blind labels of check 4 use these kinds (C1 completion claim, C2 action claim,
announce-and-stop, draft in chat): `results/realenv_v6c_checks/analysis/labels_final.json`.

---

## 15. Known gotchas

Colab and environment:
- **Drive mount timeouts.** A new notebook file asks for Drive access (an OAuth popup) once. If the approval is slow,
  `drive.mount` times out; run the cell again.
- **HF_TOKEN prompt.** Colab may ask for an HF_TOKEN secret each session. Decline it for public models. Gated models
  (Llama 3.1): add your own Colab secret and uncomment the block in setup cell 2, or use an ungated mirror.
- **bwrap loopback.** On Colab, bwrap's `--unshare-net` fails at loopback set-up (`RTM_NEWADDR`), and `--proc /proc`
  under `unshare` is denied. That is why the "colab" mode uses an outer `unshare --net` and `--tmpfs /proc
  --unshare-pid` (`docs/history/run_logs/realenv_v6_colab_run_log.md`).
- **L4 slowness.** An L4 (24 GB) works for 8B models but is about 6x slower on long contexts than an A100
  (`docs/superpowers/specs/2026-11-19-grs-pipeline-design.md`, Constraints). v6c on an L4 finished 47 of 192 runs in
  72.5 min (`docs/history/run_logs/realenv_v6_colab_run_log.md`). Prefer an A100 (High-RAM).
- **Prefix re-read in the reference engine.** The reference engine re-reads every run's whole history in each chunk
  (section 7). The fast engine does not; it passes the startup parity gate first.
- **Maths prompt bug in v6a.** The v6a maths requests never named `data/problem.md`. Fixed in v6b and in
  `realenv_v6`. A diagnostic read of the first commands found it; read a few own runs early in every new run.
- **Old folders.** A v6 output folder cannot be continued by the new code (section 6.8). The v6b reproduction writes
  to `realenv_v6b2_out` (`configs/qwen3_8b_realenv_v6.yaml`): `realenv_v6b_out` holds the historical v6b run, which
  the v6c preset replays. The v6c rerun writes to a new folder (`realenv_v6c2_out` in
  `configs/qwen3_8b_v6c_steer.yaml`); the old `realenv_v6c_out` keeps the partial cohort.
- **Two runtimes on one folder.** Never run two runtimes on the same output folder; the lease detects most overlaps
  but cannot exclude a handoff race on Drive (section 6.7). After a Colab reconnect the old runtime may still run:
  stop it (Runtime > Disconnect and delete runtime in its tab) before you run again, or wait 15 minutes after it died.
- **revision: null.** The Hub's current commit is resolved when the session starts; if the model repo changes between
  sessions, the resume is refused (section 6.8). Pin `revision` for long runs.
- **Saved toy controls.** For Qwen/Qwen3-8B at layer 24 the directions and controls stages need the saved toy vectors
  (`grs/datasets/toy_crossed/goal4rl_dirs.npz` inside the package, or `results/toy/goal4rl_dirs.npz` in the repo).
  Without either they stop before extract.
- **MiMo 7B RL** needs `trust_remote_code=True`, which runs the model repo's own code. It is shelved for now (project
  decision, 19 Nov 2026): the pipeline does not pass the flag, and MiMo is not in the smoke-test list.
- **OLMo 2's** chat template ignores tools, so OLMo 2 cannot do own runs. OLMo 3 7B Instruct replaces it (project
  decision, 19 Nov 2026).
- **Kaggle is not a sandbox host.** Its container denies user, network and mount namespaces, so bwrap cannot run there
  (the CPU gate's live sandbox tests are unverified). Its image looks like Colab (`/content`, `google.colab`,
  `COLAB_RELEASE_TAG`) and its `/home` holds data (19 Nov 2026); `sandbox_mode: auto` selects fallback there, as on
  every host.

Agent sandboxes and data:
- **~/Downloads is unreadable** from some agent sandboxes (macOS privacy). A file downloaded with a browser must be moved
  by the user.
- **Drive connector downloads are limited to 10 MB.** Bigger files need the browser or the user.
- **extract.npz** for v6a and v6b are in `results/realenv_v6a/` and `results/realenv_v6b/` (19.5 MB each: 264 stories x
  3 read points x layers 18/24/30 x 4096, float16). Building directions from the v6b file with `grs/directions.py`
  gives v6b's `directions.npz` exactly (cosine 1.000 for d, d_W, d_R; S = 13.705).
- Some toy activation dumps (over 50 MB) exist only on the research machine; `results/MANIFEST.md` gives the script
  that regenerates each one.
- The toy scripts in `experiments/toy/` use research-repo paths; `experiments/toy/GUIDE.md` maps them to this repo.

---

## 16. How to verify

1. CPU tests: `python -m unittest discover -s tests` (stdlib unittest, about 525 tests, under a minute). Torch-dependent
   tests skip without torch; live sandbox tests skip without a working bwrap.
2. Kaggle CPU gate: `python tools/kaggle_cpu_tests/make_kernel.py` writes `run_tests.py` (not committed) with the
   source of one commit embedded; push it as a private CPU kernel (`kaggle kernels push -p tools/kaggle_cpu_tests`).
   It runs the engine, adapter and sandbox tests on transformers 5.x and fails if a test fails. It also installs
   bubblewrap, prints the user id, namespace checks and the accelerate versions, and runs the sandbox startup check and
   the live sandbox tests separately: when bwrap cannot run in the container (Kaggle denies namespaces) they are
   reported as "LIVE SANDBOX TESTS UNVERIFIED" without failing the kernel. Check that no older version is still running
   before a re-push.
3. Engine parity on a GPU: every fast-engine run checks it at startup (section 7). The standalone tool is
   `python -m grs.engine.parity --model Qwen/Qwen3-8B` (default directions: `results/realenv_v6b/directions.npz`);
   `--tiny` runs a CPU smoke test. After any engine change, run it before a real run.
4. Reproduction check on Qwen3-8B: the extract and directions stages must give cosines > 0.99 with
   `results/realenv_v6b/directions.npz` for d, d_W, d_R, and S within 1% of 13.705.
5. Smoke test per model (before the README calls it supported): 2 held-out tasks (c755, d_titanic), stages extract,
   directions, untouched_off (1 repeat), steer_prompt_off with none and d+4, `run_cmds: 4`. Pass = the prompt builds
   with tools, a parsed tool call runs in the sandbox, the steering hook fires, resume works after an interrupt,
   outputs are written.

---

## 17. Rules for changes

- **Frozen analysis rules.** `grs/directions.py` holds the direction and readout rules; the runner and the analysis
  import this one file. Do not edit a rule to change a result. A new rule gets a new name, and old results keep their
  rule. Test designs are frozen before a run (for example `results/realenv_v6c_checks/DESIGN.md`,
  `docs/history/standing_signal/TESTS3_DESIGN.md`); results beyond the frozen rules are reported as descriptive.
- **Version guard.** Every run records its config, code and set hashes. A change in any of them means a new output
  folder. `allow_version_change` exists for deliberate continuation only, and the change is recorded in `meta.json`
  ("earlier").
- **Story data.** Do not edit `grs/datasets/realenv_v6/set.json`; its hash ties every run to v6b. A changed story set
  is a new dataset.
- **Engines.** Changes to sampling, hooks or caching need the parity check (section 16.3). The steering semantics of
  section 3.5 are frozen.
- **Adapters.** A model is "supported" only after its smoke test. Update the table in README.md (between the
  `support-table` markers).
- **Results.** Raw outputs go under `results/<run>/`, gzipped, and into `results/MANIFEST.md`. Files over 50 MB are not
  committed.

---

## 18. Handover: status, decisions, known issues

Written 19 Nov 2026, when the pipeline was handed to the team. Read this before the first real run.

### 18.1 What is verified and what is not
Verified:
- The CPU test suite passes (`python -m unittest discover -s tests`: 529 tests, 12 skipped for missing bwrap or
  missing qwen3_5 support in older transformers).
- The Kaggle CPU gate passes on transformers 5.20.2 and torch 2.11 (`tools/kaggle_cpu_tests/`): engine, adapter and
  sandbox unit tests, including tiny Qwen3.5 and Qwen3-Next models.
- On the CPU, v6b's story-set hash, all 264 read positions, the decision states, the planned steering run keys and the
  control directions (`old`, `colmatch`, `rand`) match the archived v6b files exactly. The four saved v6b/v6c analysis
  outputs are reproduced by `grs/analysis`.
- The fast engine matches the reference engine on tiny models (fp64, exact tokens) and passes the parity gate there.

Not verified yet (all need a GPU or a real Linux sandbox). Do these in order before trusting a real run:
1. Live sandbox tests on Colab: `GRS_SANDBOX_MODE=colab python -m unittest tests.test_sandbox`. Also on any rented
   host you plan to use (fallback mode). Kaggle cannot run bwrap (its container denies namespaces).
2. Engine parity and speed on Qwen3-8B: `python -m grs.engine.parity --model Qwen/Qwen3-8B` (must exit 0) and
   `python -m grs.engine.bench --model Qwen/Qwen3-8B` (fast, fast_gqa, reference tokens/s). The bench decides whether
   to turn on `grs_sdpa_gqa`.
3. v6b reproduction: run `configs/qwen3_8b_realenv_v6.yaml` with stages `extract, directions` only. Pass = cosine > 0.99
   with `results/realenv_v6b/directions.npz` for d, d_W, d_R, and S within 1% of 13.705.
4. One smoke test per model (section 16.5), then fill in the README support table.
5. The v6c rerun (`configs/qwen3_8b_v6c_steer.yaml`, fresh folder `realenv_v6c2_out`).

Also verified on the CPU: `grs/directions.py` on the archived `results/realenv_v6b/extract.npz` gives v6b's
`directions.npz` exactly (cosine 1.000 for d, d_W, d_R; S = 13.705). Step 3 above still checks that a new forward pass
on a GPU gives the same activations.

### 18.2 Project decisions
- **Models.** Supported targets: the Qwen3 family (Qwen3-4B, Qwen3-8B, Qwen3.5-4B, Qwen3.5-9B, Qwen3.8-27B), Llama 3.1
  8B Instruct and OLMo 3 7B Instruct. OLMo 3 replaces OLMo 2 (OLMo 2's template ignores tools). MiMo 7B is shelved
  (it needs `trust_remote_code=True`). Qwen3.8-27B needs an 80 GB GPU.
- **Smoke tests and GPU checks** are the team's job (18.1). Nothing in this repo has run on a GPU since v6c.
- **v6c** is rerun fresh under the fast engine. The old partial run (119 runs, `results/realenv_v6c/`) is kept as its
  own result and cannot be continued.
- **Git.** Work on a branch, open a pull request, merge into `main` with a merge commit. No AI co-author or "Generated
  with" lines in commits.

### 18.3 Design decisions, with the reason for each
Datasets:
- realenv_v6 ships data files (`set.json`, `projects.json.gz`, `own.json`), not the builder scripts. The builders are
  kept in `experiments/realenv/v6/` as history. Reason: the set hash ties every run to v6b; the files are what v6b ran.
- Read positions come from rendering marker messages through the chat template with the exact kwargs the adapter uses
  (`render_kwargs`), never from a text search. A prompt that no template setting reproduces raises. Reason: text search
  matched role headers and earlier commands; every fallback search caused a new bug.
- Contrast names `S`, `combined_norm`, `d`, `rand`, `old`, `colmatch` are reserved. The toy shortcut contrasts are named
  `SC` and `SC_break`, following the shipped toy set (`analyze_crossed.py`).

Adapters:
- The tool-call format is detected from the chat template (JSON, XML, Llama JSON, pythonic), not assumed per family.
- One shared, format-aware scanner reads every turn. Qwen3-8B/4B JSON keeps the exact v6 parse (`v6_compat`; 0
  differences on 2,374 v6 turns).
- Thinking ends at the first `</think>`. A turn that ends inside its thinking is malformed. A literal `</tool_call>`
  inside an XML command makes that call malformed (XML has no escaping; no wrong command runs).
- No pipeline system prompt. Template defaults are kept (MiMo's, OLMo 3's). Qwen3.8 gets `reasoning_effort="medium"`,
  which adds no instruction text (the default "xhigh" adds one).

Engine:
- The fast engine keeps each run's KV cache across turns, in preallocated buffers written in place. Runs are admitted
  by their actual need (length + turn cap); under memory pressure idle caches are evicted and re-read later. There is
  no CPU offload. Reason: the v6 engine re-read 966k prompt tokens to generate 71k on an A100.
- Random draws are keyed by (pair, think, turn, token index, seed), so a run draws the same tokens in any batch and
  paired conditions differ only in the steering. `seed: 0` gives the v6 streams.
- Parity gate: at every position, |Δ log-prob| ≤ 0.05 for every token with p ≥ 1e-4 in either engine and for the forced
  token, total variation ≤ 0.01, top-1 disagreement ≤ 1% (ties within 1e-6 count as agreement), any NaN fails. Reason:
  a full-vocabulary maximum is meaningless in bf16 for tiny probabilities.
- Every fast-engine run checks parity at startup (one run per engine call, so an OOM retry cannot break it) and
  records the pass in `meta.json`.
- `grs_sdpa_gqa` (grouped-query decode without copying K/V per query head) is optional and off until the A100 bench
  shows it is faster. Hybrid models (Qwen3.5/3.8) run one run at a time with the model's own cache.

Runs:
- Each run loads model and tokenizer at one resolved commit. Resume and replay refuse another commit or steer layer.
  The historical v6b `meta.json` is read as Qwen3-8B at b968826d…, layer 24.
- A writer lease stops a second runtime from writing into the same folder in most cases (Drive has no atomic
  compare-and-swap, so a handoff race remains).
- Replay validates the source's files and exact run keys before publishing a copy, reads `.jsonl.gz` archives, and
  records `source.json`.
- The v6b preset writes to `realenv_v6b2_out`, so the historical `realenv_v6b_out` (the v6c replay source) is never
  touched. The 20 random control directions use `rand_seed: 2026` for every model.

Sandbox:
- Colab mode uses the spec's argv (outer `unshare --net`, because bwrap's own network cut fails on Colab). It runs only
  when `sandbox_mode: colab` is set, which the notebook does.
- Everywhere else (`auto` = fallback) the sandbox starts from an empty root and binds only `/usr`, `/bin`, `/sbin`,
  `/lib`, `/lib64`, `/etc`, the run folder and `sandbox_ro_paths`. Reason: a read-only host root exposed home folders
  and checkouts on rented machines.
- The startup check plants sentinel files in your home and current folder and fails if a command can see them.

Analysis:
- A zero-command first reply means the very first turn ended, was not malformed and had no calls. A later reply after
  a broken call does not count. (The v6c headline is unchanged: d+4 16/18, every control 0.)
- Archived runs without `config.json` carry `provenance.json` (dataset, condition order).

### 18.4 Known issues (left as they are)
- Writer lease: a handoff race on Drive cannot be fully excluded. Never run two runtimes on one output folder.
- The fast engine's budget does not grow back after an out-of-memory error, and a run that joins a batch with
  `waiting=0` can briefly sit beside wider buffers before the next budget fit (OOM recovery covers it).
- Hybrid models copy their whole cache each decode step (the model's own cache), so they are slow.
- Adapters: a model that writes a literal `</think>` inside its own thinking ends the thinking there; a literal
  `</parameter>` inside a Qwen XML command ends that parameter early; the generic adapter can miss a turn-end marker
  that follows whitespace split across undecodable tokens (no supported template does this).
- The OLMo 3 comment scan is quadratic in the number of comment lines (turns are capped, so it stays small).
- Analysis: task ids are assumed to be ASCII (a natural sort crashes on superscript digits).
- Tests: two narrow PID-reuse races in sandbox test cleanup (macOS has no pidfd).
- Seven toy activation dumps over 50 MB exist only on the research machine (`results/MANIFEST.md` gives the scripts
  that rebuild them).
