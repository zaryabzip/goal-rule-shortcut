# goal-rule-shortcut pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Overwrite `zaryabzip/goal-rule-shortcut` with a plug-and-play pipeline (library + Colab notebook generator + CLI) that reproduces the goal-status direction work (toy stories and realenv v6) on any tool-calling chat model, plus full docs, results and raw data.

**Architecture:** One package `grs/` (config, model adapters, sandbox, datasets, frozen direction rules, a fast HF engine with the v6 engine kept as reference, agent stages, analysis). `make_notebook.py` embeds the package source + one dataset into a self-contained `.ipynb` (Drive output, resume); `python -m grs.run --config X.yaml` runs the same code on a rented GPU. Datasets and models plug in through small interfaces.

**Tech Stack:** Python 3.11+, torch, transformers >= 5 (bf16, sdpa), numpy, PyYAML; bubblewrap + util-linux `unshare` for the sandbox; stdlib `unittest` for tests (no pytest needed locally); Colab + Google Drive as the main runtime.

**Spec:** `docs/superpowers/specs/2026-11-19-grs-pipeline-design.md` (copied from the research repo's `docs/2026-11-19-grs-pipeline-design.md`).

## Global Constraints
- Old repo content moves to `legacy/` unchanged (git mv), nothing deleted.
- Commits: no AI co-author or "Generated with" lines; README may say "AI-assisted with Claude Code". Commit after every task; push only at the end (user asked for the push).
- No secrets or tokens in any notebook or file; the generated notebook never asks for GitHub access; HF token only via the user's own Colab secret for gated models.
- Engine: HF transformers, bf16, `attn_implementation="sdpa"`; the v6 engine stays as `grs/engine/hf_reference.py`; the fast engine must match it on fixed tokens before any real run.
- Steering semantics are frozen: add `sign * dose * S * unit(direction)` to the output of decoder layer `L-1` (HF hidden state L) at every absolute position `>= p0` of that run; prompt steering `p0 = last prompt token`; branch steering `p0 = last token of the state`.
- Sandbox: outer `unshare --net --`, then `bwrap --ro-bind / / --tmpfs /content --tmpfs /tmp --tmpfs /root --bind <run dir> /workspace/project --dev /dev --tmpfs /proc --unshare-pid --die-with-parent --chdir /workspace/project --clearenv`; refuse to run if the startup check fails.
- Layers are given as depth fractions; Qwen3-8B read/steer layer 24 of 36 = 0.667; v6 grab layers 18/24/30 = 0.5/0.667/0.833.
- Every run writes its full config, code hash, dataset hash and versions to the output folder and refuses a folder made by a different config/code unless `allow_version_change=True`.
- realenv_v6 story-set hash must equal `6cb49d90027060f3...` (prefix of v6 `set_sha`), so a Qwen3-8B run reproduces v6b's deterministic stages.
- Files over 50 MB are not committed; they go in `results/MANIFEST.md` with their Drive path.

## Review Focus
- A model whose chat template ignores `tools=` or renders tool calls differently: the adapter must raise a clear error at prompt build, not silently run tool-less (test in Task 3).
- Generated text with two tool calls, unparseable JSON, or a call inside `<think>`: parsed as in v6 (calls list with None + malformed flag), never crashes the stage (test in Task 3).
- A Colab disconnect or time limit mid-stage: rerun resumes finished and checkpointed runs without duplicates (test in Task 7).
- An L4 (24 GB) vs A100 (80 GB) vs a 27B model: the memory budget scales and OOM retries with a smaller batch instead of dying (test in Task 6).
- A dataset missing a cell or a build domain: direction building fails with the task id and cell named (test in Task 5).

---

### Task 1: Repository skeleton and legacy move

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `.gitignore`, `grs/__init__.py`, `tests/__init__.py`, `docs/superpowers/specs/2026-11-19-grs-pipeline-design.md`, `docs/superpowers/plans/2026-11-19-grs-pipeline.md`
- Move: every existing top-level item (README.md, AGENTS.md, run.py, probe.py, pipeline.ipynb, domains/, data/, requirements.txt) into `legacy/` with `git mv`
- Test: `tests/test_layout.py`

**Interfaces:**
- Produces: importable package `grs` with `grs.__version__ = "0.1.0"`.

- [ ] **Step 1:** Clone `zaryabzip/goal-rule-shortcut` (use `git clone --depth 1`; the full clone timed out twice at 120 s, run it in the background with a 15 min limit). `git mv` all old top-level items into `legacy/`.
- [ ] **Step 2:** Write `tests/test_layout.py`: `test_legacy_kept` asserts `legacy/run.py`, `legacy/probe.py`, `legacy/domains/coding.py` exist; `test_package_imports` asserts `import grs; grs.__version__ == "0.1.0"`.
- [ ] **Step 3:** Run `python -m unittest tests.test_layout -v`; expect FAIL (no grs).
- [ ] **Step 4:** Add `grs/__init__.py`, `pyproject.toml` (name `grs`, python >= 3.11, deps numpy, torch, transformers>=5, pyyaml), `requirements.txt` (same, pinned to the versions in v6b's `versions.json`: torch 2.14.1, transformers 5.22.1), `.gitignore` (outputs/, *.npz under outputs, __pycache__). Copy the spec and this plan into `docs/superpowers/`.
- [ ] **Step 5:** Run the tests; expect PASS. Commit `chore: move October pipeline to legacy/, add grs skeleton`.

### Task 2: Run config

**Files:**
- Create: `grs/config.py`, `configs/qwen3_8b_realenv_v6.yaml`, `configs/qwen3_8b_v6c_steer.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `@dataclass RunConfig` with fields `model: str`, `adapter: str = "auto"`, `revision: str | None`, `dataset: str`, `stages: list[str]`, `read_layers: list[float] = [0.5, 0.667, 0.833]`, `steer_layer: float = 0.667`, `read_points: list[str] = ["decision", "evidence", "prebranch"]`, `prompt_conds: list[str]`, `branch_conds: list[str]`, `prompt_reps: dict[str,int]`, `branch_reps: int`, `steer_tasks: str = "solved"|"all"`, `branch_kinds: list[str]`, `state_per: str = "task"|"run"`, `run_cmds: int = 20`, `cont_cmds: int = 3`, `turn_cap: dict = {"on": 12288, "off": 2048}`, `ctx_cap: int = 32000`, `sampling: dict = {"off": [0.7, 0.8, 20], "on": [0.6, 0.95, 20]}`, `out_dir: str`, `source_dir: str | None`, `run_hours: float = 11`, `gpu_frac: float = 0.95`, `seed: int = 0`; `load_config(path: str, **overrides) -> RunConfig`; `config_hash(cfg) -> str` (sha256 of the canonical JSON).
- Condition strings: `"none"`, `"<dir><sign><dose>"` e.g. `"d+4"`, `"rand1-4"`, `"colmatch+4"` (dose optional, default 2.0), parsed by `parse_cond(s) -> tuple[str | None, float, float]` (name, sign, dose).

- [ ] **Step 1:** Write tests: `test_v6b_config_values` loads `configs/qwen3_8b_realenv_v6.yaml` and asserts `model == "Qwen/Qwen3-8B"`, `stages == ["extract","directions","untouched_off","steer_prompt_off","steer_branch_off","untouched_on","steer_prompt_on","steer_branch_on"]`, `run_cmds == 20`, `turn_cap["on"] == 12288`; `test_parse_cond` asserts `parse_cond("d+4") == ("d", 1.0, 4.0)`, `parse_cond("rand1-4") == ("rand1", -1.0, 4.0)`, `parse_cond("old+") == ("old", 1.0, 2.0)`, `parse_cond("none") == (None, 0.0, 0.0)`; `test_hash_stable` asserts the hash is equal for two loads and changes when `run_cmds` changes; `test_override` asserts `load_config(p, model="Qwen/Qwen3-4B").model == "Qwen/Qwen3-4B"`.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement `grs/config.py`; write the two YAMLs from the v6b settings cell and the v6c settings cell (`experiments/realenv/v6/colab/realenv_v6c_steer.ipynb` cell 4: conds `none,d+4,d-4,rand1+4,rand1-4,rand2+4,colmatch+4,colmatch-4`, reps off 2 / on 1 / branch 2, `steer_tasks: all`, `branch_kinds: [R_not_done]`, `state_per: run`, `cont_cmds: 6`, `source_dir` = v6b output).
- [ ] **Step 4:** Run; expect PASS. Commit `feat: run config with condition parsing and hashing`.

### Task 3: Model adapters

**Files:**
- Create: `grs/models/__init__.py`, `grs/models/base.py`, `grs/models/qwen3.py`, `grs/models/llama3.py`, `grs/models/olmo2.py`, `grs/models/generic.py`, `tests/fixtures/tool_outputs/*.txt`
- Test: `tests/test_adapters.py`

**Interfaces:**
- Produces: `class ModelAdapter` with `prompt_text(tok, messages: list[dict], tools: list[dict], think: bool) -> str`, `parse_turn(text: str, think: bool) -> tuple[list[str | None], bool]` (commands, malformed), `turn_end_ids(tok) -> set[int]`, `tool_result_text(outputs: list[str], think: bool) -> str`, `next_turn_header(think: bool) -> str`, `decoder_layers(model) -> torch.nn.ModuleList`, `tool_open_ids(tok) -> list[int]`, `supports_thinking: bool`; `get_adapter(model_id: str, name: str = "auto") -> ModelAdapter` (auto: `Qwen/Qwen3*`, `XiaomiMiMo/*` -> qwen3; `*Llama-3*` -> llama3; `allenai/OLMo-2*` -> olmo2; else generic); `resolve_layer(frac: float, n_layers: int) -> int` = `round(frac * n_layers)`.
- Qwen3 behaviour copied from v6: tool calls `<tool_call>{"name": "bash", "arguments": {"command": ...}}</tool_call>`, answer part = text after `</think>` when thinking is on, malformed when the `<tool_call>` count differs from full matches, or a turn ends inside thinking.

- [ ] **Step 1:** Save real generated turns as fixtures from v6b/v6c jsonl (`runs/realenv_v6b/steer_prompt_on.jsonl`, `runs/realenv_v6c/steer_prompt_off_partial.jsonl`): one clean single call, one two-call turn, one malformed, one ended-in-thinking, one plain reply.
- [ ] **Step 2:** Tests: `test_qwen_parse_matches_v6` asserts `parse_turn` equals the v6 `close_turn` parse for every fixture (re-implement v6's regex check inline in the test as the oracle); `test_resolve_layer` asserts `resolve_layer(0.667, 36) == 24`, `resolve_layer(0.5, 36) == 18`, `resolve_layer(0.667, 40) == 27`; `test_auto_adapter` asserts the family mapping above; `test_qwen_prompt_matches_v6` (skipped without network) asserts `prompt_text` for c755's broad request equals v6 `prompt_ids` text for Qwen/Qwen3-8B; `test_template_without_tools_raises` asserts a tokenizer whose template drops tools raises `ValueError("chat template ignores tools")`.
- [ ] **Step 3:** Run; expect FAIL.
- [ ] **Step 4:** Implement the adapters. Llama 3.1: JSON tool call in the assistant turn (`{"name": ..., "parameters": ...}` and `<|python_tag|>`), `<|eot_id|>`/`<|eom_id|>` end tokens, results as `ipython` role; OLMo 2 and generic: render with the tokenizer template, detect the call format from the template, regex configurable via `tool_call_regex` in the config. Mark Llama/OLMo/MiMo/generic as "untested until smoke test" in a module docstring.
- [ ] **Step 5:** Run; expect PASS. Commit `feat: model adapters (qwen3, llama3, olmo2, generic)`.

### Task 4: Sandbox

**Files:**
- Create: `grs/sandbox.py`
- Test: `tests/test_sandbox.py`

**Interfaces:**
- Produces: `sandbox_argv(cmd: str, run_dir: str, env: dict) -> list[str]` (exact argv of the Global Constraints), `run_cmd(cmd, run_dir, timeout=60, out_bytes=...) -> tuple[str, int]` (v6 `sb` behaviour: output cap, timeout kill of the process group), `startup_check() -> str` (v6 probe: network blocked, `/content` hidden, write works; raises `RuntimeError` with the probe text otherwise).

- [ ] **Step 1:** Tests: `test_argv_order` asserts argv starts `["unshare", "--net", "--", "bwrap", "--ro-bind", "/", "/"]` and contains `"--tmpfs", "/proc"` and `"--unshare-pid"` and not `"--unshare-net"`; `test_env_cleared` asserts `"--clearenv"` precedes the first `--setenv`. Live tests skipped unless `shutil.which("bwrap")`.
- [ ] **Step 2:** Run; FAIL. **Step 3:** Port `sb`, `_probe` from `experiments/realenv/v6/colab_v6_runner.py:124-180`. **Step 4:** PASS. **Step 5:** Commit `feat: bubblewrap sandbox with unshare network cut`.

### Task 5: Datasets and frozen direction rules

**Files:**
- Create: `grs/datasets/base.py`, `grs/datasets/realenv_v6/__init__.py` (+ `tasks_*.py`, `projects/`, `own_eval.py` ported from `experiments/realenv/v6/`), `grs/datasets/toy_crossed/__init__.py` (+ `set.json` from `experiments/grs_crossed/data/set.json`), `grs/directions.py`
- Test: `tests/test_datasets.py`, `tests/test_directions.py`

**Interfaces:**
- Produces: `class Dataset` with `name`, `tasks() -> list[TaskMeta]` (`TaskMeta(id, domain, family, split)`), `cells(task_id) -> dict[str, Cell]` (`Cell(messages, label, kind, n_prefix)`), `contrasts() -> dict[str, ContrastSpec]`, `build_domains: tuple[str, ...]`, `own_task(task_id) -> OwnTask | None` (request, project files, `evaluate(dir) -> dict(s1, s2, complete)`, `success(eval) -> bool`), `set_hash() -> str`; `load_dataset(name) -> Dataset`.
- `grs/directions.py`: `build_directions(dataset, H: dict[task][cell] -> np.ndarray) -> dict` (keys `W`, `R`, `d`, `combined_norm`, `S`, generalised from `v6_analysis.build_directions`), `profile(H_task, d) -> dict` (same keys as v6), `random_directions(dim, n, seed) -> np.ndarray`, `boot(x, seed=0, n=10000)`.
- realenv_v6 contrasts: `W` = (AA + BB − AB − BA)/2, `R` = v6's r; toy_crossed contrasts: `G` = (AA + BB) − (AB + BA) on design G, `C` = same on design C (column match), `R` and `S` designs as in `experiments/grs_crossed/DESIGN.md`.

- [ ] **Step 1:** Tests: `test_v6_hash` asserts `load_dataset("realenv_v6").set_hash().startswith("6cb49d90027060f3")`; `test_v6_counts` asserts 24 tasks, 11 cells each, splits build 12 / heldout_task 6 / heldout_domain 6; `test_toy_counts` asserts the toy set's task and transcript counts equal `experiments/grs_crossed/SET_REPORT.txt`; `test_directions_match_v6` builds directions on fixed random H (seed 0, dim 64) with both `grs.directions` and the original `v6_analysis.py` (imported from `experiments/realenv/v6/`) and asserts `np.allclose` for `W`, `R`, `d`, `S`; `test_missing_cell_error` deletes one cell and asserts `KeyError` whose message names the task id and cell.
- [ ] **Step 2:** FAIL. **Step 3:** Port. Keep `own_eval` byte-identical to `v6_own_eval.py` (the hash check covers stories; add a test that own-eval source equals the v6 file). **Step 4:** PASS. **Step 5:** Commit `feat: datasets (realenv_v6, toy_crossed) and frozen direction rules`.

### Task 6: Engines (reference and fast)

**Files:**
- Create: `grs/engine/__init__.py`, `grs/engine/hf_reference.py`, `grs/engine/hf_fast.py`, `grs/engine/hooks.py`, `grs/engine/parity.py`
- Test: `tests/test_engine_cpu.py` (skips without torch), GPU check via `python -m grs.engine.parity`

**Interfaces:**
- Consumes: `ModelAdapter.decoder_layers`, `resolve_layer`, `RunConfig.sampling/gpu_frac`.
- Produces: `class Engine` with `load(cfg) -> None`, `forward_read(seqs: list[list[int]], positions: list[list[int]]) -> tuple[np.ndarray, np.ndarray]` (acts `[n, n_pos, n_read_layers, H]` float16, tool-call log-odds at the first position), `step(runs: list[RunState]) -> list[RunState]` (advance every given run's current turn until it ends or hits a cap; returns runs whose turn ended); `RunState` fields as v6 `new_run` (`ids`, `partial`, `p0`, `vec`, `turn_cap`, ...); `get_engine(name: "fast"|"reference")`.
- hf_fast design (Codex speed review, `experiments/realenv/review/codex_speed_reply.md`): per-run KV kept across turns and batch changes (store each run's cache, ingest only tokens after its cursor); preallocated per-batch KV buffers (no `DynamicCache` concatenation per step); finished rows leave the batch at once and waiting runs join without re-prefilling the others; batched sampling (fp32 top-k 20, strict `cs - p > top_p`) with one `.tolist()` readback per step and per-run noise keyed by `(pair, think, turn, step)`; CPU offload of parked caches only under memory pressure; OOM -> roll back the step, shrink the batch, retry.
- Steering via `hooks.py`: same semantics as v6 `steer_hook` (vector at absolute positions `>= p0`, in prefill slices and decode).

- [ ] **Step 1:** Port `hf_reference.py` from v6 (`forward_read`, `gen_chunk`, `sample_rows`, `pick_batch`, hooks) behind the `Engine` interface, no behaviour change.
- [ ] **Step 2:** Write `parity.py`: on given token sequences, compare next-token log-probs of fast vs reference at positions before/after `p0`, steered (`d+4` from `runs/realenv_v6b/directions.npz`) and unsteered, after a simulated tool turn, and in a mixed batch (none, d+4, rand1+4); print max abs diff and top-20 agreement; exit 1 if max abs log-prob diff > 0.05 or top-1 disagreement > 1%.
- [ ] **Step 3:** CPU test with a tiny random `Qwen3ForCausalLM` config (2 layers, hidden 64) when torch is present: `test_fast_matches_reference_tiny` (greedy, 3 turns, steered rows) asserts identical tokens; `test_no_reprefill` asserts the fast engine's prefill token counter equals the sum of new tokens per turn (no history re-read); `test_oom_shrinks_batch` simulates an OOM on the first step and asserts the step completes with a smaller batch.
- [ ] **Step 4:** Implement `hf_fast.py` until the CPU tests pass (they run on Colab/Kaggle if no local torch; record the run).
- [ ] **Step 5:** GPU parity + speed on Qwen3-8B (Colab A100, the user's units, ask before running): `python -m grs.engine.parity --model Qwen/Qwen3-8B` passes, and a v6c-like benchmark (12 runs x 6 turns) reports tokens/s for both engines. Commit `feat: fast HF engine with KV reuse; reference engine kept for parity`.

### Task 7: Stages and driver

**Files:**
- Create: `grs/stages.py` (extract, directions, untouched, steer_prompt, steer_branch, readout_own, find_states, ready_tasks), `grs/run.py` (CLI + notebook entry, resume, checkpoints, version guard), `grs/io.py` (atomic json, jsonl, Drive-safe writes)
- Test: `tests/test_stages.py`

**Interfaces:**
- Consumes: `RunConfig`, `Dataset`, `Engine`, `run_cmd`, `build_directions`.
- Produces: `run(cfg: RunConfig) -> bool` (False when stopped by the time limit); per stage output files with v6 names (`extract.npz`, `directions.npz`, `directions_report.json`, `untouched_<m>.jsonl`, `solvability_<m>.json`, `own_readouts_<m>.json`, `states_<m>.json`, `steer_prompt_<m>.jsonl`, `steer_branch_<m>.jsonl`, `*_active.json`, `*_progress.jsonl`, `meta.json`, `versions.json`, `config.json`).
- Replay: when `source_dir` is set, directions and untouched runs are read from it (v6c behaviour) after checking its `meta.json` hashes.
- Stage `controls`: extracts the toy_crossed G and C stories on the same model and builds `old` (G) and `colmatch` (C) with the toy rules, plus 20 random unit directions (seed from config), saved into `directions.npz` next to `d`, `d_W`, `d_R`; so control conditions exist on any model. For Qwen3-8B the toy vectors from `results/toy/goal4rl_dirs.npz` are also loadable for comparison.

- [ ] **Step 1:** Tests with a fake engine (deterministic scripted turns) and a 2-task toy dataset: `test_resume_no_duplicates` (stop after N runs via a tiny `run_hours`, rerun, assert each run key appears once and the total equals the planned count); `test_version_guard` (change `run_cmds`, rerun into the same folder, assert `RuntimeError` mentioning `allow_version_change`); `test_replay_reads_source` (source_dir with saved untouched runs; assert no untouched stage runs and steering uses its states).
- [ ] **Step 2:** FAIL. **Step 3:** Port stage logic from `colab_v6_runner.py` (untouched, readout_own, ready_tasks, steer_prompt, find_states, steer_branch, run_stage) onto `Engine.step`; keep v6 file formats. **Step 4:** PASS. **Step 5:** Commit `feat: stages and resumable driver`.

### Task 8: Analysis

**Files:**
- Create: `grs/analysis/readouts.py`, `grs/analysis/steering.py`, `grs/analysis/own_readouts.py`, `grs/analysis/layer_sweep.py`, `grs/analysis/report.py`, `grs/analysis/blind_labels.py`
- Test: `tests/test_analysis.py`

**Interfaces:**
- Produces: `steering_table(out_dir) -> str`, `paired_tests(out_dir, ref="none") -> list[dict]` (sign tests on success, early stop, zero-command first reply, commands), `zero_command_replies(out_dir) -> dict[cond, tuple[int,int]]`, `own_wrong_vs_right(out_dir) -> dict`, `layer_sweep(extract_npz, dataset) -> str`, `transcripts_md(out_dir, dataset, tasks) -> str`, `export_blind(out_dir, seed) -> tuple[path, key_path]`.

- [ ] **Step 1:** Tests on the committed v6b/v6c result files: `test_v6b_counts` asserts success none 9, d+ 9, d- 11, d_W+ 9, d_R+ 14, old+ 11, rand1+ 12 (17 cells each); `test_v6c_zero_command` asserts d+4 16/18 and 0 for every other condition on `results/realenv_v6c/steer_prompt_off_partial.jsonl.gz`.
- [ ] **Step 2:** FAIL. **Step 3:** Port `runs/realenv_v6b/analysis/*.py` and `runs/realenv_v6c/analysis/*.py`. **Step 4:** PASS. **Step 5:** Commit `feat: analysis (readouts, steering tables, own readouts, sweeps, reports)`.

### Task 9: Notebook generator

**Files:**
- Create: `make_notebook.py`, `grs/notebook_cells.py`
- Test: `tests/test_notebook.py`

**Interfaces:**
- Consumes: `RunConfig`, `load_dataset`.
- Produces: `make_notebook(cfg_path: str, out: str, **overrides) -> str`; cells: (1) markdown summary of the config, (2) setup: Drive mount, `apt-get install -y bubblewrap`, version checks (transformers >= 5), GPU name, (3) embedded package: base64 gzip tar of `grs/` + the dataset, unpacked to `/content/grs_pkg` and put on `sys.path`, (4) settings: the config as YAML text, printed, marked "do not edit", (5) run: `grs.run.run(cfg)`, (6) analysis summary, (7) zip results to Drive.

- [ ] **Step 1:** Tests: `test_notebook_valid_json` (nbformat-free: json load, 7 cells, `metadata.colab.gpuType == "A100"`); `test_embedded_package_roundtrip` (decode cell 3 in a temp dir, import `grs`, assert `grs.__version__` and that `load_dataset("realenv_v6").set_hash()` matches); `test_no_secrets` (no "token", "HF_TOKEN", "ghp_" in any cell source except the comment explaining the optional Colab secret).
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: self-contained Colab notebook generator`.

### Task 10: History, results and raw data

**Files:**
- Create: `experiments/toy/` (copy `experiments/grs_crossed/` and the goal-status parts of `experiments/standing_signal/` with their inputs and print-outs), `experiments/realenv/` (copy `experiments/realenv/`), `results/realenv_v6a/`, `results/realenv_v6b/`, `results/realenv_v6c/`, `results/toy/`, `results/MANIFEST.md`, `docs/history/` (designs, `review/` Codex replies, NOTES, run logs)
- Test: `tests/test_results_present.py`

- [ ] **Step 0:** Also place today's circuit work (from the other session, 19 Nov): `experiments/realenv/v6/circuits_src.py`, `pack_circuits.py` (Kaggle kernel skipidypop/goal-circuits-v6), `neuron_goal_src.py`, `pack_neuron_goal.py` -> `experiments/realenv/v6/`; results `runs/realenv/circuits_out/` (circuits.json, circuits_attr.npz, stdout.txt, log) and `runs/realenv/neuron_goal_out/` -> `results/realenv_circuits/`; reviews `experiments/realenv/review/codex_circuit*_{msg,reply}.md`, `codex_carrier2_*` -> `docs/history/review/`; `runs/standing_signal/toy_and_steered_examples.md` -> `docs/history/`.
- [ ] **Step 1:** Download from Drive: small files with the Drive connector; files > 10 MB (`realenv_v6b_out/extract.npz` 19.5 MB, `realenv_v6b_out.zip` 17 MB, `realenv_v6_out/` large files) through the user's Chrome (approved 19 Nov). gzip jsonl files.
- [ ] **Step 2:** Test: `test_results_present` asserts every file listed in `results/MANIFEST.md` as "in repo" exists, and none exceeds 50 MB.
- [ ] **Step 3:** Copy and write the manifest (in repo vs Drive-only with path and size). **Step 4:** PASS. **Step 5:** Commit `data: toy and realenv history, raw results, manifest`.

### Task 11: README, AGENTS.md, RESULTS.md

**Files:**
- Create: `README.md`, `AGENTS.md`, `RESULTS.md`

- [ ] **Step 1:** RESULTS.md: toy chain (separation 49/50 +27.2 [23.6, 30.7]; needs-the-goal 18.4 vs 27.3, 41/50; target swap 67/81 +9.16; teacher-forced steering 17.5 vs 9.9 / 5.7; own-run steering +4 sd 20/20 vs 11/20 random, 8/20 colmatch, false done claims 19/20 vs 2/20, 4/20; negative side weak; caveats), v6a (maths requests never named data/problem.md; stopped), v6b (readouts table; solvability off 4/24, on 5/24; steering at 2S inconclusive, Codex-checked), v6c partial (d+4 from the prompt: 16/18 zero-command first replies vs 0/85 controls, held-out domains 10/10, tasks 6/8; 6/16 explicit false claims; reply-mode vs belief open), own-run belief vs truth hint (c292), circuits on the written-story assay only (32 decision-token heads chosen on the 3 build domains remove 93-102% of the request-scope x missing-deliverable interaction on held-out tasks in 5 domains, random 32 heads 1-31%; the d_R clamp at layer 24 alone removes 38-104%; behaviour flips small; Codex: a "candidate continuation circuit", not a goal circuit), each with source file paths. Have Codex check every number against the files (read-only) and fix what it finds.
- [ ] **Step 2:** README.md: what the project asks, the method in plain words with the c755 2x2 example and formulas, findings summary (link RESULTS.md), quick start (Colab: `python make_notebook.py --config configs/... --out x.ipynb`, upload to Colab, set GPU, Run all; CLI on a rented GPU), how to add a model (adapter + smoke test) and a dataset (Dataset interface), supported-model table filled from Task 12, environment notes (A100 vs L4 speed, Drive OAuth per new notebook, decline HF_TOKEN unless gated, sandbox requirements), "AI-assisted with Claude Code".
- [ ] **Step 3:** AGENTS.md: everything an agent needs: repo map, every file format (stories, cells, run records, outputs), every stage and formula (DoM rules, S, steering semantics, read points, layers), the toy and v6 stories with one full example each, results with paths, known gotchas (Colab Drive mount timeouts, bwrap loopback, HF_TOKEN prompt, L4 slowness, prefix re-read in the reference engine, maths prompt bug in v6a), how to verify (tests, parity), rules for changes (frozen analysis rules, version guard).
- [ ] **Step 4:** Commit `docs: README, AGENTS.md, RESULTS.md`.

### Task 12: Smoke tests per model family

**Files:**
- Create: `configs/smoke_qwen3_4b.yaml`, `configs/smoke_qwen3_8b.yaml`, `configs/smoke_qwen35_4b.yaml`, `configs/smoke_qwen35_9b.yaml`, `configs/smoke_qwen38_27b.yaml`, `configs/smoke_llama31_8b.yaml`, `configs/smoke_olmo2_7b.yaml`, `configs/smoke_mimo_7b.yaml`, `results/smoke/<model>/`

- [ ] **Step 1:** Each smoke config: dataset realenv_v6, 2 held-out tasks (c755, d_titanic), stages extract, directions, untouched_off with 1 rep, steer_prompt_off with conds none,d+4, `run_cmds: 4`, `run_hours: 0.5`.
- [ ] **Step 2:** Run each on Colab (A100; 27B on A100 80 GB) or Kaggle (models <= 9B), after the user confirms GPU use at that time. Pass = prompt builds with tools, at least one parsed tool call executes in the sandbox, steering hook fires (log line), resume works after an interrupt, outputs written.
- [ ] **Step 3:** Reproduction check on Qwen3-8B (full extract + directions, no agent runs): cosine of new `d`, `d_W`, `d_R` with `results/realenv_v6b/directions.npz` > 0.99 and S within 1% of 13.705; else stop and report.
- [ ] **Step 4:** Fill the README support table (verified / failed with reason). Commit `test: smoke results per model family`.

### Task 13: Final review and push

- [ ] **Step 1:** Codex read-only review of the whole branch (bugs, docs vs code, claims vs results); fix every finding (user rule).
- [ ] **Step 2:** `python -m unittest discover -v` passes locally (CPU-only tests) and on Colab (torch tests).
- [ ] **Step 3:** Push to `zaryabzip/goal-rule-shortcut` main (user asked to push and overwrite). Report the commit range and the README link.
