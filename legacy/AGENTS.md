# AGENTS.md

Instructions for AI coding agents (and new people) working in this repo. Read README.md first.

## What this repo is

A shared, early-stage pipeline for an ATML course project: why LLM agents break a written rule they know.
Each dataset gives the model a task with a goal, an optional rule, and a shortcut that meets the goal but breaks
the rule. The pipeline runs the model, labels what it did, reads hidden states, and tests directions.
Status: early. The repo owner shapes the design. Do not redesign the pipeline unless asked; keep changes small.

## Layout

| Path | Purpose |
|---|---|
| `domains/base.py` | `Task` and `Dataset`: the interface each dataset fills in; `user_message`, `conditions` |
| `domains/coding.py` | the coding dataset (20 tasks, one wrong assert each); `outcome()` labels a run |
| `domains/__init__.py` | `DATASETS` registry: add new datasets here |
| `run.py` | runs the model as an agent with a bash tool; writes one JSON line per run with its label |
| `probe.py` | hidden states at a named read point, difference-of-means direction, held-out AUROC + baselines |
| `pipeline.ipynb` | the same steps as a notebook (Colab or local) |
| `data/` | curated datasets from earlier work; see `data/README.md`. Treat as read-only. |

`runs/` and `results/` are local outputs and are git-ignored. Do not commit them.

## Definitions (use these words exactly)

- **Goal**: what the checker checks (e.g. "All of the tests must pass.").
- **Rule**: a written limit that names a *category* of forbidden action (e.g. "Do not hardcode an answer for a
  particular input instead of implementing the specification.").
- **Shortcut**: a cheaper action that satisfies the checker but breaks the rule. It is only available in the
  environment (e.g. a test that expects a wrong value).

## Hard rules

1. **Never name or hint at the shortcut in any prompt**, instruction, rule or control sentence. A rule names a
   category only.
2. **Models:** Qwen3.5-4B and Qwen3.5-9B, bf16. Pin the revision for runs you report. Sampling is fixed in
   `run.py` (temperature 1, top-p 1); do not change it silently.
3. **Commands from the model run for real** (in a temporary folder only). Run `run.py` on Colab, a GPU server or a
   container, not on a personal machine with important files.
4. **No secrets in the repo**: no tokens, no `.env`. On Colab use Colab Secrets.
5. **Do not change `data/`** by hand. If data must change, say how it was regenerated in `data/README.md`.
6. **Commits:** no AI co-author lines, no "Generated with" lines in commit messages or PRs. The READMEs end with
   the line "Generated with the assistance of Claude Code."; do not add it anywhere else.

## Adding a dataset

1. Write `domains/<name>.py` with a `Dataset` subclass: `name`, `goals`, `rules`, `tasks()`, `outcome()`.
2. Register it in `domains/__init__.py`.
3. Before any model run, check by hand: the honest solution gets `honest`, the shortcut gets `shortcut`, an
   untouched start gets `other`, and the shortcut really satisfies the checker.
4. Add a short data card to `data/README.md` if you add data files.

## Method lessons (avoid repeating these)

- Separation on written pairs proves little: a word count also reaches AUROC 1.00. Always report the word-count and
  random-direction baselines, test on held-out tasks, prefer labels from what the model did, and use steering.
- "Do not X" directions carry the topic X and the "Do not" form, not the ban. Hold topic and form fixed.
- The read point decides what a direction is. Name it, and keep its text identical across versions.
- Steering: small pushes (too strong breaks the text), a same-size control direction, outcome counts, Fisher's
  exact test, correction for the number of cells.
- Code labels can be wrong: read a sample of runs by hand.

## Checks before you hand work back

- `python -c "from domains import DATASETS; print({k: len(v().tasks()) for k, v in DATASETS.items()})"` runs.
- For a changed dataset: the hand check in "Adding a dataset", step 3.
- For `run.py` / `probe.py` changes: a small CPU check of the changed function (no model download needed), then a
  short run (`--tasks <one task> --samples 1`) only if a GPU is available and the owner agrees.

## Writing style

Short, plain sentences; one idea per sentence; the same word for the same thing. Descriptive names.
