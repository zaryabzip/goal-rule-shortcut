# What goes where

A plan for turning `main` into the repository of the paper "Separating Goal Persistence from Rule Following in Language Model Agents". Nothing is
deleted before this list has been looked at. This page itself goes away with the last step.

- **stays**: on `main` as it is, or with small changes
- **branch**: leaves `main`; it is kept on the branch `earlier-experiments`, which is `main` as it was
- **replaced**: something newer with the same task takes its place on `main`; the old one is kept on the branch too

## What is on main now

| Path | What it is | What happens | Reason |
|---|---|---|---|
| `README.md` | front page of the December experiment | replaced | step 6 |
| `AGENTS.md` | guide for changing the code | replaced | describes the old package |
| `configs/` (3 files) | settings of the old command line | branch | `settings/` of the new package takes over |
| `directions/qwen3.5-9b/bf16/goal_rule.npz` | GOAL and RULE from requests that differ in one sentence | branch | only their results are in the paper (last appendix) |
| `directions/qwen3.5-9b/bf16/written.npz` | GOAL and RULE from Helium's and the first Astra transcripts | branch | not in the paper |
| `docs/annotation/` (4 files) | how the December runs were labelled | replaced | the paper has other labels now (appendix "Annotation") |
| `docs/how_steering_works.md` | one page with a picture | replaced | same idea, other layers, other read points |
| `docs/method.md`, `docs/results.md`, `docs/paper_results.md`, `docs/situations.md` | the December experiment | branch | not in the paper |
| `docs/references.md` | list of papers | branch | `paper/refs.bib` is the list of the paper |
| `goalrule/` (32 files) | the old package | replaced | one package only: the newer one, which grew out of this one |
| `goalrule/engines/vllm_engine.py`, `requirements-vllm.txt` | vLLM | branch | the new package runs our own engine only; the vLLM runs of the paper keep the program that made them |
| `goalrule/notebook.py`, `goalrule/launcher.py` | notebook for Colab and Kaggle | replaced | `make_notebook.py` of the new package |
| `jobs/projects.json.xz`, `jobs/package_stand_ins.json` | the 21 small projects with the validation situations | stays | the same files are in the new package |
| `jobs/earlier_test.json` | how the 22 situations were chosen | branch | not in the paper |
| `paper/` (21 files) | draft of 26 December | replaced | step 5 |
| `results/1_rule_and_goal/` (480 runs), `results/2_goal_with_rule/` (224), `results/3_written_goals/` (384) | the runs of 26 December | branch; **320 runs stay** | the last appendix of the paper prints ten rows from these three rounds, so their runs, labels and key stay as `results/earlier_construction/` |
| `results/README.md` | | replaced | |
| `scripts/paper_tables.py`, `scripts/situations.py` | tables of the old draft | replaced | one command for each section |
| `tests/` | tests of the old package | replaced | the new package brings its own; what still fits is carried over |
| `transcripts/short_stories.json.xz` | the 344 texts of the older GOAL and RULE | branch | not the building set of the paper |
| `transcripts/helium/`, `transcripts/astra/` | written transcripts of 26 December | branch | not the building set of the paper |
| `requirements.txt`, `.gitignore` | | stays, adapted | |

## What comes in

| Section of the paper | Folder on main | Runs | Where they lie now |
|---|---|---|---|
| 2, the building set | `transcripts/` | 256 transcripts, 32 jobs | `written_v5_astra/four.jsonl` |
| 2, GOAL and RULE | `directions/` | computed from the building set at layers 8 to 31 | `colab_fast_layers/out/four_box.npz` (63 MB, has to be cut to what is used) |
| 3, layers: reading | `results/layers/` | the 256 transcripts at 24 layers | `colab_fast_layers/out/states16_first.npz` (302 MB: only the projections come in) |
| 3 and appendix, layers: steering | `results/layers/` | 18 rows of 24 | `colab_fast_layers`, made with vLLM |
| 3, strengths of GOAL | `results/strengths/` | 6, 12, 18 % and their comparisons; 1/4, 1/2, 1, 2 natural differences | `colab_weak_down`, `colab_short`, `kaggle_goal`; `colab_weak_goal` for GOAL up |
| 4, GOAL on the 40 new tasks | `results/goal_on_new_tasks/` | 320 | `short_situations/pushed/goal` |
| 5, GOAL in the model's own runs | `results/own_rollouts/` | 2 sets of 32 | `held_out_jobs/packs/{card/part1,fast/plain900}`, `read16` |
| 6, RULE | `results/rule/` | both vectors: 12 settings of 24; read as an average: 4 of 48; three sets of up and down; 1/4 to 2 natural differences: 12 of 24 | `colab_short`, `colab_read_point`, `colab_fast_layers`, `colab_fast_pair`, `kaggle_strength` |
| Appendix, RULE as a warning | `results/own_rollouts/` | the same 2 sets, and 121 older runs for the limit | `read16/warning` |
| Appendix, an earlier construction | `results/earlier_construction/` | 10 settings of 32 | `results/1_*`, `2_*` and `3_*` on main now |
| Appendix, the 40 tasks and the 32 jobs | `tasks/`, `docs/` | | the new package, `held_out_jobs/jobs_frozen.json.xz` |

## Kept off main until they are finished and in the paper (branch `in-progress`)

RULE of December on the 40 tasks, the direction of a teammate, a direction for shortcuts, detectors, a second model (Granite, Ministral, Gemma), one
layer alone, GOAL in natural differences on the 40 tasks.

## Questions, with what is done if nobody objects

1. **The last appendix needs December runs.** Its ten rows stay on `main` with their 320 runs; the program, the vectors and the other 768 runs are
   only on the branch, and the README of that folder says so.
2. **The new package holds settings for Granite, Ministral and Gemma, and steps for RULE on the 40 tasks.** The program stays whole, because the paper
   says that it can be run on another model. The README names no result for them.
3. **The paper has places marked "pending".** They stay as they are in `paper/`; no folder is made for them.
4. **The runs of sections 3 and 6 that were made with vLLM** keep the program that made them, packed as it ran. The package on `main` cannot run vLLM.
