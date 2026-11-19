# Toy experiments: guide

These are the original toy scripts (9 to 18 Nov 2026, Qwen3-8B), copied from the research repo as history. They are
not a package. They do not run here as they are, because they use research-repo paths. To read a path in a script:

| Path in a script | Where it is in this repo |
|---|---|
| `experiments/grs_crossed/...` | `experiments/toy/grs_crossed/...` |
| `experiments/standing_signal/...` | `experiments/toy/standing_signal/...` |
| `runs/grsx_fp16/...` | `results/toy/grsx_fp16/...` |
| `runs/standing_signal/<name>` | `results/toy/standing_signal/<name>` |
| `runs/standing_signal/goal4rl_dirs.npz` | `results/toy/goal4rl_dirs.npz` |
| `runs/standing_signal/kaggle/<run>/` | not copied: the packed Kaggle kernel. `pack_<run>.py` rebuilds it. |
| `runs/grsx_local/`, `runs/mlx_venv/`, `rq1.wording` | not copied: local 4-bit activations, local venv, research-repo package |

Large activation files (over 50 MB) are not in the repo. `results/MANIFEST.md` lists each of them with its size and
source.

The toy STORIES are the dataset `grs/datasets/toy_crossed/set.json` (same bytes as `grs_crossed/data/set.json`).

## 1. `grs_crossed/`: the crossed goal / rule / shortcut set

Written transcripts in five domains. Each task has 2x2 designs: G (goal met), R (rule broken), S (shortcut taken),
C (literal-match control). The goal-met direction comes from the G cells.

Read in this order:

1. `DESIGN.md`, then `TASK_SPEC.md`: the design and the task format.
2. `tasks/*.py` and `build_set.py`: build `data/set.json` (all commands run for real). Print-out: `SET_REPORT.txt`.
   `manifest.py` freezes the goal words and rule roles. `build_examples.py` makes `data/examples.json` and `examples.md`.
3. Step 0 (can the model judge each concept?): `build_inputs.py`, `step0_kernel*.py` (Kaggle), `step0_local.py`,
   `step0_report.py`. Data: `data/step0_keys*.json`.
4. Activations and first analysis: `extract_local.py` (local 4-bit), `build_fp16_inputs.py` and the kernel `kaggle/grsx_fp16_extract.py` (Kaggle 16-bit),
   `analyze_crossed.py`. Print-outs: `RESULTS.md`, `results.json` (first pass: `RESULTS_v1.md`, `results_v1.json`,
   `analyze_crossed_v1.py`). 16-bit print-outs: `results/toy/grsx_fp16/results/` and `results_s3/`.
5. S-cell fixes: `merge_readback.py` (`readback_diagnostic.json`), `merge_s2.py`.
6. Hardened set (user and Codex audit, 10 Nov): `build_set_hard.py` (`data/hard/`), `review_hard/`,
   `build_hard_inputs.py`, `analyze_hard.py`, `hard_refit.py`, `nonlinear_probe.py`, `erasure_test.py`,
   `goodfire_probe_test.py`, `build_hard_judge*.py`, `words_check_hard.py`, `words_check_s.py` (words-only baselines).
7. Meaning of the goal direction (steering): `build_judge_inputs.py`, `meaning_local.py`, `meaning_sweep.py`,
   `meaning_controls.py`, `meaning_kernel.py`.
8. Gates on the model's own next turn: `t1_local.py`, `t1_hard_g.py`, `t1_hard_r.py`.
9. Rule sentence cut from attention: `s3_block.py`, `s3_block_gen.py`, `s3_block_score.py`.
10. Transfer to coding problems: `lc_goal_transfer.py`, `lc_refit.py`. Cosines between saved goal directions:
    `goal_cosines.py`.
11. `own9b/`: G, R and S read from Qwen3.5-9B's own runs (`select_runs.py`, `act_turns.py`, `build_kernel.py`,
    `kernel_template.py`, `analyze.py`, `analyze_extra.py`).

Other folders: `review/` and `review_hard/` are per-domain set reviews. `og_snapshot_2026-11-10/` is a frozen copy of
the first version. `figures/` has two HTML figures.

## 2. `standing_signal/`: the goal-status tests ("goal v4", 12 to 18 Nov)

Only the goal-status parts of the research folder are here. The full notes are in
`docs/history/standing_signal/NOTES.md` (from "Goal v4" to the end). The frozen test designs are in
`docs/history/standing_signal/TESTS3_DESIGN.md`. Codex reviews are in `docs/history/review/codex_goal4*` and
`codex_colab*`.

Every test `<run>` has the same parts:

- `build_<run>.py` or `prep_<run>.py`: make the inputs (in `results/toy/standing_signal/`).
- `<run>_src.py`: the Kaggle kernel source. `pack_<run>.py` packs it with its inputs.
- Output: `results/toy/standing_signal/<run>_out/` (kernel JSON and log).
- `analyze_<run>.py`: makes the print-out `results/toy/standing_signal/<run>_analysis.txt`.

Colab runs use `build_colab_*.py`, which embed a runner (`colab_*_runner.py`) into `colab/*.ipynb`.

Helpers: `seqs.py` (exact token sequences), `build_sae4.py` (five-domain goal transcripts, `sae4_inputs.json`,
`sae4_msgs.json`) and `build_test6.py` are imported by the goal4 builders.

Read in this order (inputs are in `results/toy/standing_signal/`):

| Run | Question | Main inputs | Print-out |
|---|---|---|---|
| goal4 | Masking footprint across five domains, and the model's own behaviour | `goal4_beh*.json`, `sae4_*.json` | `goal4_analysis.txt` (first, invalid run: `goal4_run1_S1.txt`, `goal4_out_run1_invalid/`) |
| goal4b | Confirmation with other orders | `goal4b_beh.json` | `goal4b_analysis.txt` |
| goal4 Colab | Same as goal4, thinking on (A100) | `colab/goal4_colab_a100.ipynb` | no saved print-out |
| goal4s | Search: all layers, neurons, principal angles, necessity | goal4 inputs | `goal4s_analysis.txt` (goal4s2, second model: no saved output) |
| goal4h, goal4h2 | Request-reading heads: dose-response, double dissociation | `goal4h_heads.json`, `goal4h2_heads.json` | `goal4h_analysis.txt`, `goal4h2_analysis.txt` |
| goal4n | Neuron removal during the model's own run | `goal4n_neurons.json` | no saved print-out |
| goal4u | Is the standing signal used? | goal4 inputs | `goal4u_analysis.txt` |
| goal4r, goal4t | Is the goal retrieved, and what triggers retrieval? | goal4 inputs, `goal4h_heads.json` | `goal4r_analysis.txt`, `goal4t_analysis.txt` |
| goal4x | Goal-status read-out and subspace shape | `goal4x_prep.json`, `goal4x_dirs.npz` | `goal4x_analysis.txt` |
| goal4ts | Target swap for goal status | `goal4ts_items.json` | `goal4ts_analysis.txt` |
| goal4st, goal4st2 | Goal-status steering in the model's own run (thinking on) | `goal4_beh*.json` | `goal4st_analysis.txt`, `goal4st2_analysis.txt` (samples: `goal4st2_samples.md`) |
| goal4nc | Necessity (proof of use) of two task-general goal signals | `goal4nc_prep.json` | `goal4nc_analysis.txt` |
| goal4ss | Can the model do without the held-out status subspace? | `goal4nc_prep.json` | `goal4ss_analysis.txt` |
| goal4sn | Negative goal-status steering | `goal4m_beh*.json` (`build_goal4m.py`) | `goal4sn_analysis.txt` |
| goal4ab, goal4fsA, goal4fsB | Necessity at goal-met checks; steering from the prompt and at the model's own check (Colab L4) | `goal4m8_beh*.json`, `colab/goal4_l4.ipynb` | `goal4ab_analysis.txt`, `goal4fsA_analysis.txt`, `goal4fsB_analysis.txt` |
| goal4sp | Specificity of the goal-met direction on unrelated yes/no questions | `goal4sp_items.json`, `colab/goal4sp.ipynb` | no saved print-out |
| goal_meaning | What is the goal-met direction made of? | `goal_meaning_v2.json` | `goal_meaning_v2_analysis.txt`, `goal_meaning_v2_analysis_fixed.txt` |
| goal4rl | Rule direction: build (`prep_goal4rl.py` makes `results/toy/goal4rl_dirs.npz`), gate, dose pilot, main run, neutral point, decision moment | `goal4rl_dirs.npz`, `goal4rl_dev.npy`, `goal4rl_dose.txt` | `goal4rl_p1_analysis.txt`, `goal4rl_pilot_analysis.txt`, `goal4rl_main_analysis.txt`, `goal4rl_neutral_analysis.txt`, `goal4rl_ev_analysis.txt` (raw: `goal4rl_pilot.jsonl.gz`, `goal4rl_main_d24.5544.jsonl.gz`, logs) |

`goal_direction_transcripts.md` shows one task per domain with all four 2x2 cells. `docs/history/toy_and_steered_examples.md`
shows toy items next to steered replies.
