# What is not in legacy/research

legacy/research is a copy of the research repo as it was on 19 Nov 2026, before this pipeline. These were left out.

| path | what | size |
|---|---|---|
| `runs/kaggle_venv/` | Python virtual environment (Kaggle CLI); rebuild with pip | 35 MB |
| `runs/mlx_venv/` | Python virtual environment (MLX); rebuild with pip | 437 MB |
| `runs/benchmarks/` | third-party benchmark datasets (OPP-115, ODCV, MBPP, LiveCodeBench, doc2dial, ImpossibleBench, DA-bench tables); download from their sources | 600 MB |
| `runs/external/` | third-party benchmark clone (ODCV-bench) | 87 MB |
| `docs/goodfire_2611.07071v1*` | a third-party paper (PDF and extracted text); the link is in `docs/references.md` | - |
| `data/external/` | downloaded third-party transcripts and datasets (tau2 runs of Qwen3.5-9B, Goodfire reward-hack data) | 26 MB |

Other files left out: activation dumps (`.npy`, `.npz` over 1 MB, `acts*/` folders), binary files over 5 MB, and symbolic links. Text files over 5 MB are included gzipped. Folders with what was left out, and the total size per folder:

| folder | files | size |
|---|---|---|
| `runs/kaggle/own9b_full/out/` | 39 | 4299 MB |
| `runs/behaviour/goal/acts_bf16/` | 27 | 2611 MB |
| `runs/goal_rule/acts_4b_q4/` | 23 | 2224 MB |
| `runs/grsx_local/acts/` | 10 | 2161 MB |
| `runs/rq1_v2_2026-10-19/qwen35_9b/acts/` | 19 | 1856 MB |
| `runs/standing_signal/ext_out/` | 22 | 1810 MB |
| `runs/mlx_goal/acts_rule/` | 34 | 1403 MB |
| `runs/mlx_goal/acts/` | 8 | 1320 MB |
| `runs/rq1_2026-10-17/qwen35_9b/acts/` | 13 | 1207 MB |
| `runs/mlx_goal/acts_onpolicy/` | 25 | 998 MB |
| `runs/kaggle/grs_extract/out/` | 1 | 990 MB |
| `runs/kaggle/grs_extract_v2/out/` | 1 | 982 MB |
| `runs/kaggle/grsx_hard_extract/out/` | 1 | 900 MB |
| `runs/standing_signal/hard_out/` | 8 | 784 MB |
| `runs/standing_signal/swap_out/` | 8 | 783 MB |
| `runs/standing_signal/reord_out/` | 8 | 783 MB |
| `runs/standing_signal/scale_out/` | 8 | 783 MB |
| `runs/goal_knob_local/qwen3_8b/qn/` | 4 | 759 MB |
| `runs/goal_knob_local/qwen3_8b/qp/` | 1 | 709 MB |
| `runs/kaggle/grsx_fp16_extract/out/` | 1 | 540 MB |
| `runs/kaggle/grsx_fp16_extract/out_s3/` | 1 | 540 MB |
| `runs/mlx_goal/acts_joint/` | 2 | 496 MB |
| `runs/standing_signal/goal4s_out/` | 2 | 479 MB |
| `runs/goal_knob_local/qwen3_8b/qm2/` | 15 | 462 MB |
| `runs/goal_rule/acts_4b_q4_legit/` | 5 | 435 MB |
| `runs/goal_svd/results/` | 3 | 404 MB |
| `runs/standing_signal/t6_out/` | 10 | 379 MB |
| `runs/behaviour/goal/acts_4b_q4_goal/` | 4 | 363 MB |
| `runs/mlx_goal/acts_sep/` | 1 | 330 MB |
| `runs/mlx_goal/acts_two_goals/` | 1 | 330 MB |
| `runs/kaggle/own9b_pilot2/out/` | 1 | 327 MB |
| `runs/goal_knob_local/qwen3_8b/qr/` | 2 | 315 MB |
| `runs/behaviour/goal/acts_instr_bf16/` | 3 | 290 MB |
| `runs/standing_signal/t5_out/` | 6 | 240 MB |
| `runs/kaggle/goal_cross_s2/out/` | 2 | 222 MB |
| `runs/standing_signal/goal4b_out/` | 1 | 208 MB |
| `runs/standing_signal/goal4_out_run1_invalid/` | 1 | 208 MB |
| `runs/standing_signal/goal4_out/` | 1 | 208 MB |
| `runs/standing_signal/pilot_out_smoke/` | 8 | 203 MB |
| `runs/goal_knob_local/qwen3_8b/gf/` | 1 | 177 MB |
| `runs/goal_knob_local/qwen3_8b/gs_invert/` | 1 | 153 MB |
| `runs/mlx_goal/acts_shortcut/` | 4 | 149 MB |
| `runs/standing_signal/pilot_out_crossed/` | 4 | 137 MB |
| `runs/kaggle/gf_t4/out/` | 2 | 132 MB |
| `runs/mlx_goal/acts_joint/fts/` | 192 | 99 MB |
| `runs/goal_rule/acts_4b_bf16_partial/` | 2 | 97 MB |
| `runs/kaggle/grs_extract/out_pilot/` | 1 | 92 MB |
| `runs/kaggle/grs_extract_permit/out/` | 1 | 90 MB |
| `runs/behaviour_spans/results_2026-11-02/` | 2 | 88 MB |
| `runs/standing_signal/goal4x_out/` | 1 | 78 MB |
| `runs/goal_knob_local/` | 3 | 58 MB |
| `runs/standing_signal/sae_out/` | 6 | 52 MB |
| `runs/grsx_local/lc/` | 1 | 45 MB |
| `runs/standing_signal/sae3_out/` | 3 | 38 MB |
| `runs/goal_knob_local/qwen3_8b/qg/` | 2 | 34 MB |
| `runs/grsx_local/lc_look/` | 1 | 34 MB |
| `runs/kaggle/own9b_pilot/out/` | 1 | 32 MB |
| `runs/kaggle/gs_knock/out/` | 1 | 31 MB |
| `runs/grsx_local/lc_one/` | 1 | 23 MB |
| `runs/goal_knob_local/qwen3_8b/qp_attn/` | 2 | 22 MB |
| `runs/goal_knob_local/exp15_giveup_prompt/` | 1 | 22 MB |
| `docs/` | 1 | 21 MB |
| `runs/behaviour/goal/` | 2 | 21 MB |
| `runs/standing_signal/sae2_out/` | 3 | 20 MB |
| `runs/goal_knob_local/qwen3_8b/qgp/` | 1 | 20 MB |
| `runs/goal_knob_local/exp1_base/` | 1 | 13 MB |
| `runs/mlx_goal/test/` | 6 | 12 MB |
| `runs/kaggle/gs_read/out/` | 1 | 11 MB |
| `runs/goal_knob_local/qwen3_8b/q1/` | 1 | 8 MB |
| `runs/kaggle/own9b_inputs/` | 1 | 6 MB |
| `runs/kaggle/tpu_parity_data/` | 1 | 6 MB |
| `runs/mlx_goal/acts_joint/fts_v0_order_flaw/fts/` | 11 | 6 MB |
| `runs/goal_rule/steer/` | 1 | 5 MB |
| `runs/realenv_v6c_checks/out_main/` | 1 | 2 MB |
| `runs/realenv/circuits_out/` | 1 | 2 MB |

Plus 8 folders with less than 1 MB left out each (small activation files).

These files stay on the research machine. Activation dumps can be rebuilt with the scripts in `experiments/` (see `experiments/toy/GUIDE.md` at the repo root for the toy chain).
