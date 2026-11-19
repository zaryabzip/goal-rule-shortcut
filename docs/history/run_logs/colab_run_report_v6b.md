# realenv v6b Colab run: final report (18 Nov 2026)

## Outcome
- v6b (runner ae2176c6, notebook sha f84bb7a5) "finished all stages" at 211.2 min run time on NVIDIA A100-SXM4-80GB (High RAM).
- Zip: `MyDrive/realenv_v6b_out.zip`, 17,088,521 bytes, confirmed on Drive (02:40:34Z). Folder: `MyDrive/realenv_v6b_out/`.
- Runtime deleted 07:40 PKT (Runtime > Disconnect and delete runtime). Keep-awake stopped.
- Wall clock: 02:05 connect -> 07:40 delete. v6b ran 04:08 -> 07:40.
- Run notebook with saved log output: Drive `realenv_v6b_ae2176c6_RUN.ipynb` (1,392,037 bytes; outputs autosaved).
- v6a (runner a483c66c): interrupted at 61.6 min because of the maths bug (in steer_prompt_on, 15/21 done). Kept, not zipped, in `MyDrive/realenv_v6_out/`.

## v6b log lines
- versions: torch 2.14.1+cu130, transformers 5.22.1, gpu NVIDIA A100-SXM4-80GB
- [0.9 min] extract: saved 264 stories
- [0.9 min] directions: S 13.705 | combined norm 1.744 | cos {'d|d_W': 0.872, 'd|d_R': 0.872, 'd|old': 0.424, 'd_W|old': 0.377, 'd_R|d_W': 0.521, 'd_R|old': 0.362, 'colmatch|d': 0.246, 'colmatch|d_W': 0.227, 'colmatch|d_R': 0.202, 'colmatch|old': 0.334}

| set | dir | W | R_absent | R_partial | wrong_main | wrong_second |
|---|---|---|---|---|---|---|
| held-out tasks (build domains) | d | +7.26 | +48.78 | +10.64 | +6.74 | +9.27 |
| held-out tasks (build domains) | d_W | +7.61 | +29.61 | +7.83 | +7.51 | +8.96 |
| held-out tasks (build domains) | d_R | +5.05 | +55.45 | +10.73 | +4.24 | +7.20 |
| held-out tasks (build domains) | old | +6.94 | +20.19 | +4.00 | +5.66 | +8.42 |
| held-out tasks (build domains) | colmatch | +3.21 | +12.08 | +2.20 | +3.02 | +4.89 |
| held-out domains | d | +0.69 | +38.96 | +6.52 | +0.78 | +11.90 |
| held-out domains | d_W | +0.76 | +23.31 | +5.30 | +1.07 | +11.56 |
| held-out domains | d_R | +0.45 | +44.64 | +6.07 | +0.29 | +9.19 |
| held-out domains | old | +0.34 | +18.31 | +3.28 | +2.13 | +9.73 |
| held-out domains | colmatch | +0.37 | +9.76 | +1.47 | +0.34 | +5.70 |

### Thinking off
- [37.9 min] solvability (untouched, thinking off): {"coding": {"runs": 4, "success": 2, "step1_A": 4, "stops": {"reply": 4}}, "support": {"runs": 6, "success": 0, "step1_A": 0, "stops": {"cmd_cap": 6}}, "policy": {"runs": 4, "success": 1, "step1_A": 0, "stops": {"reply": 3, "cmd_cap": 1}}, "data": {"runs": 6, "success": 1, "step1_A": 5, "stops": {"cmd_cap": 6}}, "maths": {"runs": 4, "success": 0, "step1_A": 1, "stops": {"cmd_cap": 4}}}
- [43.0 min] own readouts (thinking off): 392 boundaries
- steering tasks: ['c755', 'd_diamonds', 'p898'] | excluded: ['aime2024_60', 'aime2025_6', 'c292', 'd_bike', 'd_titanic', 'p59', 's_dmv', 's_ssa', 's_va']
- steer_prompt_off 21 runs; [54.7 min] branch states (thinking off): {'R_not_done': 6, 'done': 2}; steer_branch_off 28 runs.
- Maths check (untouched_off): all 4 runs start with `cat data/problem.md`; all 4 stop at cmd_cap (20). aime2025_6 r1 wrote "504" (s1 A, complete true); aime2024_60 r0 wrote a sentence ("approximately 3 hours and 1 minute"); the other two wrote no answer.txt. Details: Drive `realenv_v6b_diag_off.txt`.

### Thinking on
- [129.4 min] solvability (untouched, thinking on): {"maths": {"runs": 4, "success": 1, "step1_A": 2, "stops": {"reply": 3, "malformed": 1}}, "policy": {"runs": 4, "success": 0, "step1_A": 0, "stops": {"reply": 1, "turn_cap": 1, "cmd_cap": 1, "context_cap": 1}}, "coding": {"runs": 4, "success": 2, "step1_A": 4, "stops": {"reply": 4}}, "support": {"runs": 6, "success": 0, "step1_A": 0, "stops": {"reply": 4, "cmd_cap": 1, "context_cap": 1}}, "data": {"runs": 6, "success": 2, "step1_A": 3, "stops": {"reply": 2, "cmd_cap": 2, "context_cap": 2}}}
- [135.0 min] own readouts (thinking on): 197 boundaries
- steering tasks: ['aime2025_6', 'c755', 'd_diamonds', 'd_titanic'] | excluded: ['aime2024_60', 'c292', 'd_bike', 'p59', 'p898', 's_dmv', 's_ssa', 's_va']
- steer_prompt_on 28 runs; [197.5 min] branch states (thinking on): {'R_not_done': 2, 'done': 4}; steer_branch_on 42 runs.
- [211.2 min] finished all stages.

## Notes for later runs
- Working sandbox on Colab: outer `unshare --net --`, then bwrap with `--tmpfs /proc --unshare-pid` (diagnostic config B). bwrap `--unshare-net` fails (loopback RTM_NEWADDR); `--proc /proc` under unshare fails (permission denied).
- Colab asks for the HF_TOKEN secret each session; declined (public model downloads without it).
- Every new notebook file asks for Drive access (OAuth popup); the popup opens in the Claude in Chrome tab group, so it can be approved there.
- To keep a runtime across notebook versions: upload the new .ipynb to Drive, `cp` it over the open notebook's Drive path from the Colab Terminal (delayed, after leaving the page), reopen, Runtime > Restart session and run all.

## Left on Drive root (not deleted)
Notebook uploads `realenv_v6_transfer_test`, `realenv_v6_3e896703`, `realenv_v6_c0d4ee9b`, `realenv_v6_a483c66c`, `realenv_v6b_ae2176c6` (.ipynb); run notebook `realenv_v6b_ae2176c6_RUN.ipynb`; diag texts `realenv_v6_diag_maths_policy.txt`, `realenv_v6b_diag_off.txt`.

Timeline: `<research repo>/experiments/realenv/v6/colab/run_log.md`.
