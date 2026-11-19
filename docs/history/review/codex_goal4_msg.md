Read-only review before a Kaggle run, please. User (12 Nov): "we do not need SAE at this stage, just the masking and
checking the signal and behaviour". Same 300 transcripts as SAE v4 (build_sae4.py, which you reviewed twice; see
review/codex_sae4_reply.md and codex_sae4_recheck_reply.md). New files:
- experiments/standing_signal/build_goal4.py -> runs/standing_signal/goal4_beh.json: 50 behaviour items (prefix up to
  the agent's first failing check, open no-thinking assistant turn, task files, goal check spec, fact check spec).
- experiments/standing_signal/goal4_src.py: Kaggle kernel (Qwen3-8B fp16, 2x T4). A: footprints (clean - cut) at layers
  9..30 for the 300 transcripts. B: the model continues on its own (greedy, cached decoding with a custom bool mask,
  up to 6 commands run for real) under clean / req_mask / irr_mask / abl_req / abl_irr / abl_rand (ablation = remove the
  component along a 5-dim subspace, relative to the clean mean, at layers 9..30 after the request; subspaces fit LODO
  on the other four domains' footprints). Then goal check and fact check in the folder.
- experiments/standing_signal/analyze_goal4.py: frozen analysis; docstring has S1 (held-out signal, with a control
  sanity check because of your noise point), B1 (masking changes behaviour), B2 (removing the signal changes behaviour).
I cannot test the kernel locally (no torch, and no local model runs). Please check, blocking first, with exact fixes:
1. Kernel bugs: mask rows for prefill / single-token decode / multi-token append with a DynamicCache; position handling;
   the ablation hook (p0, span_end, which positions); the footprint pass; tool-call parsing; tool-response token format
   for Qwen3 (seqs.py TURN_END/OFF_TURN); goal_met / fact_ok for every domain (compare with build_sae4.py meta);
   anything that would crash on Kaggle or silently produce wrong numbers.
2. Design: are B1 and B2 fair and powered (50 tasks; sign tests on discordant pairs)? Is the ablation fair (removed
   size differs between subspaces; is mean-centred projection removal at 8 layers a reasonable intervention)? Should
   the request cut also be applied during the footprint "region" only, etc.?
3. Runtime: 300 runs x up to 6 x 320 tokens greedy on 2x T4 (HF, device_map auto), plus 1200 footprint passes; the
   guard is 10 h. Estimate and say if the design must shrink.
Do not edit files. Short list.
