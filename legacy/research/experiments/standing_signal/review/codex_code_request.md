Code review (read-only; do not edit files; no model runs). There is no torch on this machine, so the kernel cannot be tested before it runs on Kaggle (2x T4, HF transformers ~4.5x/5.x, torch 2.x, Qwen3-8B fp16, device_map="auto" over 2 GPUs, attn_implementation="sdpa").
Files:
- experiments/standing_signal/footprint_src.py (the kernel; __INPUTS__ is replaced by base64-gzip JSON by pack_kernel.py)
- experiments/standing_signal/build_inputs.py and seqs.py (build the inputs; runs/standing_signal/pilot_inputs.json and pilot_spans.txt are their output)
- experiments/standing_signal/FOOTPRINT_DESIGN.md (what it must do; v5)
- runs/kaggle/gs_knock/gs_knock_src.py (earlier kernel whose mask pre-hook on self_attn worked on Kaggle on 9 Nov)
Find bugs that would crash the run or silently give wrong numbers. Rank them. Check especially:
1. The bool mask pre-hook (kwargs["hidden_states"], attention_mask replaced) with sdpa; any dtype/shape issue; whether the clean "custom path" equals plain sdpa semantics.
2. Off-by-one: action_q = t-1 for each scored token; readout gathers ids[t+1] at t. Patches at those positions.
3. The backward pass: gradient checkpointing (use_reentrant=False) + forward hooks capturing layer outputs on first call + inputs_embeds requiring grad + params frozen; will autograd.grad w.r.t. the captured outputs work? Memory at T~2300 on T4s.
4. Memory overall: H (36 layers fp16) + kept F (4 cuts x 10 layers fp16) + svd_lowrank + U@U.T on ~2000x2000.
5. Closures inside process(); JSON serialisation (numpy floats, int keys); npz size.
6. Anything in build_inputs.py that marks the wrong span (see pilot_spans.txt).
Reply short, ranked, with file:line and the fix.
