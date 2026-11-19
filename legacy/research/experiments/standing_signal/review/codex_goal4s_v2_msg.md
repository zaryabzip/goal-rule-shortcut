Read-only, genuine errors only (crashes or wrong numbers), please; design opinions at most 2 lines.
experiments/standing_signal/goal4s_src.py changed since your last review (review/codex_goal4s_reply.md): new per-layer
attention pre-hook with head-specific request cuts and an eager float mask; a post-hook on self_attn reading attention
weights in an eager pass (model.config._attn_implementation switched to "eager" and back); position profiles and
decision-token footprints computed in post_layer from kept clean region states; head selection; logit lens; goal-only
and fact-only subspaces; layer-group ablations; per-token log-probs. analyze_goal4s.py has sections 4a-4h. Check
especially: does switching _attn_implementation at runtime work for Qwen3 in transformers 4.5x/4.57 and does the eager
path return attention weights to the hook; the [1, heads, T, T] bool mask with GQA under SDPA; indexing of decision
rows, bins and classes; the goal-only projection maths; memory of kept clean states (36 layers x region x 4096 fp16).
Do not edit files.
