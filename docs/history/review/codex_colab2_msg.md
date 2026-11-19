Read-only, genuine errors only, fast. experiments/standing_signal/colab_goal4_runner.py now decodes with a preallocated
StaticCache (make_cache, static_prefill, static_step) instead of DynamicCache, with explicit cache_position and
position_ids, left padding, and a custom bool mask of key length M injected by a self_attn pre-hook. Check against
transformers 4.57.1 (pinned): does StaticCache(config=..., max_batch_size=..., max_cache_len=..., device=..., dtype=...)
work (or the fallback), does Qwen3 with a StaticCache accept the injected [B,1,q,M] mask and cache_position as used,
are unfilled slots and pads masked correctly, and does check() still compare like with like. Also confirm your three
earlier fixes (review/codex_colab_reply.md) are correctly applied. Only real bugs with exact fixes. Do not edit files.
