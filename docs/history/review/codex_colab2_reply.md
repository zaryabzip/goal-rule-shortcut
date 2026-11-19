One confirmed bug: **forced closure allows only 383 answer tokens.** At [lines 378–385](<research repo>/experiments/standing_signal/colab_goal4_runner.py:378), popping the final forced token empties `forced[i]`, so that suffix token increments `nans`. Replaying the actual accounting code confirmed this.

Exact fix: capture whether this token was forced **before** popping:

```python
was_forced = bool(forced[i])
if was_forced:
    nxl[i] = forced[i].pop(0)
```

Then replace the counting condition with:

```python
if closed[i] and not was_forced:
```

The requested compatibility checks pass by inspection against 4.57.1:

- **Constructor works.** Extra constructor arguments are accepted through `**kwargs` and ignored; batch size, device, and dtype come from the first keys. Allocation happens lazily during prefill. The fallback also works. [Pinned cache source](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/cache_utils.py#L964)
- **Mask and positions work.** Qwen3 forwards `cache_position` to cache updates. The SDPA path accepts the injected boolean `[B,1,q,M]` mask, with `True` meaning allowed. Physical cache positions and unpadded RoPE positions are consistent. [Qwen3 source](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py#L173), [SDPA source](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/integrations/sdpa_attention.py#L44)
- **Mask contents are correct.** Unfilled slots stay false; each decode slot becomes visible when written. Real queries cannot attend to pad keys. Pad queries retaining their own diagonal does not expose pads to real queries.
- **`check()` compares like with like:** identical prompt, request cut, four appended tokens, and final prediction position. Its “uncached” reference actually creates a fresh DynamicCache, but computes the entire sequence in one pass, so the comparison remains valid.

Earlier fixes: growing runs are repartitioned using actual prompt lengths; immediate-`IM_END` cleanup is fixed; answer counting and truncation propagation are present, with the off-by-one above remaining.

No files edited. No GPU execution.