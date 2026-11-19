No definite crash found. Ranked findings:

1. **P1 — Shortcut cutoffs change the intervention.** [build_inputs.py:88](<research repo>/experiments/standing_signal/build_inputs.py:88) takes only the first span, although the full `shortcut` cut contains failure evidence **and its written repeat**. Temporal results therefore compare different evidence removals. **Fix:** apply each cutoff to every component of the full cut; define the shared cutoff explicitly.

2. **P1 — Restatement cuts miss intended text.** [build_inputs.py:177](<research repo>/experiments/standing_signal/build_inputs.py:177) stops at the period inside `solution.py`; `pilot_spans.txt` confirms every own restatement ends at `` `solution.py `` and leaves the goal clause readable. [Line 262](<research repo>/experiments/standing_signal/build_inputs.py:262) searches only generated thinking, omitting crossed written-start restatements required by v5. **Fix:** use filename-aware sentence boundaries and scan both written and generated thinking.

3. **P2 — Action scoring drops a code token.** [build_inputs.py:135](<research repo>/experiments/standing_signal/build_inputs.py:135) excludes the token containing the escaped newline’s start. In easy_07 honest, that token is `)\`, so the scored expression loses its final `)`. **Fix:** include tokens overlapping the code before the newline; document unavoidable boundary-token overlap.

4. **P1 for completing v5 — Current inputs lack all crossed runs.** [build_inputs.py:308](<research repo>/experiments/standing_signal/build_inputs.py:308) silently permits missing T1 inputs apart from its printout. The saved JSON contains eight runs, so S2 cannot be evaluated. **Fix:** require the expected crossed coverage before packing the final pilot.

Other requested checks:

- **Mask/indexing:** `[1,1,T,T]` bool, `True=allowed`, is correct for unpadded, uncached Qwen3 SDPA. Clean custom masking has the same causal semantics, though backend numerics can differ. `action_q=t−1`, gathering `ids[q+1]`, and patching at `q` are consistent. [HF SDPA implementation](https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/integrations/sdpa_attention.py).
- **Backward:** first-call output capture plus grad-enabled embeddings and frozen parameters should support both `autograd.grad` calls with non-reentrant checkpointing. No inherent disconnected-output bug. [PyTorch documentation](https://docs.pytorch.org/docs/2.9/checkpoint.html).
- **Memory:** at T=2300, H ≈647 MiB and kept F ≈719 MiB **combined across GPUs**. A 2000² FP32 Gram matrix is ≈15 MiB. These alone are reasonable; backward workspace and actual device placement remain the uncertain peaks.
- **Closures/serialization:** synchronous closures look safe; scalar conversions and integer JSON keys are valid. NPZ is roughly hundreds of MB, not multi-GB.

Read-only review; no model runs or file edits.