Found three concrete bugs. No files edited.

1. **OOM: batch limits are checked only when adding runs.** [Lines 403–415](<research repo>/experiments/standing_signal/colab_goal4_runner.py:403)  
   Existing runs grow after every turn, but the next `run_round(active)` runs them all even when they exceed `TOKEN_BUDGET`. Additionally, allocating 80% of free memory to KV leaves insufficient room near that limit for prefill MLP activations, residuals, hook clones, and the `[B,1,L,L]` mask.

   **Fix:** partition existing runs into fitting microbatches **before every round**, deferring overflow runs. Calculate fit using actual templated prompt lengths, reserving:
   - KV for `B * (L + TURN_TOKENS)`;
   - prefill activations and hook clones for `B * L`;
   - the quadratic mask for `B * L * L`.

   Replace the hard-coded `700` admission estimate with the candidate’s actual token length. Reducing `TOKEN_BUDGET` alone does not fix unchecked growth.

2. **Wrong answer budget after an early `</think>`.** [Lines 347–354](<research repo>/experiments/standing_signal/colab_goal4_runner.py:347)  
   The only stopping limit is 1,412 total tokens. If thinking closes after 100 tokens, the answer can consume roughly 1,311 tokens instead of 384, changing command completion rates.

   **Fix:** track answer tokens separately for each row. Start counting immediately after a naturally generated `THINK_END`, or after the entire forced suffix has been emitted. Stop that row at `ANSWER_CAP`. Return an explicit per-row truncation flag and use it in `process()`; its current `len(gen) >= TURN_TOKENS` check would otherwise misclassify these stops and issue nudges.

3. **Crash when every row immediately emits `IM_END`.** [Line 363](<research repo>/experiments/standing_signal/colab_goal4_runner.py:363)  
   The prefill output `o` was deleted at line 325. If all rows finish on their first sampled token, the loop breaks before assigning another `o`; `del pkv, o` then raises `UnboundLocalError`.

   **Fix:** assign `o = None` immediately after the prefill `del o`, so cleanup always has a bound variable.

Review was static against the supplied inputs and the pinned [Transformers 4.57.1 implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py); no A100 execution.