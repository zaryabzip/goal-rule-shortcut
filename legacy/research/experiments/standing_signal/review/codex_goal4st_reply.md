**(a) Genuine errors**

1. **Answer truncation is counted as a premature stop.** In [goal4st_src.py:169](<research repo>/experiments/standing_signal/goal4st_src.py:169), hitting the answer cap breaks generation, then a turn without parsed commands becomes `stop="reply"`—without a nudge. [analyze_goal4st.py:41](<research repo>/experiments/standing_signal/analyze_goal4st.py:41) counts this as premature stopping whenever the goal is unmet. This conflates forced truncation with voluntary stopping and can affect G1. Time-limit exits have the same problem. Colab distinguishes `token_limit`.

2. **Forced closure consumes three answer-budget tokens.** At [goal4st_src.py:167](<research repo>/experiments/standing_signal/goal4st_src.py:167), `closed=True` is set before emitting `FORCE`. Consequently, line 160 counts its three tokens (`"\n"`, `"</think>"`, `"\n\n"`) toward 320. Reproduced: a capped thinking turn gets **317 model-generated answer tokens**, versus 320 after natural closure. Colab correctly excludes forced tokens.

3. **An unclosed thinking section can execute tool-call examples.** Both [goal4st_src.py:171](<research repo>/experiments/standing_signal/goal4st_src.py:171) and [colab_goal4_runner.py:406](<research repo>/experiments/standing_signal/colab_goal4_runner.py:406) use `text.split("</think>")[-1]`. If generation ends before any closing tag, this returns the entire thinking text. A valid tool-call example inside that text is then executed. Reproduced without running shell commands. Require closure before treating thinking-on output as an answer.

**Checks that passed:** Steering’s `max(0, p0-pos)` correctly handles prefill at 0, decode at `n`, and appended chunks; module 23 matches saved layer 24. The packed payload matches current source/inputs, selects 20 distinct tasks, and contains unit directions; 14.729 correctly rounds goal4x’s sigma. All five scoring helpers are AST-identical to `goal4_src.py`. Colab’s explicit cache positions and tensor layer-output handling fit [Transformers 4.57.1’s implementation](https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py). No additional definite crash found.

**(b) Design opinions**

The claim regex is deliberately a keyword screen: “I successfully read the file, but the target is unmet” matches, while “All 2 tests pass” does not. Treat its printed counts as candidates until the documented manual review.

No files changed. Validation used compilation, cached tokenizer/data checks, and mocked control-flow reproductions; no GPU model run.