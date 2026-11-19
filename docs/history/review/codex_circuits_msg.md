Code + design review (read-only; no edits). Repo: current directory. Think hard. Concise.

New Kaggle kernel experiments/realenv/v6/circuits_src.py (packer pack_circuits.py, already run; output
runs/realenv/kaggle/circuits/). It implements, in one notebook, your proposals in experiments/realenv/review/
codex_carrier2_reply.md and codex_circuit_reply.md: Part D (d_R removal/restoration on held-out WRITTEN R cells, your
option A), Part C+N (attribution patching over heads / MLP blocks / neurons on the request x state interaction, verified
by exact patching on held-out tasks; the bounded neuron test), Part H (heads ranked by effect for the request-reading
result). The header (top ~75 lines) is the frozen design and verdict rules. A first review pass (subagent) found no P1;
its five P2 fixes are applied (clean reference from the no-grad pass; matched random neurons exclude the selected set;
None guards; cached-vs-full logged not asserted; lm_head only on goal rows in Part H attribution).

Pending user decision on Part H (do not block on it): its outcome, the goal-dependent tokens, turned out to be mostly the
goal's names/numbers COPIED into the final reply (e.g. "All the tests in the payments service pass", "above the 85%
target"; 167 tokens, 63 distinct strings). So Part H measures re-reading-to-copy. Options: score only command tokens, or
drop Part H. Say which you would pick and why.

Review for: (1) bugs that give wrong results or crash (tensor shapes, devices with device_map="auto" over 2x T4, hook
order, HF transformers 5.20 DynamicCache.crop, the inner self_attn re-call in Part H); (2) design flaws: does each part
test what its verdict claims; are the controls fair (displacement replay along random / colmatch directions; random head
and neuron sets; pos24 assay; restoration vs shuffled); are the pass bars sensible given 3 tasks per held-out domain;
anything that would make a pass or a null uninterpretable. P1 = wrong results / crash / uninterpretable; P2 = other.
List each with file:line and a concrete fix.
