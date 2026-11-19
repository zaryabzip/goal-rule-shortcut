Found five P1s and three P2s. Read-only review; no GPU execution.

1. **P1 — Cache cropping crashes on Transformers 5.20.2.** [circuits_src.py:277](<research repo>/experiments/realenv/v6/circuits_src.py:277): `crop(self.n0)` uses the old absolute-length API. The installed implementation rejects positive arguments; I reproduced that exception. **Fix:** use `c.crop(-1)` after the single-token append, retaining the length assertion.

2. **P1 — The packed kernel lacks all five applied fixes.** [circuits.py:305](<research repo>/runs/realenv/kaggle/circuits/circuits.py:305): its embedded hash is `dfde8b9b…`; current source is `361a7c90…`. Reconstructing and diffing the packed source confirms the omissions. **Fix:** rerun the packer after corrections and verify the embedded source hash before submission.

3. **P1 — D can PASS without removal.** [circuits_src.py:583](<research repo>/experiments/realenv/v6/circuits_src.py:583), [rescue check:589](<research repo>/experiments/realenv/v6/circuits_src.py:589): I reproduced `PASS` with clean interaction `1`, removal `1.5`, random `2`, restoration `1`, shuffled `1.5`. Removal strengthens the interaction, while the negative rescue denominator makes restoration pass. **Fix:** require positive clean interactions and positive, meaningful absolute removal in each domain before evaluating control advantages or rescue.

4. **P1 — Partial runs can receive full C/H verdicts.** [circuits_src.py:611](<research repo>/experiments/realenv/v6/circuits_src.py:611), [H:733](<research repo>/experiments/realenv/v6/circuits_src.py:733): missing tasks are silently filtered. C could declare task-general compactness before any support task finishes; H could declare compactness using only the first domain. **Fix:** require every prescribed held-out item and arm; otherwise emit `INCOMPLETE`, preserving descriptive results.

5. **P1 — N-STOP can represent an invalid assay or a strong opposite effect.** [circuits_src.py:634](<research repo>/experiments/realenv/v6/circuits_src.py:634): N ignores the failed all-components check, and any negative share—even a large one—satisfies `<0.10`. **Fix:** gate on complete, valid controls; distinguish a small absolute effect from a large wrong-direction effect. Scope N-STOP to this ranking and decision position.

6. **P2 — C rewards arbitrarily large reversals.** [circuits_src.py:629](<research repo>/experiments/realenv/v6/circuits_src.py:629): clean `I=1`, patched `I=-100` gives share `101` and clears the compactness threshold. **Fix:** retain signed shares descriptively, but require proximity to the donor interaction endpoint for “recovery,” with an explicit overshoot tolerance.

7. **P2 — C’s pooled transfer bar can hide failure in one held-out domain.** [circuits_src.py:624](<research repo>/experiments/realenv/v6/circuits_src.py:624): data and support are combined, unlike D1. **Fix:** require consistent selected-versus-random effects in each domain and report task-level raw changes. Three tasks/domain support a descriptive screen; “no intervals possible” is inaccurate, though useful precision is limited.

8. **P2 — H-COMPACT establishes a destructive bottleneck only.** [circuits_src.py:750](<research repo>/experiments/realenv/v6/circuits_src.py:750): the computed sufficiency curve never gates compactness. **Fix:** require substantial sufficiency at the same small set, or rename the verdict `H-BOTTLENECK`.

The displacement replay, random-head sampling, neuron matching, pos24 assay, and scalar restoration controls are otherwise reasonable for this written-decision screen. The cache-free inner attention recall and explicit device transfers look structurally sound.

**I would drop H.** Restricting the existing mask to commands leaves only **23 tokens across 18 transcripts**, unevenly distributed across domains. That is too thin to resolve reader compactness; retaining the current outcome primarily resolves copying.
