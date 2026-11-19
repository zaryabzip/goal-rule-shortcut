**The large causal effects are real in this assay. “A compact task-general continue/stop circuit” is stronger than the evidence.** The source hash matches the run, and recomputing from saved cell values supports the reported verdicts.

1. **What survives adversarial scrutiny**

   **D:** rmB includes the final residual immediately before RMSNorm and unembedding. It therefore permits direct manipulation of the output readout. It is **not mathematically guaranteed** to erase the interaction, but its success cannot establish that an upstream goal comparator is necessary. Status-correct restoration is useful, but externally supplies the status label and could restore an output code without restoring comparison. Random replay controls displacement, not output sensitivity.

   **rm24 is substantially stronger evidence:** a single intervention with 12 transformer blocks remaining changes the interaction across every held-out task. Nevertheless, this could edit an already-computed action preference carried toward the output. Its weaker support-domain effect also argues against treating layer 24 as a universal bottleneck.

   Cheap diagnostics on the next runtime:
   
   - Compare **layer-35-only**, band excluding layer 35, and rm24.
   - For rm24, compare the full intervention with **all subsequent attention/MLP writes frozen to their clean values**. The surviving effect follows the direct residual path into the readout.
   - Measure alignment with the **local tool-versus-rest log-odds gradient through final RMSNorm**, rather than just one unembedding difference. The relevant unembedding contrast is \(w_{\rm tool}-\sum_{v\ne{\rm tool}}p(v\mid\ne{\rm tool})w_v\). Also evaluate logit-lens changes using the actual clamp displacement. High alignment supports a readout account; low alignment does not exclude downstream decoding.

   The saved attribution NPZ contains scores, not the residuals/directions needed to calculate those diagnostics now. Also, “44 residual units” is an aggregate across sequential interventions, not one final-state displacement.

   **C/N:** frozen selection followed by strong held-out donor patches is convincing evidence of influential, transferable components. Direct logit effects from late heads are legitimate causal effects—but do not identify where comparison happens. Head, neuron, and MLP effects cannot be added as separate “fractions explained”; serial mediation and overshoot prevent that interpretation.

   A crucial qualification: [both “noising” and “denoising” measure interaction collapse](<research repo>/experiments/realenv/v6/circuits_src.py:579), using opposite donor directions. “Denoising ≈1” is **not** recovery from a common corrupted baseline, nor isolated-circuit sufficiency.

   **Wording:** an additive narrow/broad wording effect cancels in the interaction. A wording-dependent missing-file heuristic, transcript-length effect, or nonlinear output competition does not. All 12 held-out broad/partial cells already have \(P(\texttt{<tool_call>})<0.5\); all three data-domain broad/absent cells do too. That makes “requested deliverable absent” much better supported than semantic completion assessment. Conversely, the 32-head patch flips all nine eligible held-out broad/absent cells—real threshold effects, although no continuation was generated.

2. **What you can claim**

   > In thinking-disabled Qwen3-8B, bidirectional donor patching of a fixed set of 32 decision-position attention-head outputs, selected on 12 build tasks, removed approximately 93–102% of the absent-versus-complete request-scope interaction in next-token tool-call log-odds across held-out groups spanning five domains, including two unseen domains, exceeding layer-matched random controls.

   Call this a **compact, transferable intervention set** or **candidate continuation circuit**. Connected computation, necessity, minimality, and agent-level stopping remain unestablished. The 256 neurons add little demonstrated necessity because the 32 heads alone nearly saturate this endpoint.

   Correction: **15/32 heads** are at layer indices 22–24; the set spans **15 layers, indices 19–34**. Three tasks per unseen domain and one layer-matched random seed limit population-level confidence.

3. **The earlier 64-neuron null remains valid**

   It tested **wrong-result compatibility**, selected neurons by stable interaction coding, and patched different work states. The new experiment targets **work remaining**, ranks by predicted output effect, and swaps request scope. Coding an interaction and causally influencing the output are different selection criteria; useful operands can have strong main effects and fail the old filter.

   This is not merely “256 beats 64”: the **new top 64 already remove 42–53%** across held-out groups. The old result retires that particular 64-neuron account, not sparse neuron implementation generally.

4. **Single most decisive next test**

   **Freeze the 32 heads and test actual continuations from fresh, model-generated checkpoints with independently verified unfinished/completed artifacts.** Keep request wording fixed across state contrasts, include partial-but-existing deliverables, and use the intended thinking mode. With thinking on, intervene at the actual post-thinking action boundary. Include matched random patches and status-correct rescue.

   Preregister: **≥20 percentage points more premature stopping than controls on unfinished states in each unseen domain**, task-clustered uncertainty excluding zero, and **≥50% rescue of that behavioral loss**. Score actual stopping, reply accuracy, and artifacts. Completed-state controls must distinguish completion dependence from generic tool suppression.

   Passing would support a reusable behavioral controller. Establishing a connected goal-comparison circuit would still require path-specific evidence.

**Confidence:** high in the assay-level causal effects; moderate in a shared late continuation mechanism; low in the full task-general goal-comparison-and-stopping claim.
