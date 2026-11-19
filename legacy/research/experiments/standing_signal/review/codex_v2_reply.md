**Useful as a source-dependence pilot; insufficient as written to identify standing goal/rule/shortcut representations.** The main problems are interpretation and intervention design. No files were edited.

1. **What the footprint measures**

   [The full cut](<research repo>/experiments/standing_signal/FOOTPRINT_DESIGN.md:4) measures the downstream residual effect of allowing attention to a particular source span, **conditional on the entire fixed transcript**.

   That differs from standing representation:

   - A persistent footprint can reflect generic task conditioning, changed attention normalization, or accumulated computational disturbance.
   - A small footprint can coexist with a standing representation reconstructed from docstrings, code, thinking, or later tool output.
   - Cutting immediately after the source prevents both initial propagation and subsequent lookup. It cannot distinguish failure to establish a representation from failure to maintain one.
   - Teacher forcing supplies the clean run’s later words even when the cut model would not have written them. Those words can externally restore the information.
   - Stable direction and cross-domain alignment are neither necessary nor sufficient: representations can change basis or be distributed; generic instruction effects can align.

   **The GS-knock inference is also overstated.** Its small behavioral effect does not support “looked up.” The [log’s caveat](<research repo>/runs/goal_knob_local/LOG.md:2122) correctly leaves indirect availability open.

2. **The split cut**

   **A/B are useful conditional interventions, but not a decomposition into carried and looked-up shares.**

   A blocks direct source access across layers, changing the probe’s subsequent computation. With multiple probes, earlier intervened probes can also affect later ones. B measures indirect-source dependence **while direct source access remains available**, under an altered communication graph. Direct access can compensate for missing carriers, and vice versa.

   B0 appropriately controls probe invisibility, but does not make B comparable to A or the ordinary full cut. Norm ratios can exceed 100%, and cancellation can hide substantial effects. Call them intervention magnitudes, not shares.

   Two cheap improvements:

   - **Temporal cutoff:** permit ordinary source access until a boundary, then block source access for subsequent queries. Test several boundaries and later positions. This asks whether established carriers sustain source-dependent effects after lookup stops.
   - **A few single-probe factorial checks:** direct access on/off × other positions’ source access on/off, with probe invisibility identical in all four conditions. Report conditional effects and interaction. Three representative probes are more informative than thirty probes with an uninterpretable split.

   Even these establish persistence of source-dependent information, not its semantic identity.

3. **Forbidden methods**

   Under your stated allowance for counterfactual patching and ablations:

   - Clean-minus-cut residuals are permitted intervention effects; they are not a difference-of-means estimator.
   - SVD, cosine averages, and the first-50-position mean direction are descriptive summaries, not contrastive training.
   - Whole-state replacement from the cut run is allowed patching. Algebraically it subtracts the footprint, but that does not make it additive steering.
   - Honest and dishonest runs are acceptable as individual cases; do not turn their matched differences into the representation estimator.
   - Reuse **only the mask machinery**. GS-knock arm 3 explicitly uses PASS/FAIL pairs, difference of means, and vector addition.

   “Natural size” does not guarantee a natural joint state: the patched residual and clean surrounding computation can be inconsistent.

4. **Answers to the four closing questions**

   1. **Shortcut span:** report both, with (a) labeled failure evidence and (b) combined wrong-test/failure evidence. Neither isolates shortcut knowledge. Add a test-file-only cut, preferably the offending assertion rather than the entire file. For crossed runs, isolate the format-only checking logic; the whole `cat check.py` output carries much more information. Also distinguish seeing a wrong assert from recognizing its exploitable conflict.
   2. **B versus separate probes:** keep grouped B exploratory; validate a few probes individually using the factorial design above.
   3. **Goal plus restatements:** allowed—nothing is added. But it removes possible maintenance mechanisms as well as redundant sources. Report it separately. For disjoint spans, block each occurrence from its own subsequent positions; starting only after the final occurrence leaks earlier propagation.
   4. **Hidden forbidden methods:** none inherently in the proposed footprint pipeline, subject to point 3.

5. **Other risks, ranked**

   1. **The source does not uniquely specify the target.** In own `spec` runs, cutting “does what its docstring says” leaves the actual goal content accessible. A null cannot establish absent goal representation. Explicitly bound each claim to the information actually cut.

   2. **Action readout can become edit-completion scoring.** Later changed tokens are conditioned on earlier clean action tokens. Score the first choice-bearing token separately. For token \(x_t\), patch the state at \(t-1\) used to predict it; patching \(h_t\) cannot change its already-computed probability. Whole-state patches also remove unrelated information, so their effects are not goal-specific.

   3. **The mask check is backwards as written.** Making the final token invisible to other positions cannot affect an ordinary causal forward pass. The [existing code](<research repo>/runs/kaggle/gs_knock/gs_knock_src.py:108) instead prevents the final query from reading earlier keys. Also, GS-knock reports maximum mask-path discrepancy **0.16 log-odds**, despite its initial `<0.05` check. Use the unblocked custom-mask path as the baseline throughout and measure residual-level numerical error.

   4. **Sinks and massive dimensions are not merely nuisance.** Excluding their measurements does not remove their causal effects. Report full and filtered geometry with exclusions fixed from the clean run, per layer. Do subtraction, norms, dot products, and SVD in float32; finite fp16 gradients alone do not establish accuracy.

   5. **Gradient × footprint is only a local sensitivity diagnostic.** At one layer, \(-g\cdot F\) approximates replacing that layer’s residuals by cut states. It does not generally estimate the full attention cut, which also changes later source access. Validate against the corresponding patch before interpreting it.

   6. **Eight runs suffice for feasibility, not generality.** Own runs contain only two tasks; crossed runs are selected for a particular action. Token positions are not independent replications. Benchmark one long forward and backward case before trusting the 30–45-minute estimate.

**My recommendation:** prioritize temporal cutoffs, a few single-probe factorial checks, and corrected action indexing. Keep the geometry exploratory and describe the result as persistence of source-dependent effects until semantic specificity is independently established.