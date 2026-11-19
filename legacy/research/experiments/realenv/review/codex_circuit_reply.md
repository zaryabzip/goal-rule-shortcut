**I’d run A first, then use causal attribution to localize its effect.** The evidence supports shared retrieval and completion-related computation; compactness remains unproven. The odds below are subjective estimates.

1. **The 512 heads: expect some compression, but don’t assume a tiny circuit.**

   The experiment establishes that masking this particular 512-head set reproduces most request-cut damage. It does **not** establish that 512 are required. Attention ranking ignores what heads write and whether downstream computation uses it.

   One important qualification: [the random sets were drawn from outside the selected set](<research repo>/experiments/standing_signal/pack_goal4h.py:44). Their near-zero damage therefore does not estimate masking an arbitrary 44% of heads.

   I would rank **predicted effects of the actual request-source masking intervention**, summing over the positions edited in goal4h. Then verify exact masks at 8/32/64/128/256/512 heads, followed by conditional pruning and swaps on build domains. Also test restoring access from the fully masked baseline: redundancy can make individual deletion scores misleading. Include random sets sampled from the full head population and attention-matched controls.

   My guess: **128–256 heads for 80% damage, 256–512 for 90%**. I give **≤32 heads reaching 80% about 15% odds**. These are broad priors. The current curve suggests substantial distributed or redundant access, although ranking inefficiency probably contributes. A small destructive set would identify a bottleneck, not enumerate the entire reader circuit.

2. **The neuron null retires these 64 as substantial carriers. It does not settle neuron-level implementation generally.**

   Roughly 0.03 nats against a 2.6-nat gap is a small effect even when statistically distinguishable. The strong same-position positive controls make this an informative null: decision-token patching can affect the assay.

   The selection rule is a plausible culprit. Stable interaction coding selects neurons that *report* compatibility; causal operands and gates can primarily encode request or state main effects and therefore fail that rule. It also targets the less transferable wrong-result component. Low write-vector cosine with \(d\) adds little certainty because downstream transformations matter.

   Decision-token-only intervention can miss earlier computation, but I would not blindly extend these same 64 across the transcript.

   **One bounded neuron test remains worthwhile:** localize influential MLP blocks/positions, rank neurons there by donor-difference × output gradient on the **work-remaining interaction**, then verify 64/256/1024-neuron donor patches against matched controls. If 1024 effect-selected neurons still explain under roughly 10% with working positive controls, stop pursuing a compact native-neuron explanation in this assay.

3. **A compact task-general completion mechanism is plausible; a compact end-to-end goal circuit is a substantially harder bet.**

   Shared computation almost certainly exists. It could involve reusable retrieval followed by distributed task-specific comparison and a relatively small continuation mechanism.

   My odds are approximately **50% for a compact late completion/continuation mechanism**, and **20% for a compact circuit supporting the full “read goal → compare state → decide” account across domains**. The neuron null lowers confidence in an obvious sparse implementation, not in shared computation itself.

   The method I would prioritize is **activation attribution over heads and MLPs, exact patching of candidate sets, conditional pruning, then targeted path patching**. Use the written request×state contrasts and gradients at both donor endpoints. Freeze selection before held-out verification. Path patching then tests whether the proposed retrieval, comparison and decision stages actually connect. A global edge search or CLT replacement adds considerable machinery before establishing a promising causal location; replacement-model faithfulness also needs separate verification.

   A concrete compactness target would be **≤32 heads plus ≤256 specified neurons/features**, reporting positions and dimensions. Whole MLPs count as localization, not compact explanatory units. For a strong circuit claim, require approximately **80% of the behavioral interaction recovered by restoration and removed by corruption**, across fresh families in both held-out domains, clearly exceeding matched controls. A 50% result would establish a substantial partial mechanism. Request swaps at fixed state and unrequested-defect controls must work as predicted. Own-run artifact behavior remains necessary for the broader agent-behavior claim.

   **Cheapest screen:** the 12 build tasks × four \(R_{\text{absent}}\) cells: 48 stories. Start with decision-position head and whole-MLP outputs, donor forwards and target forward/backward passes, then exact-patch a few candidate sets. Frozen weights, batch one, checkpointing and no KV cache are the practical starting configuration on 2×T4. Expand positions after this screen.

4. **Choose A now; reserve B for behavioral confirmation.**

   A preserves the template and supplies an identifiable baseline effect. B combines a new direction/template with a comparatively small natural stopping contrast and only seven complete-state stops.

   One correction to the headroom interpretation: 98.8% unfinished-state continuation leaves plenty of room to induce premature stopping. What is missing is **natural completion-dependent stopping**: thinking-off separates complete and unfinished boundaries by only about two percentage points. Forcing stops there could demonstrate influence without demonstrating removal of a naturally used completion mechanism.

   For A, I would set this bar:

   - Use the **request×state interaction**, retaining raw nats; the broad-request absent-versus-done gap alone is insufficient.
   - Require removal to erase **≥20% of that interaction beyond matched controls**, consistently in both held-out domains, with family-clustered uncertainty excluding zero.
   - Require correct-status restoration to recover **≥50% of the loss** using scalar values calibrated on other build domains. An exact undo is only a sanity check. Status-shuffled restoration must fail.
   - Keep the whole-layer donor positive control, match actual residual displacement, and report \(R_{\text{partial}}\) separately. Its weak held-out-domain gap limits any general claim about unfinished work.

   **Change the immediate endpoint, not the eventual claim standard.** Passing A establishes natural use in written completion decisions. It does not satisfy the earlier own-agent behavioral bar of meaningful artifact damage beyond controls and status-specific rescue. B becomes worthwhile after A passes and an on-template baseline demonstrates reliable completion-sensitive behavior.
