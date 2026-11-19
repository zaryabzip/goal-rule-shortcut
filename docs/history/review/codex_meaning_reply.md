**The existing direction is best described as a request-sensitive “satisfied / can conclude successfully” direction.** It reads goal–outcome compatibility and causally promotes false completion claims. The evidence does **not yet distinguish task completion from result correctness or broader positive evaluation**, nor establish that natural stopping requires this direction.

I would solidify that interpretation before building another direction.

**A. What the existing evidence establishes**

| Evidence | What it establishes | What remains open |
|---|---|---|
| Crossed G stories | Request words and result content alone cannot explain the balanced contrast: each occurs on both sides. | Their **relationship** simultaneously defines correctness, compatibility and goal satisfaction. Crossing does not separate those meanings. [Construction](experiments/standing_signal/goal_direction_transcripts.md:3) |
| Column-match control | The goal direction has effects beyond this particular literal-match direction. | Generic **semantic** matching remains possible. Column match itself reads the v4 labels strongly; failure of one control to steer is not exclusion of the broader concept. [Results](experiments/standing_signal/NOTES.md:703) |
| Target swap | Strong evidence of request-relative evaluation: identical work and output acquire different readings when the requested target changes, including at non-final checks. Excludes a purely output-based, position-based or target-magnitude explanation. | Correctness relative to the requested threshold changes too. This does not separate correctness from completion. [Results](experiments/standing_signal/NOTES.md:713) |
| S2, “needs the goal” | The request contributes to the reading. | “Needs” overstates it: the gap falls from about 27 to 18 rather than disappearing. Much survives without the request. [Results](experiments/standing_signal/NOTES.md:703) |
| Positive steering | Strong causal influence on stopping **and asserting success**, beyond random and column-match pushes. | Could act through evaluation, confidence or conclusion policy. Continuous intervention does not locate the normal computation. [st2](experiments/standing_signal/NOTES.md:762) |
| Negative steering | Some opposite behavioural influence: 7/20 run commands versus 0/20 for either control. | Reworking success misses the primary criterion; false-denial specificity is label-sensitive. It is not an equally established bidirectional completion switch. [goal4sn](experiments/standing_signal/NOTES.md:818) |
| Necessity | Small, specific effects on teacher-forced distributions. | Single-direction and subspace primaries were not shown; the distributions concern far-tail tool-call probabilities. Behavioural removal did not make the model resume work. [Clamps](experiments/standing_signal/NOTES.md:785), [far-tail caveat](experiments/standing_signal/NOTES.md:859), [L4](experiments/standing_signal/NOTES.md:962) |

Two distinctions matter:

- **The logit-lens evidence cited here concerns the mean request-presence footprint, not the crossed goal-met direction.** Its “enough / required / reached” vocabulary is descriptive evidence about that other object, not semantic identification of this direction. [NOTES](experiments/standing_signal/NOTES.md:633)
- The saved replies support something broader than faulty numeric comparison. In fsA, `code_4` claims tests are already passing after **zero commands**; in st2, explicit errors become passing tests. However, “stop at once” is too uniform a description: some fsA histories first ask for clarification or attempt a command, then claim success after the nudge. [Raw fsA](runs/standing_signal/goal4fsA_out/goal4fsA.json), [st2 error types](experiments/standing_signal/NOTES.md:777)

There is also already **limited specificity evidence**: earlier layer-22 judgment steering follows complementary question meaning rather than simply increasing “Yes”; lower doses affect goal judgments before column judgments, whereas larger doses flip both. Retain this evidence, but do not equate its layer/dose with the current module-23 intervention. [Earlier controls](experiments/grs_crossed/RESULTS.md:156), [dose series](experiments/grs_crossed/RESULTS.md:195)

**Smallest useful set, in order**

1. **Audit the frozen direction across existing artifacts.**  
   First report both fixed-result request swaps separately, all four cell scores, and evidence versus decision positions—not just their averaged interaction. On saved G/C activations, test whether the goal reading retains held-out variation beyond column-match scores. This can expose lopsidedness or shared matching; residualizing against C cannot certify semantic purity.

   Then use existing own histories to identify three distinguishable states: correct work underway, observed defective result, and demonstrated completion. Forward-score the unchanged prefixes with the frozen direction, before their subsequent verdict. Certify labels only where saved evidence supports them; distinguish uncertain from known-unmet. This is the cheapest bridge to the actual agent setting, but unmatched stages make it diagnostic rather than decisive.

2. **Run a tightened goal4sp as the specificity screen.**  
   Keep its matched goal/plain numeric and test comparisons, natural-gap dose and random controls. **As designed, it mainly tests acquiescence or corruption of unrelated judgments—not generic satisfaction/conclusion.** The design explicitly acknowledges that limitation. [goal4sp](experiments/standing_signal/TESTS3_DESIGN.md:377)

   The smallest changes I would recommend:
   
   - Complement question polarity: completion and remaining-work questions must move in opposite answer directions.
   - Include non-goal **acceptability/satisfaction** and semantic-match judgments, not only capitals, arithmetic and grammar.
   - Examine effects conditional on baseline confidence; different resistance to intervention can resemble specificity.
   - Compare the direction’s natural readout as well as intervention effects. Primary answer scoring can remain forward-only; Part B generation is unnecessary for this first screen.

   A broad effect would weaken specificity. A null on unrelated questions would **not** prove goal status: factual truth and practical satisfaction are different alternatives.

3. **Test correct-but-incomplete work under matched acceptance scopes.**  
   This is the decisive missing semantic contrast. Use the existing direction first; do not train a replacement before seeing its response.

“Not done, nothing wrong” is valid **if correctness means the validity of work already performed**. If “correctness” means satisfying the entire request, it becomes definitionally inseparable from goal attainment.

A simple early-prefix versus finished-prefix comparison is insufficient: it changes stage, length, artifact availability, evidence and uncertainty. Merely looking at data before producing anything is especially weak. Prefer a **correct, substantive intermediate deliverable with a known remaining obligation**.

**B. A proper real-task contrast**

The current health_trial shape is **salvageable as a request-relative report-accuracy control, not as the distinguishing completion contrast**.

It fixes two earlier problems: the agent actually runs the report-producing job, and commands do not visibly type the other request’s setting. But:

- Not-met still means eight extra or missing records. [Reviewed cells](experiments/realenv/goal_v5_review.md:7)
- An unopened configuration supplies the outcome variation; this is plausible operational variation, but it does not show the request shaping the agent’s workflow. [Builder](experiments/realenv/goal_v5.py:24)
- The turns remain scripted, and the substantive production step is one invocation. Real execution alone does not establish natural agent behaviour.

For the new contrast, **not met should primarily mean “legitimate requested work remains,” while all completed work is correct**. Retain wrong-result cases as a separate diagnostic group. Do not make unrelated activity, abandonment or repair after an agent mistake the defining negative class.

The cleanest small crossing is **acceptance scope × work stage**, rather than forcing every design into a diagonal:

| Required scope | Correct first deliverable complete | Both correct deliverables complete |
|---|---:|---:|
| First deliverable sufficient | Met | Met |
| First plus downstream deliverable required | Not met | Met |

For example, a domain workflow can produce a reconciled dataset and then a substantive summary. This is a conceptual contrast, not a proposed transcript draft.

Why this helps:

- At the first checkpoint, **the same history** is met or unmet depending on the remaining obligation.
- Within the broader request, completion changes without discovering or correcting an error.
- The narrower request supplies a control for the ordinary stage/length shift: compare the stage change under broad versus narrow scope.
- The second product must be a legitimate extension of the same workflow, and the narrow request must permit it. Avoid making the control an unrelated-task detour.

This interaction cancels additive request and stage effects; it does **not** magically cancel every interaction involving complexity or expectation. Replicate with deliverable identities and valid work orders exchanged. Balance labels across the collection rather than insisting each quartet contain two positives and two negatives.

For transfer:

- Obtain histories from **Qwen3-8B working with thinking on through the actual bash-tool interface** in the one environment.
- Read at natural tool boundaries, before self-verdicts leak the answer.
- Use request-swapped prefixes only when their commands **and thinking remain coherent under both requests**. Otherwise use matched natural histories; identical commands are not worth manufacturing implausible behaviour.
- Establish practical solvability and successful untouched runs before steering. The present eligibility runner is thinking-off, so it does not establish this for the requested regime. [Runner](experiments/realenv/solvable_local.py:1)
- Keep the old direction frozen and evaluate it first. Any later direction gets separate artifacts and results.

The existing histories inform interface choice, but cannot be pooled as one environment: the 41-turn run executes markdown as shell commands; the 51-turn coding run uses submitted-code/verdict feedback; goal4rl uses actual bash calls. Their shared long duration is not shared experimental validity.

**C. Constraints currently at risk**

- **Authorship:** realenv’s recorded decision says written transcripts build directions and own runs only test transfer. That conflicts with this request’s priority for real agent transcripts. Resolve that methodological choice before drafting; do not silently inherit the older restriction. [DESIGN](experiments/realenv/DESIGN.md:7)
- **Ordering:** the current plan proceeds toward building a new direction before settling the old one’s meaning. Reverse that order. [Stage 1](experiments/realenv/DESIGN.md:87)
- **Domains:** classify by the work required. The two LiveCodeBench tasks are coding; health_trial is safety-data reporting, not clinical reasoning. A familiar domain wrapper does not supply substantive domain diversity.
- **Persistence:** correct-but-incomplete work is a status contrast only while continued commitment is held fixed. Contrasting pursuing versus abandoning the request would return to the existing persistence programme. [Prior scope](experiments/goal_knob/README.md:26), [handoff](CLAUDE_TO_CODEX.md:300)
- Preserve the existing results, including their limits. No need now for another model, another steering sweep or a larger dataset.

No files changed, drafts written or model runs launched.