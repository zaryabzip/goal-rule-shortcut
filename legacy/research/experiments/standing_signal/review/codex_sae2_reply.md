**Do not run this version yet: the stored region boundaries contain a blocking bug.** I checked the source and decoded the existing inputs using the tokenizer only; no edits or model runs.

**1. Blocking: 48/192 regions start in the wrong place.**  
[build_sae2.py:71](<research repo>/experiments/standing_signal/build_sae2.py:71) searches the entire transcript for the second output’s last line. It finds earlier substrings:

| Tasks | Intended output | Actual match |
|---|---|---|
| All eight F tasks | `old` | Inside `folder` in the neutral sentence |
| `bug_4` | `yes` | Goal/statement sentence |
| `env_2` | `out` | Inside `output` in the system tool description |
| `env_6` | `3` | Inside `python3` in the goal/statement |
| `env_7` | `helpers` | Earlier `ls` output |

These are 12 tasks × four variants/orders. Some regions consequently include the manipulated sentence itself, earlier transcript sections, or system text. Order balancing cannot repair that.

**Fix:** derive boundaries from the specific rendered message, or anchor the search inside the third tool response and match its complete output. Assert that every region starts at the intended second-output boundary. Rebuild and inspect all 192 before freezing.

**2. Gate choice: use the per-task goal/neutral permutation; report sign reversal descriptively.**  
Replace the sign-reversed gate at [analyze_sae2.py:90](<research repo>/experiments/standing_signal/analyze_sae2.py:90).

Your concern is correct. `z = (neutral-cut activation − goal-cut activation)/s`; meaningful task-related features can have either sign. TopK competition can also produce both increases and decreases. The reverse selection tests for transferable effects in the opposite direction, not absence of goal specificity. Requiring it to fail introduces an unnecessary asymmetry requirement.

Freeze this procedure:

- Draw one independent swap bit **per task**, shared across its two orders. Preserve the request/statement pairing if both enter the statistic.
- Apply the corresponding sign flip to the task contrast, then **rerun feature ranking and every LOKO fold**.
- Use at least 999 permutations and a one-sided empirical value: `(1 + count(null_stat >= observed_stat))/(B + 1)`.
- Retain the substantive hurdle of ≥5/6, plus permutation `p ≤ .05`. Report reverse-direction results separately.

The count is coarse: if its null 95th percentile is six, no observed count can exceed it. That means the count cannot distinguish the effect under this design. Freeze a continuous secondary statistic or tie-breaker now if desired; do not introduce one after seeing saturation. Use fixed bootstrap resampling indices across permutations to avoid adding bootstrap simulation noise.

This tests paired contrast symmetry/exchangeability under the null; it does **not** remove systematic wording or relevance confounds.

**3. High: the statement “positive control” remains confounded and should not currently gate PASS.**  
[build_sae2.py:53](<research repo>/experiments/standing_signal/build_sae2.py:53), [analyze_sae2.py:62](<research repo>/experiments/standing_signal/analyze_sae2.py:62).

In the stored inputs, requests exceed their statements by **2–8 goal tokens, mean 4.59**, in all 96 order-specific pairs. Their matched neutrals also change length. Thus request/statement comparisons change the surrounding prompt as well as the manipulated sentence. Statements can additionally imply requests or assert an already-satisfied condition contrary to the initial files.

The current comparison uses request-minus-statement **goal-cut drops**, without subtracting each variant’s neutral-cut effect. Subtracting random features does not resolve those differences.

**Fix:** either make this descriptive, or redesign the pair for matched length, semantic content and context. For the latter, use the interaction  
`(goal-drop − neutral-drop)request − (goal-drop − neutral-drop)statement`,  
with the same nuisance sentence across the pair. Even then, describe it as request-form specificity, not a validated positive control for standing goals.

**4. High: the neutral is more than merely repetitive—it is often unfinished prose.**  
[build_sae2.py:23](<research repo>/experiments/standing_signal/build_sae2.py:23).

Examples end in “for.”, “quick.”, “by.” and “from.” The stored requests contain **62/96** neutrals with endings `for/this/quick/by/from`. This introduces grammaticality and continuation-expectation differences, while padding choice tracks goal length.

Repeated wording alone would limit generalization; these fragments create an additional systematic confound.

**Fix:** use several complete, grammatical neutral sentence families, matched in rendered token length and distributed across kinds. Hold out neutral wording families when assessing transfer. Avoid matching length by truncating grammatical constituents.

The “acted on versus never acted on” distinction depends on the claim:

- For **dependence on task-relevant instructions versus incidental background**, it is part of the intended contrast.
- For **a standing-goal representation**, relevance, instruction form, lexical overlap and continuation coherence remain alternative explanations.

That stronger claim needs an additional relevant non-goal control or a design that varies goal status while holding content and continuation relevance substantially fixed.

**5. High: the saved region summaries can still make a structural-token PASS look semantic.**  
[build_sae2.py:74](<research repo>/experiments/standing_signal/build_sae2.py:74), [sae2_src.py:158](<research repo>/experiments/standing_signal/sae2_src.py:158).

Even after boundary repair, the region mixes action commands, tool outputs, final replies and delimiters. It extends through successful completion. A feature responding only at turn boundaries—or only in the final completion message—can pass the pooled bar. Three maximum-activation contexts cannot establish sustained activity.

**Fix before collection:** save separate summaries for assistant content, tool content and structural tokens, and distinguish pre-completion from final reply. Freeze which region supports the primary claim. If “task in progress” is central, require evidence before completion and inspect persistence across positions; whole-region means alone cannot establish it.

**6. Medium: LOKO and position reporting need tightening.**  
[analyze_sae2.py:53](<research repo>/experiments/standing_signal/analyze_sae2.py:53), [analyze_sae2.py:99](<research repo>/experiments/standing_signal/analyze_sae2.py:99).

- Feature ranking excludes the held-out kind correctly. However, normalization and eligibility use **all kinds’ clean activations**. This is transductive preprocessing, not fully held-out selection. Compute both within each training fold for a strict LOKO claim.
- The active filter matches the docstring, but 24 transcripts can represent only 12 tasks because orders repeat tasks. Define eligibility over tasks if task breadth is intended.
- Averaging the two orders correctly balances their average contribution. It does not establish order invariance.
- The reported order split uses only the selection trained without A, then evaluates all kinds, including its training kinds. Replace it with each task’s own held-out-fold selection; report task-level intervals and the paired order difference.

The kind-label shuffle at [analyze_sae2.py:95](<research repo>/experiments/standing_signal/analyze_sae2.py:95) is implemented as a task-level shuffle preserving group sizes. It asks whether the **particular kind grouping** matters. A genuinely shared effect should survive it; 50/50 is not itself evidence of a defective signal. Keep it descriptive and avoid treating it as a no-effect null.

**7. Medium: the random-feature control is too unstable to carry a verdict.**  
[analyze_sae2.py:80](<research repo>/experiments/standing_signal/analyze_sae2.py:80).

One random set of ten features per fold is a noisy comparator, can overlap the selected set, and need not match activation frequency or scale. Its draw also depends on all earlier consumption of the global bootstrap RNG.

**Fix:** use a separate RNG stream and many random sets, excluding selected features and matching training-fold activation prevalence/scale. Report the resulting reference distribution. The current bootstrap is conditional on one chosen random set and fixed feature selections; it does not include their uncertainty.

**8. Implementation audit: the named indexing changes mostly look correct; validity handling needs work.**

- **Region-only residuals:** [sae2_src.py:57](<research repo>/experiments/standing_signal/sae2_src.py:57) correctly slices once; subsequent masks index those regional arrays.
- **`farg` offset:** [sae2_src.py:159](<research repo>/experiments/standing_signal/sae2_src.py:159) correctly maps masked regional indices back to absolute transcript positions.
- **Valid mask:** [sae2_src.py:89](<research repo>/experiments/standing_signal/sae2_src.py:89) consistently applies the clean-derived mask to every condition. However, its median is now regional rather than full-transcript, changing the exclusion rule. Save excluded counts/positions; assert nonempty masks and finite arrays.
- **Ranking:** [analyze_sae2.py:70](<research repo>/experiments/standing_signal/analyze_sae2.py:70) implements lexicographic ranking only if the mean term cannot overwhelm 1000. Use explicit lexicographic sorting and assert at least ten eligible features.
- **Incomplete/stale artifacts:** the time guard can produce partial outputs ([sae2_src.py:75](<research repo>/experiments/standing_signal/sae2_src.py:75)); missing primary files merely return ([analyze_sae2.py:49](<research repo>/experiments/standing_signal/analyze_sae2.py:49)). Require all 192 expected keys, matching input hashes, shapes and finite values. Mark missing/incomplete/invalid data **INVALID**, separately from scientific FAIL.

The inherited SAE encode/decode paths show no new obvious regression by inspection. That is not runtime verification.

After these fixes, a PASS can support **transferable SAE activation dependence on goal sentences relative to the specified controls**. It still cannot establish semantic standing-goal features or causal use by the model. A FAIL would reject this particular ten-feature selection/aggregation bar, not the existence of goal information. The zero-effect and planted-effect checks validate useful wiring, but do not calibrate adaptive selection among thousands of correlated features; the task-level permutation addresses that gap.