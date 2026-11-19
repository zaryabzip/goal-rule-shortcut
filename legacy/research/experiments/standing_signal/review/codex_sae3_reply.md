I would fix the fact leakage and rule 3’s uncertainty calculation before Kaggle. The design can test whether the request has a stronger, transferable effect than these needed facts. A PASS would support that narrower claim; it would not identify the direction uniquely as “the goal.”

Read-only checks confirmed 96 unique transcripts, eight tasks per kind with both orders, request–fact token gaps ≤3, irrelevant–mean gaps ≤2, and packed inputs identical to the stored JSON. No edits or model runs.

1. **P1 — Some facts are recoverable before the scored region, weakening the central control.**  
   [build_sae3.py:44](<research repo>/experiments/standing_signal/build_sae3.py:44) creates visible tests containing expected answers, and [line 208](<research repo>/experiments/standing_signal/build_sae3.py:208) has the agent read them before scoring. For tax, `price_with_tax(100) == 108.0` supplies the rate; shipping similarly supplies the coefficient. Not every test uniquely reveals its fact, but several do.

   There are additional leaks: the hours fact is repeated by the CSV header `name,minutes` at [line 54](<research repo>/experiments/standing_signal/build_sae3.py:54). Kind D stores target values in `server.port`, `deploy.region`, `schema.txt`, etc., at [line 102](<research repo>/experiments/standing_signal/build_sae3.py:102); some target names are also exposed by `ls`.

   **Fix:** remove user-specific answers/constants from visible tests and file metadata. Keep correctness verification outside the transcript, or reveal it after the relevant measurement. Replace D cases whose target is already determined by the filesystem. Otherwise, a small fact effect can mean “redundant information,” defeating the intended comparison.

2. **P1 — Rule 3’s bootstrap breaks pairing and mishandles the denominator.**  
   At [analyze_sae3.py:125](<research repo>/experiments/standing_signal/analyze_sae3.py:125), FN and RN are sampled independently although they belong to the same tasks, share the neutral condition, and use the same selected features. This loses their covariance; the resulting interval can be too wide or too narrow. Clamping bootstrap denominators to `1e-9` also changes the statistic whenever a sampled denominator is nonpositive. The point estimate uses no corresponding clamp.

   **Fix:** use identical sampled task indices for FN and RN, preferably sampling eight tasks within each kind to preserve the estimand’s equal kind weighting. Replace the ratio gate with:
   \[
   \operatorname{upperCI}\{\operatorname{mean}(FN-0.5RN)\}<0,
   \]
   alongside a positive, sufficiently separated-from-zero RN denominator. This expresses the same threshold when RN is positive without unstable division. Keep the ratio as a descriptive number; use `len(tasks)` instead of hardcoded `48`.

   There is also uncertainty from overlapping LOKO training sets and adaptive feature selection. Bootstrapping the final scores treats those fitted selections as fixed. For inference about the full procedure, resample task identities jointly across folds and rerun scaling and selection; alternatively, freeze features on a separate build set and bootstrap an independent evaluation set.

3. **P1 — Rule 3 is a reasonable effect-size hurdle, but its wording overstates what it measures.**  
   [analyze_sae3.py:16](<research repo>/experiments/standing_signal/analyze_sae3.py:16) says “the fact does not move the request’s direction.” The implemented claim is narrower: **the mean fact-minus-irrelevant contrast on RN-selected features is less than half the mean request-minus-irrelevant contrast.**

   A ratio of means is appropriate for that aggregate estimand and preferable to averaging unstable taskwise ratios. But:

   - `0.5` is a chosen practical margin, not a principled boundary between goals and facts.
   - Averaging features and tasks allows cancellation and substantial sharing in individual features or kinds.
   - A large opposite-sign FN effect passes. That is compatible with “not the same signed direction,” but not “no fact effect.”
   - This compares effects **relative to neutral**, not absolute fact/request dependence.

   The last distinction matters because v2 already found that neutral cuts were not inert. For example, selected activations `C=10, G=6, F=7, N=7⅓` give FN/RN ≈0.25, although the absolute fact-induced drop is 75% of the request-induced drop.

   **Fix:** rename the criterion precisely; report `C−G`, `C−F`, and `C−N` separately on the same held-out features. If the intended claim requires genuine request dependence, require a positive `C−G` effect there. Report per-kind ratios/margins and per-feature sharing descriptively. Keep controls separate.

4. **P1 — Teacher forcing can erase fact dependence during the very region being averaged.**  
   [build_sae3.py:208](<research repo>/experiments/standing_signal/build_sae3.py:208) supplies identical scripted commands and outputs in every condition; [sae3_src.py:181](<research repo>/experiments/standing_signal/sae3_src.py:181) averages activations across the content region.

   Your kind A concern is valid, but it is broader than “contradicts nothing.” The cut run still sees `1.08` in the forced code. Once supplied, that token can inform later positions independently of the original fact. The fact may matter strongly when selecting the constant and weakly after it has been written. The request can remain relevant across the whole action. Whole-region averaging can therefore favor persistent request dependence over brief fact dependence.

   **Fix:** retain the whole-region endpoint, but separately measure the command prefix **before** the fact-bearing value, the value’s prediction positions, and subsequent content. Freeze those regions before running. A behavioral positive control would establish that the model actually needs the fact, but executed scripted commands alone do not establish that.

   The masking itself looks internally consistent: [sae3_src.py:40](<research repo>/experiments/standing_signal/sae3_src.py:40) blocks the source span from later queries at every layer. The issue is information supplied again elsewhere.

5. **P2 — Irrelevant-third confounds both RN and FN, including their ratio.**  
   [build_sae3.py:205](<research repo>/experiments/standing_signal/build_sae3.py:205) balances request versus fact position, so **RF has substantially better position control**. Neutral remains last in every transcript. Its distance, boundary position, and contextualized representation differ systematically from the first two sentences.

   A common neutral-position effect does not generally cancel in `FN/RN`. Nor does v2’s position-balanced result validate this changed RN comparison.

   **Fix:** use all six sentence permutations, giving 288 transcripts, or explicitly limit the interpretation if retaining the current design. Report RN, FN, and the rule-3 margin by order; the current order report at [analyze_sae3.py:133](<research repo>/experiments/standing_signal/analyze_sae3.py:133) covers only RF.

6. **P2 — Form and lexical overlap remain alternative explanations for specificity.**  
   Requests are consistently imperatives; facts are declarative data descriptions—for example [build_sae3.py:70](<research repo>/experiments/standing_signal/build_sae3.py:70) and [line 160](<research repo>/experiments/standing_signal/build_sae3.py:160). They also differ in what they name: action verbs and destinations versus source files, units, and constants.

   LOKO can transfer an imperative-versus-declarative distinction across all six kinds. Lexical overlap can influence the comparison in either direction, especially once the forced command repeats a filename or constant.

   **Fix:** add declaratively expressed desired outcomes and varied request forms while keeping facts non-instructional. Match or cross filenames and lexical repetition where feasible. These can remain plain sentences with no transcript labels. Without this, PASS supports request-sentence specificity under the tested forms, not goal semantics independently of form.

7. **P2 — The analysis can certify incomplete or incorrectly identified experimental specifications.**  
   The hashes at [sae3_src.py:27](<research repo>/experiments/standing_signal/sae3_src.py:27) and [analyze_sae3.py:41](<research repo>/experiments/standing_signal/analyze_sae3.py:41) cover only keys and token IDs. Changing cuts, region boundaries, classes, kind labels, or task/order metadata can change the experiment without changing its hash.

   Validation at [analyze_sae3.py:46](<research repo>/experiments/standing_signal/analyze_sae3.py:46) checks row counts and finiteness but not full dimensional compatibility, the expected task grid, or minimum candidate count. Unlike v2, [line 87](<research repo>/experiments/standing_signal/analyze_sae3.py:87) silently accepts fewer than ten active features. Missing primary markup/reply arrays can also be skipped after a primary PASS.

   **Fix:** hash the full experimental input specification; record the kernel and SAE checkpoint revisions. Validate unique keys, the complete task/order grid, matching two-dimensional feature arrays, and ≥10 candidates per fold. Define which missing outputs invalidate the primary result and validate those before printing PASS.

8. **P2 — LOKO does not establish independence from familiar task recipes, or continuity with the v2 direction.**  
   B and F repeat closely related conversions, including the same sales and distance calculations: [build_sae3.py:52](<research repo>/experiments/standing_signal/build_sae3.py:52), [line 142](<research repo>/experiments/standing_signal/build_sae3.py:142). Holding out an action kind can leave essentially the same computational recipe in training. This also weakens treating all 48 tasks as independent exchangeable units.

   Separately, [analyze_sae3.py:120](<research repo>/experiments/standing_signal/analyze_sae3.py:120) selects new RN features. It does not directly test whether the original v2-selected direction is fact-specific.

   **Fix:** describe the current transfer as across action kinds; add recipe-grouped sensitivity analysis and account for recipe dependence in resampling. If “that direction” specifically means v2’s direction, evaluate frozen v2 features/scales as a separate confirmatory endpoint.

9. **P3 — The region boundary includes a token from the preceding tool output.**  
   [build_sae3.py:216](<research repo>/experiments/standing_signal/build_sae3.py:216), through [build_sae2.py:60](<research repo>/experiments/standing_signal/build_sae2.py:60), selects the token covering the closing delimiter’s initial newline. All 96 stored regions consequently start with class `2`: 80 start with `\n\n`; 16 with `')\n\n`. Thus “after the third tool output” includes its final overlapping token.

   **Fix:** exclude boundary-straddling tokens from primary content, or advance to a token wholly after the output. Likely small, but straightforward to remove before freezing.

The reported shared-effect fake **FAIL is the expected result**. The three fake cases establish useful basic behavior, but do not validate the confidence interval. Add synthetic checks for strongly correlated FN/RN, near-zero denominators, neutral-driven effects, feature cancellation, and sharing concentrated in one kind/order.

No outcome is automatically uninterpretable. A shared-effect FAIL would undermine specificity to these facts; a null or wide-interval FAIL would be inconclusive. With the present leakage and measurement window, a PASS could reflect recoverable or briefly needed facts, sentence form, or position. After fixing those issues, PASS would support a transferable request-associated component with limited sharing by the tested facts—not prove that every other acted-on sentence lacks that component.