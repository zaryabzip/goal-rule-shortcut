**The LOPO split and share math are correct, but a PASS would support a narrower claim than “a goal is set.”** Fix the missing-data handling and clarify the control comparison before unblinding. No edits or model runs performed.

1. **High — Missing data can silently change the cohort and primary layer.** [analyze_t5.py:50](<research repo>/experiments/standing_signal/analyze_t5.py:50), [72](<research repo>/experiments/standing_signal/analyze_t5.py:72).  
   `probs` comes from surviving vectors across all layers. A completely lost problem disappears, including from `drop18`; errors/missing records otherwise count as “sink” drops. Consequently “of 60,” “19 training problems,” and the layer switch can be wrong. Different statistics also silently use different surviving subsets.  
   **Fix:** derive the expected 20 problems from the input manifest; distinguish errors, missing artifacts, and sink exclusions; print training/test counts and paired problem IDs. Compare transfer sizes on a common paired cohort. Insufficient usable data should yield **INDETERMINATE**, not PASS/FAIL.

2. **High — Bootstrap resamples already-fitted LOPO scores, omitting consensus-fitting uncertainty.** [analyze_t5.py:64](<research repo>/experiments/standing_signal/analyze_t5.py:64), [83](<research repo>/experiments/standing_signal/analyze_t5.py:83).  
   Each held-out score depends on 19 other problems, so these scores are dependent through overlapping training sets. The current interval is a fixed-score bootstrap, not a bootstrap of the complete LOPO estimator. Coverage for the claimed inference is unestablished.  
   **Fix:** resample problem clusters and refit weighted consensuses inside each replicate, excluding **every copy of the held-out problem identity**. If retaining current intervals, explicitly label them conditional on fitted consensuses. Also handle empty/nonfinite samples: `boot()` and `cons()` currently crash on empty inputs.

3. **High — The N gate tests within-kind discrimination, not discrimination of the transferred signal.** [analyze_t5.py:91](<research repo>/experiments/standing_signal/analyze_t5.py:91).  
   F-trained **F−N** is a reasonable held-out within-F check; it is not circular because the problem is excluded. But F-trained **C−N**, and C-trained **F−N**, are the comparisons that ask whether the *transferred* signal exceeds N. Those are absent. C-trained **C−N** additionally compares different task wording.  
   **Fix:** add the paired cross-kind contrasts:
   - `s(C, Ug_F) − s(N, Ug_F)`
   - `s(F, Ug_C) − s(N, Ug_C)`  
   
   Record any pass-bar amendment before viewing results, and preserve the original frozen verdict separately. A matched C-statement control is still needed for symmetric word-control claims.

4. **High — N is a useful declarative control, but does not isolate goal-ness.** [build_test5.py:45](<research repo>/experiments/standing_signal/build_test5.py:45), [t5_spans.txt:2](<research repo>/runs/standing_signal/t5_spans.txt:2).  
   F versus N changes imperative/assertion form, action verb, presupposed file state, and cut length—not just presence of a goal. N can also pragmatically convey a desired outcome in a user message. The subsequent forced implementation makes it especially unsafe to call the entire N context “no goal.”  
   **Fix now:** describe N as “declarative outcome wording”; interpret F>N as request-versus-assertion discrimination. Delete the claim at [analyze_t5.py:13](<research repo>/experiments/standing_signal/analyze_t5.py:13) that failure establishes “follows the words.” Failure only means the proposed distinction was not demonstrated. A later design needs matched declaratives for both F and C and multiple sentence forms.

5. **High — The transfer statistic measures relative coherence, not goal specificity.** [analyze_t5.py:85](<research repo>/experiments/standing_signal/analyze_t5.py:85).  
   `s(goal, Ug) − s(material, Um)` can be positive even if goal and material consensuses substantially overlap. Conversely, highly coherent repeated control wording can make it negative despite real goal transfer. Similar positive cross-direction medians can also be tiny relative to same-kind scores.  
   **Fix:** retain frozen `d`, but report the full goal/material × goal/material-projector matrix, consensus principal angles, and cross-kind versus same-kind shares. State that the ratio tests symmetry of the two `d` medians, **not retention of within-kind signal or footprint magnitude**.

6. **Medium — Equal region tokens do not make the hidden-state environment identical.** [build_test5.py:79](<research repo>/experiments/standing_signal/build_test5.py:79), [scale_src.py:110](<research repo>/experiments/standing_signal/scale_src.py:110).  
   I verified all 20 F/C/N region-token triples are identical. Nevertheless, clean states differ with the first sentence, and goal-cut states need not coincide: the cut sentence’s length and the positions of later tokens remain different. F cuts have 18–27 tokens, C 19–23, N 14–23; N is consistently four tokens shorter than F.  
   **Fix:** avoid claiming footprints differ *only* by the identity of deleted content. Report lengths and overlap/position sensitivities as limitations. Rank matching removes energy weighting, not intervention-length or contextual effects.

7. **Medium — Shared execution and lexical repetition permit alternative explanations in either direction.** [build_test5.py:54](<research repo>/experiments/standing_signal/build_test5.py:54).  
   C names the function and `solution.py`, then the measured region writes that function with its docstring. F/N share outcome words and file names with the execution/output context. This can favor C alignment or F–N similarity without establishing goal representation. Moreover, F and C ultimately use the same implementation-to-output pipeline; this tests two instructions for closely related work.  
   **Fix now:** limit the claim to transfer between these two request templates in this coding environment. Existing saved SVDs cannot disentangle execution stages or lexical repetition; that needs later extraction/design changes.

8. **Medium — No integrity gate precedes the verdict.** [analyze_t5.py:28](<research repo>/experiments/standing_signal/analyze_t5.py:28).  
   The loader ignores the kernel’s I1/I2 checks, does not validate expected keys/ranks/finite arrays, and assumes nonempty sink-filtered positions.  
   **Fix:** validate completeness and established kernel-check tolerances before scoring; guard empty masks and require eight usable directions. Report failures explicitly.

**What is not a bug:** excluding `q == p` correctly prevents cross-kind problem leakage; QR plus the mean squared projection implements the stated rank-matched share; stacked SVD implements the mean-projector consensus. `drop18 > 20` correctly means “more than one third of 60” once the cohort is fixed. The absolute-value ratio is redundant, but cannot admit negative medians because both lower CI bounds must already exceed zero.