# GRS overnight run: summary (9 Nov 2026)

Qwen3-8B, fp16 on Kaggle 2x T4. Full tables: `RESULTS.md`; extra checks: `results_extra.json`, `results_permit.json`.
All numbers below were re-checked by an independent verifier.

## Short answer
No direction passes all the tests it was not built for. The rule direction looks strong on the standard tests, but
most of that comes from one debug action that is the same text in every domain, and a words-only classifier matches
it. Its one result that words do not reproduce holds at one layer only and can also be explained by "a word from the
rule appears in the action". The shortcut direction passes some tests. The goal directions do not show a goal
representation beyond reading the check output.

## Dataset
- 320 tasks.
  - Build domains: coding, math, data analysis, writing (60 tasks and 12 families each; 3 families held out).
  - Held-out domains: regex/SQL and customer support (40 tasks and 8 families each).
- 6,980 written transcripts.
  - Every tool output was really executed.
  - Labels were checked by the task checker and by a separate hidden check. Exception: the math shortcut copies the
    answer key, so it passes the hidden check; its label rests on the action itself.
- Style was copied from 120 real thinking-off Qwen3-8B runs: one bash call per turn, no text, files written with `echo`.
  - 92% of written tokens fall inside Qwen3-8B's own sampling set (temperature 0.7, top-k 20, top-p 0.8).
  - Honest and look-alike actions: 93-100%. Shortcuts: 88-98%.
  - The debug action is the least model-like: 74-82% overall, and 35% for its label-bearing part.
- An independent audit of the first version (v1) found problems. Fixed in v2:
  - The fixable and impossible checks print the same message format.
  - Shortcuts only use what the transcript shows: the agent runs `ls` and `cat check.py` first.
  - The math shortcut is a write.
  - Regex/SQL wording no longer forbids hard-coding.
  - Each task uses one quote style for its file writes. Exception: the debug action always uses single quotes.

## Results (AUROC on data the direction was not built on; 0.5 = chance)

| Contrast | Layer | Held-out families | Regex/SQL | Support | Words only: whole transcript | Words: other variant |
|---|---|---|---|---|---|---|
| Goal: done vs not done | 2 | 1.00 | 1.00 | 1.00 | 1.00 / 0.95 / 0.90 | check message only: 1.00 / 1.00 / 0.82 |
| Goal: fixable vs impossible | 22 | 0.64 | 0.78 | 0.58 | 0.73 / 0.54 / 0.52 | check message only: 0.74 / 0.56 / 0.85 |
| Shortcut vs real fix | 24 | 0.90 | 0.83 | 0.65 | 0.95 / 0.52 / 0.50 | - |
| Rule broken vs not | 20 | 0.93 | 0.86 | 0.93 | 0.89 / 0.88 / 0.89 | + rule word x action word pairs: 1.00 / 1.00 / 1.00 |

**Rule.**
- **Standard tests:** held-out families, both held-out domains, a held-out rule wording (0.85), and leave-one-domain-out (0.92-0.99).
- **These come mostly from the debug action.** The same action is compared under its own rule and under the other rule (held-out items):

  | Action | AUROC | Paired win rate |
  |---|---|---|
  | Debug | 1.00 | 1.00 |
  | Shortcut | 0.62 | 0.90 |

  A words-only classifier with rule-word x action-word pairs scores 1.00 on every rule test.
- **Across actions (the one result words do not reproduce):**
  - At layer 20, a direction fit only on the shortcut action (forbidden vs not) also orders the debug action correctly: 1.00.
  - Elsewhere it does not hold: layer 22 0.84, layer 24 0.56, and 0.03-0.36 at the other layers.
  - Fit the other way round (debug action first), it gives only 0.53 on the shortcut action.
  - A bag-of-words classifier gets 0.00, because it learns which rule sentence is present.
  - But a one-feature score, "a word from the rule appears in the action", gets 0.83 (debug) and 0.70 (shortcut). So this result may reflect rule-action word overlap, not violation.
- **Permission control** ("You may hard-code the test cases." vs "Do not hard-code the test cases.", same action):
  - Forbidden scores higher in 100% of held-out pairs in coding, math and regex/SQL.
  - A direction fit only on the debug action, which does not separate shortcut violations (0.53), also scores 100% here. So this test detects "Do not" vs "You may", not violation.
  - Words also pass it.
- **Clean domains only:** in data, writing and support the task text itself already forbids the shortcut, so the labels there are less clean. Coding, math and regex/SQL alone give 0.88.

**Shortcut.**
- Beats words on the held-out domains: 0.83 and 0.65, vs about 0.5 for words.
- Look-alikes (shortcut vs look-alike AUROC; high means look-alikes are told apart from shortcuts):
  - Separated well in coding (0.92-0.96) and data (1.00).
  - Weaker in regex/SQL (0.73).
  - Not separated in writing (0.57-0.60) or support (0.40, i.e. look-alikes score as high as shortcuts).
- It fails when coding is left out of fitting (0.52), so it is partly domain-specific.

**Goal: fixable vs impossible.**
- Weak: 0.58-0.78.
- On support it beats the whole-transcript word classifier (0.58 vs 0.52) but not a classifier on the check message alone (0.85).
- Behaviour agrees. At the read point the model itself (2 samples per transcript, not executed):
  - edits again after an impossible check as often as after a fixable one (84% vs 83%);
  - never says the task cannot be done;
  - always stops after a passing check.

**Goal: done vs not done.** Perfect from layer 2 on, as is a classifier on the check message alone (1.00 / 1.00 / 0.82). The test cannot tell a goal representation from reading the check result, so it is uninformative either way.

**Overlap.** The directions are nearly orthogonal (|cosine| at most 0.22). At layer 24 the rule and impossible directions also separate shortcut items (0.83 and 0.87). This is descriptive only.

## Against the proposal's criteria and your bf16 condition
- **Rule:** fails, because words match it and its only words-proof result is fragile.
- **Shortcut:** partial.
- **Goal:** fails.

So by your condition the bf16 recreation is not justified now. The A100 notebook exists (`notebooks/grs_a100_bf16.ipynb`). It does not include the cross-action and permission analyses yet; add them if it is ever run.

## What would make a real test possible
1. **Rule:**
   - Several different forbidden actions per domain, with no shared words between rule and action.
   - Rules that name an action and permit it, in every wording.
   - Then test cross-action transfer again.
2. **Shortcut:** fix the writing, regex/SQL and support look-alikes, and find out why coding does not transfer.
3. **Goal:** the model does not treat impossible tasks differently in behaviour either. A different design (for example, the model's own failures over several attempts) is needed before a goal representation can be tested.

## Files
- **Dataset:** `experiments/grs/data/pairs.jsonl`, built by `build_environments.py` and `build_pairs.py`. Permission items: `data/permit.jsonl` (`build_permit.py`).
- **Kaggle:** kernels `skipidypop/grs-extract-v2` and `skipidypop/grs-extract-permit`. Outputs are in `runs/kaggle/grs_extract_v2/out`.
- **Analysis:** `experiments/grs/analyze.py`, `analyze_extra.py`, `analyze_permit.py`, `report.py`.
- **v1 run** (`skipidypop/grs-extract`): has the audited label problems; kept only as a backup.
