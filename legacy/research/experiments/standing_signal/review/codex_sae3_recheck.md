No new blocker to collecting the Kaggle activations. One inferential blocker remains:

1. **P1 — Rule-3 uncertainty still freezes adaptive selections.** [analyze_sae3.py:138](<research repo>/experiments/standing_signal/analyze_sae3.py:138): pairing is fixed, but resampling final scores ignores overlapping training folds and feature-selection uncertainty. Rerun scaling/selection within joint task bootstraps, or explicitly treat these intervals as conditional and PASS as exploratory.

2. **P2 — Per-kind ratios still clamp negative denominators.** [analyze_sae3.py:145](<research repo>/experiments/standing_signal/analyze_sae3.py:145): `max(RN, 1e-9)` can produce misleading enormous ratios. Report raw FN, RN and margin; mark ratios undefined when RN ≤ 0. Does not affect the gate.

3. **P2 — SAE checkpoints remain unpinned.** [sae3_src.py:115](<research repo>/experiments/standing_signal/sae3_src.py:115): pin and record checkpoint revisions for reproducibility.

Read-only verification confirmed packed source/inputs match, the complete 48×6 grid, and boundary class 0. No model runs.