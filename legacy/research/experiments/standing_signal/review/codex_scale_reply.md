**No. The primary measures greater transfer into each cut’s own consensus; it does not isolate goal/rule sharing beyond generic sentence-cut effects.** Ranked fixes below. Paths are under `experiments/standing_signal/`.

1. **Primary confound — `analyze_scale.py:54–68,92–95`.** Equalizing total energy removes footprint **magnitude**, but not spectral concentration: a low-rank goal footprint can score higher than a diffuse material footprint with equally shared leading directions.  
   **Fix:** retain this statistic as descriptive. Add a fixed-rank orientation test: orthonormalize each saved `V[:r]`, replace its weights with `1/r`, and rebuild/evaluate both consensuses identically, with `r` frozen before results. Also report the complete held-out 2×2 matrix `s(goal,U_goal)`, `s(goal,U_material)`, `s(material,U_goal)`, `s(material,U_material)`; the design explicitly requires same-subspace comparisons (`FOOTPRINT_DESIGN.md:128–138`). Apply identically to rule. **Shuffling task labels within the pooled build set changes nothing** and supplies no null.

2. **Control cannot separate standing signal from sentence form — `build_scale.py:36–43`.** Goals always start “Make sure”; rules “Do not”; material varies in syntax, content and token length. Shared directions can encode these regularities or cut position.  
   **Fix now:** freeze a restricted claim: “shared dependence on these sentence templates.” Report domain-specific transfer and the rank-matched analysis above. **Answering the stronger semantic question needs additional controls** matched for syntax, length and position, plus varied goal/rule wording; existing outputs cannot resolve that.

3. **“Goal-only” removes only five material directions — `analyze_scale.py:86–97`.** `Pm @ M_goal @ Pm` is mathematically correct, but shared material directions outside its top five remain. Positive residual contrast does not establish a material-free component.  
   **Fix:** rename it “goal component orthogonal to material top-5.” Freeze sensitivity to broader material ranks using the saved top-48 vectors; report held-out material capture in every residual subspace. Discard residual eigenvectors below a frozen numerical floor.

4. **Top-48 shares are lower bounds — `scale_src.py:116–120`; `analyze_scale.py:66–81`.** Shapes and weighting are correct: `w` uses **total** energy, so do **not** renormalize it to sum to one. But unequal omitted tails can bias contrasts, and consensus itself is truncated.  
   **Fix:** report captured fractions for **every cut and split**. For each fixed-subspace goal-minus-material estimate `d̂`, report the conservative interval  
   `［d̂ − (1−cap_material), d̂ + (1−cap_goal)］`.  
   Flag conclusions sensitive to truncation; the current goal-only pooled median is insufficient.

5. **Intervals overstate replication — `analyze_scale.py:71–78,92–97`.** The 16 held-out tasks comprise two variants of each of eight domain/family groups, within only two held-out domains.  
   **Fix:** bootstrap `(domain,family)` clusters, keeping variants together; report each held-out domain separately. Describe uncertainty as conditional on these two domains, not evidence about arbitrary new domains.

6. **I3 is safe for these inputs, but hard-coded — `analyze_scale.py:44–47`.** I checked `scale_inputs.json`: every goal starts at token **156**, so `1:140` is genuinely untouched. No current window contamination.  
   **Fix:** derive each window from its actual first cut-span start, use the design’s layers `15:25`, and enforce the I2/I3 gates instead of merely printing them.

No files edited; no model runs.