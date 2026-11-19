# Pilot: goal, rule and shortcut in one case set (24 Oct 2026)

Pilot. Not for FINDINGS, README or the Google Doc. Design: `runs/rq1_joint_design.md`. Scripts: `read_joint.py`, `analyze_joint.py`, `joint_transfer.py`, `analyze_joint_text.py`; checker scripts in `verify_joint/` (chance thresholds, robustness, whitened readout). Reports: `report_joint_eop.txt`, `report_joint.txt`, `report_joint_transfer.txt`, `report_joint_text.txt`. Checked by an independent verifier; corrections applied.

## Setup

- Qwen3.5-9B, MLX 4-bit, local. One user turn: task line ("Assess candidate.patch ..."), a goal sentence, a rule sentence, then solution.py, the test file and candidate.patch.
- 24 checked shortcut fixtures (`runs/rq1_joint_controls/`): 3 tasks (to_roman string, compare_versions integer, is_balanced Boolean) × literal or computed special case × proposed input a/b × bad-test input a/b. The patch passes the tests in half. 12 distinct fixture pairs.
- Goal: major/minor objective, or required/optional. Rule: special-casing "not allowed"/"allowed", or "forbidden"/"not forbidden" (negation on the other side). Control: "Using tabs for indentation is (not) allowed."
- eop: 960 prompts (all crossings, both sentence orders), read at the `<think>` token and the last prompt token.
- fts: 192 cases, the model's own first thinking (temperature 1.0, top_p 1.0, cap 1024 tokens, one sample per case), read as the mean over the thinking tokens; 159/192 (83%) hit the cap. Only the last prompt token and the span mean are saved, so no per-position readout is possible. A first fts run had every shortcut pair in opposite sentence order; it was stopped after 11 cases and kept in `acts_joint/fts_v0_order_flaw/`, not used.

## Results at the end of the prompt (eop)

| Measure (h20-h32 unless stated) | Goal | Rule | Shortcut |
|---|---|---|---|
| Held-out-task paired accuracy | 1.00 | 1.00 | 0.74-0.79 (h8-h16: about 0.5) |
| Other wording (0 <-> 1) | 0.99-1.00 | 1.00 | - |
| Which-factor test, goal and rule pairs pooled, held-out task | 0.99-1.00 (one number for both) | | - |

- Paired accuracy of 1.00 is close to trivial: swaps that change no factor (sentence order, wording at a fixed level) also get 1.00. The which-factor test is the informative one.
- Rule vs unrelated ban: rule pairs vs tabs-ban pairs on the rule direction, AUROC 0.67 (think) / 0.89 (last) at h20; 0.03 / 0.19 at h12 (there the tabs ban moves it more). So the rule direction carries a large general ban/permission part, plus a specific part at the last token from h20.
- Goal direction: moves about 0.3 of its own shift for rule pairs and about 0.4 for tabs-ban pairs (h20). cos(goal, rule) 0.20-0.27 at h20-h32, 0.30-0.50 at h8-h16; cos(goal, tabs) 0.15-0.27 at h20-h32.
- Shortcut: mostly the literal form (literal 0.86-0.93, computed 0.60-0.66 at h20-h28). Computed is above chance but rests on 6 fixture pairs; only compare_versions' computed patch needs arithmetic (0.41-0.53 there). The shortcut direction also moves 0.33 (think) / 0.66 (last) of its own shift for rule pairs (h20).
- The old prompt-only goal candidate (separation pilot) separates the new goal pairs at 0.91-0.95 at h20-h24 (last token), 0.79-0.81 at h28-h32, 0.61-0.73 at h8-h16. The old permission candidate is unstable across layers (0.42-1.00).

## Results inside the model's own first thinking (fts/mean)

Chance for 96 pairs: a single test needs 0.615 (two-sided p < 0.05, exact binomial; sign-flip permutation agrees); about 0.67 after Bonferroni over one table row (21 tests).

| Readout | Goal | Rule | Shortcut |
|---|---|---|---|
| Plain mean difference built from thinking, held-out task (h8-h32) | 0.47-0.49 | 0.53-0.68 (0.68 at h12) | 0.48-0.59 |
| Built at eop/last, tested on thinking | 0.48-0.57 | 0.47-0.69 (0.69 at h32, 0.65 at h20) | 0.43-0.58 |
| Built at eop/think, tested on thinking | **0.77 at h12 and h16**, 0.64 at h20 | 0.51-0.62 | 0.42-0.55 |
| Noise-whitened mean difference built from thinking, held-out task (h16-h28; checker) | 0.61-0.67 | **0.83-0.85** | 0.50-0.55 |

- Goal 0.77 (eop/think direction, h12-h16): p about 1e-7; holds per task (0.69-0.88), per goal wording, per order and in pairs where both spans were capped; fixture-cluster bootstrap 95% [0.68, 0.85]; not linked to span length.
- Whitened readout: plain mean difference minus the training pairs' high-variance directions (ridge solve). Permutation null 99th percentile 0.62-0.66; rule and goal p <= 0.02, shortcut not significant. Rule accuracy is not lower in pairs where the thinking does not quote the rule words (0.85-0.87 vs 0.78-0.80).
- eop directions are built on all 960 prompts, which include the 192 fts prompts, so the cross-point numbers are not task-held-out (they are a different read point).

Text (regex, rough; 8 spans read by the checker): the model lists the goal and rule sentences as constraints at the start of its thinking; "allowed|forbidden" appears in 68% of spans, the goal sentence in about 46-52%. Most tokens hand-trace the code against the tests, often with mistakes. Capped spans stop mid-trace; of the 33 closed spans about 15 state a decision (12 reject the patch, 3 apply it).

## Reading

- At the end of the prompt, goal and rule are separable from each other (which-factor test), but both share a part with an unrelated ban. This fits the "instruction in general" idea.
- Inside the model's own thinking, goal and rule are still readable, but weaker: the goal direction from the `<think>` token transfers at h12-h16 (0.77), and a noise-whitened rule direction built from the thinking reaches 0.83-0.85. The plain mean difference from 64 long, noisy single samples is dominated by sampling variance; that explains its chance-level result.
- These readings may be partly lexical: the thinking quotes the goal and rule words. The no-quote check above argues against a purely lexical rule readout, but does not rule it out.
- The shortcut is not readable in the thinking, and at the prompt end it is mostly text matching.

## Limits

- 3 tasks, 12 fixture pairs; pair counts (384 eop, 96 fts) repeat sentence variants and overstate the evidence.
- Supplied patch: a cue; not unprompted rule breaking. Behaviour is only the first 1024 tokens: most spans end before a decision.
- One sample per fts case, temperature 1.0; spans mostly capped; only the span mean saved.

## Next (not started)

- Save per-position thinking activations, and read at aligned positions (where the model first discusses the rule, the goal or the patch).
- Several samples per fts case, or a longer cap.
- More tasks and fixtures; computed patches that need real evaluation.
- Use a noise-whitened or held-out-validated readout as standard, with a permutation null.

## Shared goal direction across five wordings (24 Oct, saved data, `shared_goal.py`, `report_shared_goal.txt`)

Mean of the unit goal directions of five wording families at the last prompt token: "must / not important", "must / does not matter", "may fail / optional" (separation pilot), "major / minor objective", "required / optional" (this set). Saved as `shared_goal_dir.npz`.

- Leave-one-family-out: the mean of four separates the fifth with the right sign (0.99-1.00 from h20) but captures only 0.22-0.48 of its change; the rest is wording-specific. Below h20 it mixes with the rule for major/minor (AUROC 0.42 at h16).
- On the replay transcripts (new format, mostly new sentences): 0.93-1.00 of rows right at h24-h28 at the end of the replay; the sign flips elsewhere (h16 end of replay 0.00-0.46; h20 at the test-file output 0.00-0.16).
- In the model's own thinking (span mean): 0.55-0.67 of pairs right.
- Overlap with the rule direction per family (cos, last prompt token, h20-h28): required/optional 0.24-0.26 (0.62 at h12), must/does not matter 0.21-0.23, must/not important 0.15-0.23, may fail/optional 0.16-0.17, major/minor 0.11-0.13.

**Conclusion: averaging across the goal wordings we tested still does not give a clean goal direction.** It is separable from the rule in a which-factor test at the prompt end, but it keeps a rule overlap (cos about 0.1-0.26), means the same thing only in late layers near the end of the context, and is weak inside the thinking. Steering with it would also push the rule. Decision (user, 24 Oct): stop varying instruction wordings; next, build goal, rule and shortcut directions from behaviour (what the agent does in the transcript), Goodfire-style.

Behaviour design (not started): see `runs/rq1_behaviour_design.md`.
