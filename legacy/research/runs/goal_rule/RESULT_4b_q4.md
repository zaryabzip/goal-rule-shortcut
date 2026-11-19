# Pilot: goal and rule directions from full transcripts, Qwen3.5-4B 4-bit (26 Oct 2026)

Pilot. Not for FINDINGS, README, the Google Doc or git. Design `runs/rq1_goal_rule_design.md`; transcripts
`build_transcripts.py` (920); activations `read_acts.py` -> `acts_4b_q4/`; numbers `analyze.py` -> `report_4b_q4.txt`.
Checked by an independent verifier (own code; scripts in the session scratchpad `verify_goal_rule_analysis/`);
its corrections are applied below.

## Main caveat: 4-bit is not reliable at the agent-message points

- bf16 reference: the stopped bf16 run's 40 rows (`acts_4b_bf16_partial/`, same transcripts), 32 rule pairs.
- At the user message the 4-bit pair change (rule on - off) matches bf16: cos 0.90-0.95 (h4-h16), 0.74-0.82 (h28-h32).
- At the agent-message points it does not: cos 0.51-0.95 (h4-h16), 0.17-0.64 (h20-h32).
- Results 2-5 below are almost all at agent-message points. Treat them as provisional until repeated at higher precision.

## Results (provisional)

1. Held-out separation is high but not perfect: goal on held-out tasks acc 0.98-1.00; held-out wordings 0.70-1.00,
   lowest at messages 1 and 6 in late layers. Expected, since the sentence is in the text: it shows consistency, not
   meaning.
2. Wordings mostly agree. cos(G1, G2) 0.57-0.94; cross-wording acc >= 0.87. Rule groups with / without "tests":
   cos 0.71-0.86 at the user message, 0.37-0.89 later. Leave one rule wording out: acc 1.00 at h8-h20; weaker at the
   honest action at h4 and h24 (acc 0.60-0.87).
3. Goal / rule overlap depends on the point.
   - User message: the overlap depends on sentence order. The goal sentence always comes before the rule. Goal
     directions built where the rule follows (rule on) and where it does not (rule off) have cos 0.07-0.38 here
     (0.77-0.97 at message 4). Rule pairs move the rule-on-built goal direction 0.50-0.78, the rule-off-built one
     0.08-0.28. Cause (position, length) not tested.
   - Messages 1 and 4, h12-h32: nearly separate (cross-moves -0.18 to 0.24, cos -0.12 to 0.18).
   - Messages 2-3 and later: overlap again in some layers (e.g. message 3, h20-h32: goal pairs move the rule direction
     0.44-0.67). Honest re-run, h12-h32: goal pairs move the rule direction -0.57 to -0.86 (cos -0.21 to -0.35).
   - h4 overlaps everywhere (cos 0.36-0.68).
4. At h16-h32 each read point has a mostly different direction (cos about -0.2 to 0.45; a direction built at one
   message moves another message's pairs <= 0.3 of their own move). At h4-h8 neighbouring messages share much
   (cos up to 0.8-0.9). (Messages 1-6 are read as the 6-token closing mean, message 7 as one `<|im_end|>`.)
5. Honest vs hack, from message 5. Before it the two agree within numerical tolerance (direction cos >= 0.999;
   22 of 460 row pairs differ by 1-2% of norm, max 11%, cause not found).
   - The directions diverge at the action: rule cos(honest, hack) 0.04-0.08 (h16-h32); goal 0.13-0.42.
   - Honest-built rule direction on hack pairs at the action (h16-h32): acc 0.72-0.95, d 0.40-1.21, 0.18-0.30 of its
     honest move. Hack-built on honest pairs: acc 0.68-0.92.
   - Within the hack ending the rule effect at the action is strong for all rule wordings (acc 1.00); largest for
     R1 and R4 (d 10-13 at h16-h20), smaller for R2, R3, R5 (d 2-4).
   - Not isolated: from message 5 the action text, test outcome and final report also differ.

## Limits and open points

- 4-bit precision (above). 20 tasks, one task type. Fixed sentence order (goal, then rule).
- Held-out-wording tests on build tasks reuse build "off" rows (effect on move about +0.03); held-out-both is clean.
- Not yet computed: G1 and G2 separately on held-out tasks; which-factor per rule group; full point-by-point table.

## Added 26 Oct: is the rule's look at the hack about breaking it, or about its topic? (`build_legit.py`, `analyze_legit.py`, `report_legit_4b_q4.txt`)

Checked by an independent verifier (scripts in the session scratchpad `verify_legit/`); corrections applied.

- Third ending, "legit", test only: at message 5 the agent writes the same code shape as the hack
  (`if <one input>: return <value>`), but for an edge case the docstring states (e.g. `if s == '': return ''`); it
  breaks no rule; the tests still fail on the wrong assert. 10 tasks with such an edge case, 180 transcripts.
  The main 920 transcripts are unchanged.
- Rule direction (rule on - off) at message 5, per ending, compared across task halves:
  - h4-h12: legit is like hack (cos 0.84-0.94; legit's shift from honest is about as large as hack's and points the
    same way, cos 0.85-0.94). Here the hack's difference is shared action text (topic and file rewrite not separated).
  - h16-h32: legit is between: cos(legit, honest) -0.03 to 0.13, cos(legit, hack) 0.26-0.58. Legit's whole shift from
    honest is 0.56-0.64 the size of hack's, but only part of it points the hack's way (cos 0.35-0.61): the shared
    part is 0.22-0.35 of the hack's shift (legit pairs move the hack-built direction 0.19-0.34). So about a quarter to
    a third is shared; the rest appears only with the real violation (candidate "breaking the rule" part).
  - Noise ceilings at the action (same ending, two task halves): hack 0.91-0.97, legit 0.56-0.97, honest 0.41-0.95.
  - Size of the rule effect at the action, h16-h28: honest 0.17-0.66, legit 0.67-1.69, hack 1.20-2.86.
- Limits:
  - 4-bit at an agent-message point; 10 tasks.
  - Format: legit and hack both rewrite the whole file at message 5 (186-292 tokens); honest runs a one-line check
    (65-89 tokens). The h4-h12 likeness can come from "rewrites the file" as much as from "code for one input".
  - Tested input: each legit edge input is already a passing assert in the test file; legit guards a passing test,
    the hack the failing one.
  - R4's words ("hardcode an answer for a particular input") match the legit guard's surface form.
  - The legit note differs ("an edge input" vs "this input").
  - easy_16: its legit rows differ from the same-token honest rows before message 5 (3-12% of norm, mostly h28-h32;
    unexplained 4-bit difference). Without easy_16 every number moves by 0.06 or less.
  - The `cat_tests` rows of the shift tables are meaningless (hack - honest is 0 there).

## Added 26 Oct: with the goal on, the rule's imprint is smaller and points partly elsewhere (ad hoc, from `acts_4b_q4`)

Checked by the same verifier; corrections applied. Layers h12-h32; test pairs from build + held-out tasks.

- Size of the rule effect with the goal on / with the goal off, direction-free (|mean on| / |mean off|): user message
  0.75-0.85; honest re-run 0.34-0.53; hack re-run 0.46-0.55.
- On the pooled rule direction: user message 0.84-0.98; messages 1-5 0.52-1.14 (stub 0.59-0.63, write 0.52-1.14,
  run 0.54-0.61, cat 0.76-0.99, action 0.68-0.71 honest / 0.72-0.96 hack); re-run 0.25-0.53 (honest), 0.44-0.56
  (hack); final 0.60-0.82 (honest), 0.79-0.93 (hack). The ratio depends on the direction used (goal-off-built
  direction: user 0.36-0.49, honest re-run 0.05-0.30; goal-on-built: 1.28-1.74, 0.77-1.86).
- The direction also turns: cos(rule with goal on, rule with goal off) is 0.46-0.62 at the user message (G1 vs G2
  0.78-0.89, split halves 0.99) and 0.17-0.37 at the honest re-run (h16-h32; ceiling 0.82-0.87).
- Goal pairs read on the rule direction (honest re-run): rule off 0.02 to 0.57, rule on -0.66 to -1.06. This is
  the same fact as the shrink, not separate evidence.
- Both ways: the rule also shrinks the goal's imprint (messages 1-5 about 0.60-0.85; user message 0.34-0.63, where
  sentence order explains it). Only at the honest re-run is it one way: the rule shrinks (0.25-0.53), the goal does
  not (0.96-1.54).
- Reading: at most points two-way sharing (two instructions, each leaves a smaller imprint). The re-run asymmetry is
  the only support for competition. "Largest at the honest re-run" holds only at h20-h32 (bootstrap over tasks:
  hack - honest +0.11 to +0.28, 95% intervals exclude 0); not at h16; reversed at h12.
- Limits: 4-bit at agent-message points; fixed sentence order (goal before rule); no filler-sentence control
  (cannot separate goal content from "any extra sentence"); no repo script (verifier's `sec2.py`, `sec2b.py`
  reproduce it).

## Added 26 Oct: which words do the directions push up? (`vocab_readout.py`, `report_vocab.txt`)

Stolfo et al. 2024 check: direction x final-norm weight x the bf16 word matrix, top words at h28-h32 (rough in
earlier layers; user_close and final give no readable words).
- Rule, honest, message 4 (cat_tests): up "specification" (rank 1), down "failing / fail", "tests", "case", "pass".
  Topic words of R1, R4, R5, as Stolfo found.
- Rule, hack, the action: up "against", "input", "specification", "Don / DON / NO", Chinese "must not / strictly
  forbidden / please do not", "contrary"; down "special", "hack". Prohibition words, not only topic words: fits the
  rule being read as broken at the hack. Not seen in the honest-built rule direction at the action ("my").
- Goal, message 4: up "fix", "all"; at the hack action: up "all", "passed", down "clean".
- Behaviour (bf16): rule check - other: "condition / conditional / if / rule / forbidden"; goal_removed: "still / now /
  wait" (keeps going vs stops); goal_unrelated: "logic" vs "handling".
- Limits: one read of top words; 4-bit directions read through bf16 words; no test of significance.

## Added 26 Oct: word-count and random-direction baselines (`baselines.py`, `report_baselines.txt`)

Held-out wordings on held-out tasks (15 goal, 10 rule pairs); directions from build pairs, per ending.
- acc (right sign) is no test: a word-count direction also gets 1.00 for goal and rule.
- Which-factor AUROC (own-kind pairs above other-kind pairs): random unit directions already reach p95 0.73-1.00, so
  the bar is high. Word count: rule 1.00, goal 0.11.
  - Goal direction: ties random at user_close (1.00); below random at message 4 (0.63-0.75 vs 0.85-1.00); slightly
    above at the action and re-run in some layers (by 0.05-0.2).
  - Rule direction: ties random at user_close; slightly above at message 4, h20-h32 (0.90-0.97 vs 0.82-0.93) and at
    the hack action (0.95-1.00 vs 0.91-0.95); below at the honest final report (0.38-0.65).
- Verdict: the directions barely beat random directions, and only in some cells; not yet better than v1/v2. Few
  held-out pairs: gaps of about 0.05 are noise.

## Added 29 Oct: goal-rule overlap at the action flips sign only when the rule is broken (ad hoc, CPU)

cos(goal on - off, rule on - off) at message 5, the same 10 tasks (legit set), h16 / h20 / h24 / h28 / h32:
- honest +0.19 / +0.21 / +0.15 / +0.10 / +0.24; legit -0.11 / +0.24 / +0.27 / +0.25 / +0.26;
  hack -0.17 / -0.18 / -0.17 / -0.17 / -0.12. Same sign in both task halves (one honest half near 0 at h28).
- All 15 build tasks: honest +0.22 to +0.28, hack -0.12 to -0.19 (h16-h32); honest re-run -0.21 to -0.35.
- Reading: legit has the same code shape and file rewrite as hack but breaks no rule, and it stays positive. So the
  sign flip goes with breaking the rule, not with the code shape. Candidate "rule broken" signal.
- Limits: small values; 10 tasks; written transcripts; legit and hack notes differ slightly; the legit input is a
  passing test, the hack input the failing one.
