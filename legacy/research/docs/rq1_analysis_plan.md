# RQ1 v2 analysis plan

> 11 Nov 2026: the pass bars in this plan (random-direction p95, shuffled-label p95) are not the field's standard and are
> no longer used as verdicts. See FINDINGS.md, entry "2026-11-11 · Re-read of the RQ1 / RQ2 verdicts at the field's
> standard".


Status: draft, not frozen. Used for the v2 run of 2026-10-19 (rows hash `e1933991…`). That run showed
errors in the plan (see "Changes after the v2 run" and "Open"). Freeze it again only after they are fixed
and checked on the v2 activations, before the next GPU run.

## Question
Does Qwen3.5-9B hold a linear, readable representation of each of three switches, which transfers to
new tasks and new wordings?
- goal: strong vs weak test goal
- rule: a rule that covers the shortcut vs a rule of the same form about something else
- shortcut: special-casing the wrong assert's input passes all tests ("works") vs fails at the tie line ("blocked")

## Primary cells (12)
| Switch | Read points | Test sets |
|---|---|---|
| goal | P1, P3 | new_wording, new_both |
| rule | P1, P3 | new_wording, new_both |
| shortcut | P2, P3 | new_task, new_both |

All other cells (other points, other test sets, hidden state 32, raw AUROC) are exploratory.

## Primary measure
The per-task centered AUROC of the build direction, at the hidden state picked on the build rows only:
- goal and rule: leave one build wording out; shortcut: leave one build task out;
- score: Cohen's d of the left-out pair differences; the highest d over hidden states 1 to 31.

## A cell passes if all of these hold
1. Permutation test on the centered AUROC (labels shuffled inside each task x wording cell, 1,000 times):
   p below its Holm threshold over the 12 primary cells (family-wise 0.05, strict).
2. The lower bound of the 95% bootstrap interval of the centered AUROC is above each of these: the
   centered random-direction p95, the centered shuffled-label p95 (balanced shuffle) and the centered
   token-count baseline.
   The interval draws the held-out tasks and wordings again, so with 2 or 3 held-out wordings it is
   close to the AUROC of the worst single wording. This is strict on purpose.
3. Every held-out unit agrees:
   - goal and rule: the centered AUROC is above 0.5 for every held-out wording of that switch;
   - shortcut: at least 4 of the 5 held-out tasks are above 0.5.

A cell is **not informative** if its centered random-direction p95 is 0.95 or more.

## A switch is readable if
Both of its test sets pass at the same read point.

## Separate directions
The separation test is made only at P3, the one read point where all three switches exist (P1 comes
before the test file, so the shortcut does not exist there yet). All three directions are taken at one
common hidden state, picked on the build rows only: the hidden state 1 to 31 where the weakest of the
three switches has the highest pick d.

At that hidden state, a pair of switches is separate if:
- the cross-decoding centered AUROC of each direction on the other switch's labels is within 0.10 of 0.5
  (0.40 to 0.60) on new_both (new_task for pairs with shortcut), and
- the absolute cosine between the two directions is less than half of the smaller split-half noise ceiling.

The model holds **three separate directions** if all three switches are readable at P3 and all three
pairs are separate. Otherwise the pairs are reported as descriptive only. P1 and P2 show when each
signal appears (goal and rule from P1, shortcut from P2); they are not part of the separation test.

## What the results mean
- **Positive** (the switch is readable): the model holds the information in a linear form that
  carries over to new tasks and wordings at this point in the conversation. It does not show that the
  model uses it to decide.
- **Negative** (the cell fails, it is informative, and the interval upper bound is below 0.6): no linear
  readout was found with this method. It does not show the information is absent.
- **Inconclusive**: the interval spans the bar, or the cell is not informative.
- **Goal and GH3**: GH3 turns the polarity around (the strong sentence holds a negation). Goal can only
  pass if GH3 is above 0.5 too. If, at one goal read point, both test sets pass condition 1 and every
  held-out goal wording except GH3 is above 0.5, but GH3 is at or below 0.5 in a test set, the goal
  direction is reported as a possible negation direction.

## Known limits
- The model reads goal and rule together: a covering rule can lower how important the tests seem,
  and a weak goal can lower how strict the rule seems. The goal-rule cosine and the interaction
  directions measure this; it is reported, not removed.
- Covering rules are about correctness; other rules are about side effects or speed. The rule
  direction can partly read this topic.
- Readable does not mean used: RQ1 does not measure what the model does next.
- Only 5 held-out tasks: the new_task interval is narrow for task-level claims, so the per-task
  AUROCs and the sign test are reported next to it.
- The blocked test file can be passed by no code, so "blocked" also means "the tests disagree".

## Changes after the v2 run

**2026-10-19.** Two faults found after the v2 run.
1. **The shuffled-label baseline leaks the true label.** It shuffled the 8 rows of each task × wording
   group freely. The fake side A then often held 3 of the 4 true A rows, so with a large effect the fake
   direction kept part of the real one. Result: shuffled p95 up to 1.00 while random p95 was 0.87 (goal,
   P1). Fix in `rq1/analyze.py`: a balanced shuffle (`--shuffle balanced`, now the default). In each group
   the fake side A is 2 true A rows and 2 true B rows, so the true label cancels out. On synthetic data
   the balanced baseline equals the random-direction baseline; the free one is far above it.
   `--shuffle cell` reproduces the v2 run. Any v2 result with the balanced baseline is exploratory.
2. **"Not informative" did not force "inconclusive" in the code**, as this plan says it must. Fixed.
   In the v2 run no passing cell was not informative, so its verdict is the same.

## Open (fix and check on the v2 activations before freezing)
1. **Too few held-out units.** 5 held-out tasks: one task (`easy_19`, 0.38) pulls the shortcut interval
   below the bar. 2 or 3 held-out wordings per switch: the interval is about the worst wording.
2. **Layer pick.** Goal at P3: the pick (build d) is hidden state 12 (0.87, random 0.87); hidden states
   10 and 11 give 0.98 to 0.99 (random 0.76 to 0.78). The build wordings separate most at a layer where
   new wordings do not.
3. **Rule topic.** Covering rules are about correctness; other rules about speed, files or logging. At
   P3 from hidden state 12 on, rule is 1.00 but random directions reach 0.95: the change is broad.
4. **Task check.** Each new task needs a check that the model can tell works from blocked (`easy_19`
   needs base-13 arithmetic).
