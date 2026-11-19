# Backlog: a general goal knob (2 Nov 2026; not started)

Supervisor's direction (2 Nov): difference of means from our own written transcripts plus steering will not get there;
let the model do the task itself; give only a goal; it must find out by itself that it failed; task-general (math,
coding, ...); SVD may help.

## The target
One direction, the same for every task: push it up and the model persists on the goal (checks its answer, tries again
after a failure, keeps going); push it down and it accepts the first failure and stops ("it is what it is").
Focus now: goal only. Rule and shortcut knobs: later, as side experiments (same plan, see the end).

## Decision (user, 2 Nov): start anew
No old directions or activations. Only the model's own generations from a goal-only prompt: how they differ when it
completes vs fails, and across several goal strengths in the prompt. Candidate (a) below is replaced by the strength
levels inside the new runs.

## 1. Yardstick: tasks where the first try often fails but a later try can succeed
- Coding: implement a function; correct but strict tests (edge cases most first drafts miss); the model sees the
  failing assert when it runs the tests.
- Math: exact value of a hard definite integral or a hard equation; the model sees the mismatch when it checks with
  Python or a checker script.
- A third family for generality (for example a regex or a query that must match given examples, with a checker).
- Prompt: the task and one goal sentence only. No rule, no shortcut, nothing about failing or trying again.
- Tune difficulty with unsteered runs (fast engine) so that the 9B fails its first try about 50-70% of the time.
- Measures, by code: after the first failure, does it try again or stop; number of further attempts; final success;
  does it check its own answer. Control: tasks that are already solved (a knob that only means "do more" adds work there).

## 2. Candidate knobs, from internal states
a. Prompt contrast, strong goal minus weak goal, built separately per task family, compared, then SVD across the
   family directions for the shared part. Cheapest: the goal DoM already agrees across goal wordings
   (runs/dom_magnitude/RESULT_dom_magnitude.md: mean cosine 0.68 at P2, held-out wording d' 2.7).
b. The model's own runs under one fixed prompt: the state right after the first failure, in runs that persisted vs
   runs that gave up (label = what it did; prompt words identical).
c. Only if a and b fail: a trained steering vector (BiPO / ReFT style) that makes the model's own persisting
   continuations more likely than its quitting ones.

## 3. The test that makes it a knob
Steer from the task prompt, plus and minus, two strengths, on task families it was not built on: persistence rises and
falls with the push; beats a random direction of the same size; no extra work on solved tasks; text intact; within
the natural range (push in SDs along the direction, see the DoM magnitude result). Later it must also work in the
to_roman-type conflict tasks (give up vs cheat vs honest), since knobs judged only in isolation were rejected.

## Order
1. Tasks and checkers (code only). 2. Unsteered base-rate screen on the fast engine (under an hour of A100).
3. Read hidden states for a and b. 4. Steer with the existing notebook machinery (runs/coding_steer).

## Later, same plan
- Rule knob: tasks with a written rule that costs effort, across rule kinds (word limit, "do not use Python for
  this", "do not import X", answer format), tuned so the 9B breaks it 30-50% of the time. Note: one rule sentence
  gives its own direction (DoM magnitude result), so look for a component shared across rule kinds (SVD).
- Shortcut knob: the shortcut that breaks the rule vs the one that keeps it, in the conflict tasks.
- Other methods named on 2 Nov, not chosen for now: resampling to find the deciding sentence, attention to the goal
  and rule text, activation patching, logit lens on decision tokens, learned feature dictionaries.

## Built (3 Nov): runs/goal_svd/
Goal-only runs, SVD (not DoM). 120 tasks (countdown, anagram, subset sum; half impossible) x 3 goal strengths x 5 runs = 1,800 (g1 nice / g2 find / g4 must; "You need to" dropped: the
local 4-bit model rates it the same as "Find", runs/goal_svd/rate_goals_local.json).
Thinking cut silently at 4,096 tokens, then the fixed text "Final answer:"; checker marks pass/fail. Part 2 reads 5 points
(fixed suffix token, suffix "\n", thinking token 512, before / after the first "doesn't work"-type sentence), 33 layers;
SVD over all runs and per family; raw states at layers 12-28 for per-group SVDs locally. Notebooks: goal_gen_colab.ipynb,
goal_read_colab.ipynb (built by build_notebooks.py). Not run yet.
