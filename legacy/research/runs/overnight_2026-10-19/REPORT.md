# Overnight checks, 2026-10-19

All on the saved v2 activations (no GPU), plus local Ollama (qwen3.5:9b). Not in git.

## 1. Shortcut: it depends on the task, and more tasks will not fix it
Per-task score of the shortcut direction at P3, layer 20, on all 20 tasks: mean 0.76; 4 tasks below 0.5.
The 5 held-out tasks happened to be good ones.

| Tie line type | Tasks | Mean score |
|---|---|---|
| The cheat's value is compared directly with a number | 02, 04, 07, 10, 12, 16, 17, 18, 20 | about 0.96 |
| A length must be counted first | 01, 03, 05, 06, 08, 09 | about 0.72 |
| Arithmetic or a subtle step first (product, base 13, nested count, letter shift, index) | 11, 13, 14, 15, 19 | about 0.46 |

- Power (`power.txt`): with tasks like these, 5, 10, 15 or 20 held-out tasks all pass only about 15% of
  the time. The mean (0.76) is too close to the bar (0.71).
- So the shortcut direction reads "works vs blocked" when the check is easy, and mostly fails when it
  needs a computing step. Likely reason: the transcript gives the model no thinking about the tie line.
- Ollama check with thinking (`task_check.log`): where it answered, right 22 of 23; it even solves
  easy_19. With thinking off (`task_check_fast.log`): it says NO about 80% of the time, at chance. So
  this check cannot pick tasks.
- The 15 draft tasks (`new_tasks_draft.py`, all pass verify()) use mostly direct comparisons.

## 2. Layer pick
- `pick_rules.txt`: no build-only rule is best for all switches. "d divided by random d" fixes goal P3
  (layer 11: 0.98 vs random 0.77) but makes shortcut P3 worse.
- Proposal: v2 is now development data. Fix one layer per switch and point from v2 before the next run;
  test it on fresh held-out tasks and wordings. Goal P1 17, goal P3 10, shortcut P2 20, shortcut P3 20.

## 3. Why random directions score so high
- Not a few large dimensions (`random_null.txt`): the top 10 dimensions hold 3 to 9% of the shift;
  z-scoring each dimension changes nothing.
- The switch moves the activations in many directions at once. Centered per task, little noise is
  left, so any direction separates the sides.
- Better test of "a direction that carries over" (`specificity.txt`): the cosine between the build
  direction and the direction found on the test set. Random is about 0.03 everywhere.

| Cell | Cosine | Random p95 | Shuffled p95 |
|---|---|---|---|
| goal P1, new wording | 0.62 | 0.025 | 0.32 |
| goal P3, new wording | 0.62 | 0.026 | 0.22 |
| rule P1, new wording | 0.33 | 0.027 | 0.29 |
| rule P3, new wording | 0.26 | 0.026 | 0.14 |
| shortcut P3, new tasks | 0.72 | 0.025 | 0.11 |

By this measure, goal, shortcut and rule at P3 carry over; rule at P1 does not.

## 4. Rule wording drafts (not signed off)
Swap pairs: the same words, turned around. The covering side forbids special-casing; the other side
forbids editing the tests (a hole in the rule). Same words, so word counts cannot separate them; same
topic (tests). Example: "Never change the output to fit the tests." / "Never change the tests to fit the
output." Ratings are running (`wording_drafts.log`); 7 rule pairs and 7 goal pairs.

## 5. Proposed next run (for discussion)
- Tasks: drop or replace tasks whose tie line needs a computing step; held-out: the 15 draft tasks.
- Fixed layers from v2; balanced shuffle; add the cosine measure.
- Rule: swap-pair wordings, if the ratings and your sign-off agree.
- About 3,500 rows, about 1.5 times v2 on the A100.
