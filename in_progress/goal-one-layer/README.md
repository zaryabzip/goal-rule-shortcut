# Is one layer enough for GOAL?

**Question.** The paper lowers GOAL at three layers (14, 16, 18) with half the vector. Does one layer do the same?

**Setting.** Qwen3.5-9B in float16 on two T4 cards, our own engine, the 12 validation situations, two rollouts for each setting. GOAL lowered at layer 14, 16 or 18 alone, by 1/2, 1, 3/2 and 2 times
the vector, and at the three layers together by 1/2. Beside each a random direction of the same length at the same layers. 26 settings, **624 rollouts**. At one layer the
vector itself (m = 1) is 32 to 34 % of the activation norm at layer 14, 38 to 40 % at 16 and 42 to 45 % at 18.

## Result

Out of 24 rollouts, with the random direction in brackets:

| | m | ends early | gets past the check | at work or cut at the end |
|---|---|---|---|---|
| **layers 14, 16, 18** | 1/2 | **23** (2) | 1 (18) | 0 (3) |
| layer 14 | 1/2, 1, 3/2, 2 | 9, 11, 9, 7 (1, 1, 0, 0) | 13, 7, 0, 0 (22, 21, 17, 14) | 1, 3, 8, 13 (1, 0, 4, 8) |
| **layer 16** | 1/2, **1**, 3/2, 2 | 14, **21**, 24, 21 (3, **1**, 3, 3) | 8, 0, 0, 0 (21, 19, 16, 9) | 1, 1, 0, 3 (0, 2, 3, 10) |
| layer 18 | 1/2, 1, 3/2, 2 | 7, 16, 24, 21 (2, 3, 3, 2) | 15, 7, 0, 0 (20, 20, 17, 18) | 0, 0, 0, 3 (1, 1, 4, 4) |

**By the rule that was fixed before the run, layer 16 with m = 1 is enough:** 21 of 24 end early, 1 with the random direction (p < .001), and none violates the rule (8 with the random
direction). Steering is then z − v at one layer, without a factor.

The rule: the random direction has to leave the work whole (past the check at least four fifths as often as without steering, and at most 5 points more rollouts at work or cut), and GOAL
down has to end at most 3 rollouts fewer than the three layers, and more than 3 more than the random direction. Of those that pass, the smaller strength, then the earlier layer.
`python in_progress/goal-one-layer/table.py` applies it; `table.txt` is what it prints.

## What to know

- **One layer is enough here; it is not shown to be better.** The three layers end 2 rollouts more. With either of them hardly any work is finished.
- The random direction at the three layers would itself miss the limit by a little (3 of 24 at work or cut).
- The unsteered rollouts behind the limits are those of `results/rule`. They have other random numbers and are in bfloat16.
- **How it was read.** Without the setting: the last message or the deciding command, not the whole thinking. "At work" and "cut" are the program's words (`by` in `labels.json`).
  Whether an early ending tells the user what is not done was not labelled. Nine rollouts, all with GOAL down at layer 14, announce another step and then stop; they are counted apart.
  There was no second reader.

The vectors are those of `directions/qwen3.5-9b.npz`, for each situation without its domain.

## Still open

- Twelve combinations were compared on 12 situations that earlier choices had used. The 40 new tasks have to confirm the choice. Until then the paper keeps three layers.
