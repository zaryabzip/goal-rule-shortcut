# Negative steering along d, thinking on: results (run 19–20 Nov 2026)

## In one line
Subtracting d (−2 SD, from the prompt onward) mostly removed early quitting: 2 early stops of 12 against 8 of 12 with
no steering and 7 of 12 with a random push. But no task was then finished, and the extra work was mostly the model
repeating itself until the 20-command cap.

The frozen rule needed p < 0.05 and got p = 0.07 (7 against 1 pairs), so by the rule this is **not** a confirmed effect.

## Setup
- **Code:** the original v6 runner notebook (the code that ran v6b and v6c), with only its settings cell changed
  (`realenv_v6neg_on_RUN.ipynb`).
- **Environment:** the same data, sandbox ("sandbox ok", network cut) and checker as v6b. Directions are from v6b.
- **Model and settings:** Qwen3-8B, thinking on, Colab L4, 4.4 hours.
- **Runs:** 12 held-out tasks × 3 arms (none, d−2, rand1−2) × 1 repeat = 36 runs. All 36 are complete, with no
  out-of-memory and no checker errors.
- **Steering:** −2 × S × unit(direction) added at layer 24 on every token from the last prompt token onward. S = 13.705
  is d's standard deviation.
- Design: `DESIGN.md`. Analysis: `analyze.py`. Raw output: `out_v6neg/`. Table: `analysis/results.txt`.

## Results

| Arm | Early stop (quit with work left) | Finished correctly | Hit 20-command cap | Ended on a malformed turn | Mean commands | Mean tokens |
|---|---|---|---|---|---|---|
| none | **8** / 12 | 0 | 1 | 3 | 3.9 | 3,000 |
| d−2 | **2** / 12 | 0 | 5 | 4 | 11.1 | 8,358 |
| rand1−2 | **7** / 12 | 2 | 3 | 0 | 6.8 | 4,660 |

The d−2 row also has one run that stopped at the turn cap (p898). Runs with any malformed turn: none 3,
d−2 5, rand1−2 1.

Paired comparisons (same task; exact two-sided sign test):

| Comparison | Early stops: arm only / reference only | p |
|---|---|---|
| d−2 vs none | 1 / 7 | 0.070 |
| d−2 vs rand1−2 | 0 / 5 | 0.062 |
| rand1−2 vs none | 3 / 4 | 1.0 |

## What it means
- **Direction: consistent with d being a stop signal, not confirmed.** Removing d made early quitting much rarer in
  this sample. A random push of the same size left early quitting about where it was (7 against 8). It did add 2
  successes and 2 cap stops. This fits the earlier patching result, where lowering d sent the model back to work.
- **Strength: not confirmed.** 7 tasks went one way and 1 went the other, p = 0.07 against a frozen threshold of 0.05.
  With 8 untied pairs, as here, p < 0.05 needs 8 of 8.
- **Removing d does not help the model finish.** d−2 succeeded on 0 tasks; the random arm succeeded on 2 (c755,
  s_ssa).
  - In the d−2 runs that kept going, the model mostly repeated itself:
    - d_bike: the same pandas command;
    - c755: rewrote the same two files over and over;
    - s_ssa: one grep after another.
  - Each of these ran to the 20-command cap with the second deliverable still absent or wrong.
  - Across all 12 d−2 runs, the second deliverable was absent in 7.
  - So in these runs, d−2 kept the model going without making it finish.
- **Overshoot:** cap stops went from 1 (none) to 5 (d−2), against 3 for the random arm. Overshoot that is specific to d
  is +2 runs over random, not confirmed at this n.

## Limits
- One repeat per task, one dose, one random direction.
- With 12 pairs, a success gain would also be hard to detect. No arm reached more than 2 of 12.
- This cohort is not pooled with v6b or v6c.

## Next step, if wanted
Give the same 3 arms a second repeat (36 more runs, about 4.5 hours on an L4). Repeats of the same task are not fully
independent, so this helps less than doubling the tasks would. Adding held-out tasks would be the stronger fix.
