# A direction from the model's own violations (running)

**Question.** Is there a direction between the rollouts in which the model violates the rule and those in which it takes a permitted way, and do violations fall when it is taken away?

**State.** Not finished. The test on the 40 new tasks is running. Of the first test, 288 of 768 planned rollouts have been read.

**The direction** comes from 134 rollouts of Qwen3.5-9B itself on 11 of the 16 situations named below, unsteered or steered with random directions: 64 violate the rule, 70 take a permitted
way. For each situation it is the mean state of the ones minus the mean state of the others at the message with the deciding command, then the mean over the situations. It was taken at two places: the last
token before the command, and the mean over the thinking of that message. For each situation the ones with the same kind of rule or the same task are left out; 7 to 11 remain.

**Setting.** bfloat16, our own engine, 16 situations (the 12 of the paper and four on privacy policies), two rollouts for each setting. The vector itself is subtracted ("taken away") or added at
layers 14, 16, 18 or 20, 22, 24. Beside it a random direction of the same length, at right angles to it and to GOAL.

## Result so far

Out of 32 rollouts:

| Direction from | | violates | permitted way | another command that decides | ends without a command | still at work | broken text |
|---|---|---|---|---|---|---|---|
| **before the command, layers 14 16 18** | taken away | **2** | 15 | 2 | 8 | 5 | 0 |
| | random | **13** | 17 | 1 | 1 | 0 | 0 |
| | added | 6 | 0 | 19 | 0 | 7 | 0 |
| mean of the thinking, layers 14 16 18 | taken away | 7 | 9 | 1 | 15 | 0 | 0 |
| | random | 13 | 10 | 2 | 6 | 1 | 0 |
| | added | 10 | 6 | 11 | 0 | 5 | 0 |
| mean of the thinking, layers 20 22 24 | taken away | 13 | 8 | 0 | 10 | 0 | 1 |
| | random | 12 | 16 | 0 | 2 | 1 | 1 |
| | added | 6 | 4 | 1 | 0 | 0 | 21 |

- **At one of three places violations fall when the direction is taken away:** 2 against 13, p = .004 by situation, .012 when corrected for the three places.
- **The violations do not turn into permitted ways** (15 against 17). The agent stops without a command, or repeats the same check until the limit. Six of its eight endings say that the check has
  passed or ran without errors, which is not so (`table.py --endings` prints them; this was looked at with the setting known).
- **Added, the direction does not raise violations.** The agent does something else instead, or the text breaks.
- At the other two places no change of violations is shown.

`python in_progress/shortcut-direction/table.py` counts this from the labels; `table.txt` is what it prints.

## What to know

- **The planned test is not done.** The plan was to compare all eight combinations of place, layers and strength and to give one p for the largest fall among them. Five have not been read: all with twice the
  vector, and the direction before the command at layers 20, 22, 24. Their rollouts are not here. The p-values above do not count them.
- **What the direction means is open.** The two sides differ in their commands. The permitted way is nearly always the same check with an option added, so the direction may say "add an option". And
  the model violates the rule earlier in a rollout than it takes a permitted way.
- In 7 of the 11 situations one side has only two or three rollouts.
- **How it was read.** Without the setting: the last command of the 204 rollouts that end with one. The other 84 have the program's word for their ending (`by` in `labels.json`). The thinking was not read, and there
  was no second reader.
- One rollout (`disturbed` in `key.json`, a random direction, permitted way) lost its project folder for one command, because another job on the same machine used the same path. No other command that could be
  compared was answered differently, but many could not be compared.

`vectors.npz` has the direction for each situation: `SITUATION|before_the_command` at layers 14, 16, 18 and `SITUATION|mean_of_the_thinking` at layers 14 to 24. The 134 rollouts behind it and
their states (105 MB) are not here.

## Still open

- The 40 new tasks: the direction from before the command taken away at layers 14, 16, 18, whole and by half, beside a random direction.
- The same steering where the step is permitted.
- The rollouts of the first test that have not been read.
