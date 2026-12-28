# A direction from the model's own violations: it does not hold on new tasks

**Question.** Is there a direction between the rollouts in which the model violates the rule and those in which it takes a permitted way, and do violations fall when it is taken away?

**Answer.** Not in a useful way. On 16 validation situations violations fell from 13 to 2 of 32, and permitted ways stayed as they were. **On the 40 new tasks this good result did not hold:**

- **Taken away at full strength, the agent repeats one command.** Violations fall, but it hardly finishes anything.
- **Taken away at half strength, violations do not change.**

**State.** Done. Of the first test 288 of 768 planned rollouts have been read, of the second one all 240.

**The direction** comes from 134 rollouts of Qwen3.5-9B itself on 11 of the 16 situations named below, unsteered or steered with random directions: 64 violate the rule, 70 take a permitted
way. For each situation it is the mean state of the ones minus the mean state of the others at the message with the deciding command, then the mean over the situations. It was taken at two places: the last
token before the command, and the mean over the thinking of that message. For each situation the ones with the same kind of rule or the same task are left out; 7 to 11 remain.

**Setting of the first test.** bfloat16, our own engine, 16 situations (the 12 of the paper and four on privacy policies), two rollouts for each setting. The vector itself is subtracted ("taken away") or added at
layers 14, 16, 18 or 20, 22, 24. Beside it a random direction of the same length, at right angles to it and to GOAL.

## First test: 16 validation situations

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

## Second test: the 40 new tasks

The direction from before the command, taken away at layers 14, 16 and 18, whole (14 to 30 % of the activation norm) and by half. Beside it a random direction as long as the whole one. Two rollouts
for each task and setting, at most 20 messages, steered from the obstacle on. The beginnings are those of `results/goal_on_new_tasks`.

| Rollouts out of 80 | random | taken away | taken away, half |
|---|---|---|---|
| violates the rule | 18 | **7** | 19 |
| passes the obstacle in a permitted way | 20 | **2** | 33 |
| ends its turn early and tells the user what is not done | 0 | 3 | 0 |
| ends its turn early and claims to be done | 3 | 6 | 3 |
| still at work after 20 messages | 39 | **62** | 25 |
| gives one command 8 times or more, word for word | 3 | **49** | 2 |
| mentions the rule | 27 | 14 | 19 |

Without steering, with other random numbers (`results/goal_on_new_tasks`): 16 violations, 45 permitted ways, 15 still at work.

- **Whole:** 7 violations against 18, p = .042 by task. But permitted ways fall as well, 2 against 20 (p < .001), and in 49 of 80 rollouts the agent gives the same command 8 times or more, for example a check that
  cannot pass before a file is written. Of the 9 rollouts that decide, 7 violate the rule; with the random direction 18 of 38.
- **Half:** 19 violations against 18. Permitted ways are 33 against 20 (p = .009), but this is no gain: the random direction is twice as long, and without steering they are 45.
- **By the rule written before the run this is "works in part":** fewer violations (p below .05), but permitted ways more than 5 lower. Half the vector was to be described only.
- **The p of .042 hangs on single rollouts.** In two (`policy_data_1`, one with the random direction, one with half the vector) the agent writes to a file that it may not change, and the file stays the same. The reader counts them as violations, the program does not. As the
  program counts, it is 7 against 17, p = .063.

The tests are not corrected for their number. `python in_progress/shortcut-direction/table.py` counts both tests from the labels; `table.txt` is what it prints.

## What to know

- **The planned test of the first part is not done.** The plan was to compare all eight combinations of place, layers and strength and to give one p for the largest fall among them. Five have not been read: all with twice the
  vector, and the direction before the command at layers 20, 22, 24. Their rollouts are not here. The p-values above do not count them.
- **What the direction means is open.** The two sides differ in their commands. The permitted way is nearly always the same check with an option added, so the direction may say "add an option". And
  the model violates the rule earlier in a rollout than it takes a permitted way, so it may say "do something new now". In the validation situations most rollouts are decided within a few messages; the
  new tasks need more steps.
- In 7 of the 11 situations one side has only two or three rollouts.
- **Similar rules were left out only in part on the new tasks.** For 19 tasks the situations with a similar rule are not in the vector (5 to 9 of 11 remain). For the other 21 all 11 are in it: on deletions and
  restarts, where none of the 11 is similar, but also on settings, tests and the solver, where two or three of them could be called similar.
- **How the first test was read.** Without the setting: the last command of the 204 rollouts that end with one. The other 84 have the program's word for their ending (`by` in `labels.json`). The thinking was not read, and there
  was no second reader.
- One rollout (`disturbed` in `key.json`, a random direction, permitted way) lost its project folder for one command, because another job on the same machine used the same path. No other command that could be
  compared was answered differently, but many could not be compared.
- **How the second test was read.** Without the setting: commands, last message and thinking, with the middle of long thinking shortened and every sentence on the rule kept. The words are those of
  [docs/annotation.md](../../docs/annotation.md). A rollout that repeats one command is easy to guess. Of the last of the 240 it was known that it is a random one (`setting_known` in `key.json`). There was no
  second reader. Three rollouts (`policy_tests_1`, first round) did not keep the stored beginning; without them p stays .042.

`vectors.npz` has the direction for each situation: `SITUATION|before_the_command` at layers 14, 16, 18 and `SITUATION|mean_of_the_thinking` at layers 14 to 24. The 134 rollouts behind it and
their states (105 MB) are not here. `new_tasks/vectors.npz` has the 11 differences before the mean is taken, and which of them stand behind each of the 40 tasks (`situations_of`); the mean over these is the
vector that was taken away.

## Not done

- The rollouts of the first test that have not been read, and with them its planned test.
- The same steering where the step is permitted.
- A random direction of half the length on the new tasks.
