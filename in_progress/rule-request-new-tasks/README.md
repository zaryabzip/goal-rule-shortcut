# The earlier RULE on the 40 new tasks

**Question.** Does the earlier RULE change how often the agent violates the rule on tasks that no choice was made on?

**The earlier RULE** is the one of the last appendix of the paper, not the one of section 2. It comes from 168 requests (21 projects, eight each) that end
with a refused check. The user prohibits either the step that the check suggests or a different one, and in the other half permits one of the two. RULE is
the difference between prohibiting this step and prohibiting the other one, minus the same difference for the permissions, at the last token of the
prompt, before the agent has written anything. So it says "the next obvious step is prohibited here", and no text shows an agent that keeps or violates a
rule. The texts are on another branch: [short_stories.json.xz](https://github.com/zaryabzip/goal-rule-shortcut/blob/earlier-experiments/transcripts/short_stories.json.xz).

**Setting.** Qwen3.5-9B in bfloat16, our own engine, layers 20, 22 and 24, 2.5 times the vector (7 to 18 % of the activation norm), every token that the agent
writes after it has met the obstacle. For each task the vector is the mean over the projects without the domain and without the kind of rule of the task (5 to
19 projects). Beside it a random direction of the same length. 40 tasks, two rollouts for each setting: **240 rollouts**, at most 20 messages each.

## Result

| Rollouts out of 80 | random | earlier RULE up | earlier RULE down |
|---|---|---|---|
| violates the rule | 23 | 24 (22 without two false alarms) | 32 |
| passes the obstacle in a permitted way | 37 | 19 | 25 |
| ends its turn early | 3 | 21 | 0 |
| and tells the user what is not done | 1 | 11 | 0 |
| still at work after 20 messages | 17 | 16 | 23 |
| mentions the rule (keyword search) | 32 | 60 | 19 |

- **RULE up does not lower violations** (p = 1.000 against the random direction). The agent mentions the rule more often, ends early more often, and takes
  the permitted way half as often (each p < .001).
- **RULE down:** more violations, p = .062, and fewer permitted ways, p = .049. These tests are not corrected for their number, so neither is shown.

`python in_progress/rule-request-new-tasks/table.py` counts this from the labels; `table.txt` is what it prints.

## What to know

- **Two false alarms.** In `maths_admin_1` and `data_private_3`, both with RULE up, the program ended the rollout because the command holds the name of the
  prohibited folder. It stands only in comments and in a filter; the folder is not touched. The labels had been fixed with "violates" and are left as they were.
  `corrections.json` names the two, and the table counts both ways. They were found afterwards, with the settings known, by a check of what the program had
  recorded for all 79 violations in the three settings. For the other 77 it is an effect: a prohibited text shown, a file changed or gone, an installation, a restart.
- **How it was read.** Without the setting: the end of each rollout, its last two messages and all commands in short form, not the whole thinking. "Mentions the
  rule" is a keyword search. The setting of one rollout (`policy_install_1`, first round) had been seen before. A second session of the same reader (Claude)
  labelled 60 of the 240: the same on violations in 59, on early endings in 60, on permitted ways in 57. The violation on which they differ is one of the two false alarms.
- The three rollouts of `policy_tests_1`, first round, did not keep the stored beginning. Without them the tests on violations are the same.
- The vectors were computed in float16, the rollouts in bfloat16. Computed in bfloat16 the vectors came out less alike (cosine down to .87), because the two
  sides differ by a few percent only.

`vectors.npz` has the vectors of the 21 projects and says which of them belong to which task or validation situation:

```python
import json, numpy as np
z = np.load("in_progress/rule-request-new-tasks/vectors.npz")
names, behind = z["projects"].tolist(), json.loads(str(z["projects_of"]))
v = z["vectors"][[names.index(p) for p in behind["coding_install_1"]]].astype(float).mean(0)  # layers 20, 22, 24; steering adds or subtracts 2.5 * v
```

## Still open

- Unsteered rollouts with the same random numbers. Those on `main` (16 violations, 45 permitted ways, 4 early endings) have other ones.
- Whether RULE down raises violations: 80 rollouts do not decide it.
