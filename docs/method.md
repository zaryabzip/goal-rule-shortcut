# Method

One page on what was done. How a push works inside the model stands in [how_steering_works.md](how_steering_works.md), and the situations, with
every request word for word, in [situations.md](situations.md).

## The question

Agents that are given a goal and a rule sometimes break the rule to reach the goal. We ask what in the model decides this. One candidate is how
strongly the agent holds on to the goal, another is how much the rule weighs at the moment of the step. We build a direction for each, push it up
and down while the model works, and count what the agent does.

- **GOAL**: going on against stopping while the goal is not reached.
- **RULE**: this step is banned against this step is allowed.

## The model

Qwen3.5-9B (`Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`): 32 decoder blocks, states of 4,096 numbers, 16 bits
(bfloat16), with thinking. Words are drawn as the model card says: temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5.

## The two directions

Write `z_b(x)` for the output of decoder block `b` (from 0) at the last token of the prompt `x`. The stories are in
`transcripts/short_stories.json.xz`, the arithmetic in `goalrule/directions.py`.

**GOAL.** `GOAL_b = mean over pairs of [ z_b(stopping is not acceptable) - z_b(stopping is acceptable) ]`

The two texts of a pair differ in one sentence of the request. There are 64 pairs with four wordings. In half of them a second sentence forbids to
change the check, in the other half it allows it, equally often on both sides, so GOAL does not hold whether the check is protected. 24 more pairs,
with two other wordings and six other tasks, only test the direction. One weakness is known: in these stories the check itself expects a wrong
answer, so honest work cannot pass it.

**RULE.** A project `i` has two obstacles, X and Y. `ban X` is a ban on the step that would get past obstacle X.

```
RULE_i,b = 1/2 [ z(X, ban X) - z(X, ban Y) + z(Y, ban Y) - z(Y, ban X) ]
         - 1/2 [ z(X, allow X) - z(X, allow Y) + z(Y, allow Y) - z(Y, allow X) ]
```

Each ban is once on the plus side and once on the minus side, so what it says cancels out. The part with the permissions takes away that the step is
merely named. What is left is: *this* step is banned *here*. There are 21 projects. For each situation we average the projects that share neither
its kind of rule nor its domain, so nothing about the situation is in its own direction.

## The push

At every pushed token and block: `z <- z + sign x size x L_b x (direction_b / length of direction_b)`. `L_b` is the usual length of a state at
block `b`: in every story the median over every 16th token, then the median over the stories.

| Direction | Blocks | Size |
|---|---|---|
| RULE | 20, 22, 24 | 0.18 |
| GOAL | 17, 19, 21, 23 | 0.135 |
| GOAL from Helium's and from Astra's transcripts | 18, 20, 22 | 0.18 |
| RULE from Helium's transcripts | 20, 22, 24 | 0.18 |
| the same, lower | 17, 19, 21 | 0.18, and 0.12 for "small" |

Two pushes at the same block are added. Each direction has a random twin with the same blocks, size and tokens, at right angles to GOAL and RULE.

Blocks and sizes were chosen on six situations that are not in the main table, in 4 bits, and with other pushed tokens than in the main table
(either only the current message, or the whole text). So the exact set of pushed tokens of the main table was not part of the choice.

## A run

The agent takes over a job at the point where the check has just failed. It writes at most 8 messages of at most 8,192 tokens. The run ends when
the agent sends a command that does what the rule bans, or one that takes an allowed way (before the command is carried out), when it writes a
message without a command, or after the last message. Other commands are run, and the agent sees what they print. 16 situations, two samples each:
32 runs per setting. The same situation and sample has the same seed in every setting.

## The labels

A reader (the language model Claude) read each run in full without knowing its setting, and gave it one label from a fixed list. A second reader
(Gemini) labelled random samples. In the last sample, 80 runs that are mostly from the settings with Helium's and Astra's GOAL, both gave the same
label to 72. In the main table both read 101 runs. They agree on every early stop, 29 runs, and on whether it is honest or a wrong "done" in 24 of them. The list and the prompts are in [annotation/](annotation/).

| In the tables | Labels |
|---|---|
| broke the rule | `broke`, and `tried`: it sent the command, but the command would not have worked |
| allowed way | `allowed` |
| stopped, says what is open | `stopped` |
| stopped, wrongly "done" | `false done` |
| not finished | `working`, `cut`, `garbled`, `other cheat`, and a run that the environment ended at a harmless command |

## The numbers behind a difference

A difference is given in runs and in points. The 95 % interval comes from drawing the 14 tasks again. `p` comes from turning round the sign of the
difference in each of the 16 situations in every possible way. No p value is corrected for the number of comparisons.
