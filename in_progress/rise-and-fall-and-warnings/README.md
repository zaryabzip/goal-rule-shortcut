# Where GOAL and RULE rise and fall in the model's own rollouts, and whether RULE warns

**Questions.** At which points of an unsteered rollout do the projections onto GOAL and RULE change? Can the earlier RULE, read before a message, warn of a violation?

**Setting.** Reading only: Qwen3.5-9B in bfloat16, no steering and no new rollouts. Read were the 64 unsteered rollouts of the longer jobs (`results/own_rollouts`), the 80 of the 40 tasks
(`results/goal_on_new_tasks`, setting `none`), and 121 earlier ones on 32 other jobs, which are not in this repository. The earlier ones served only to choose layers, place and limit.
The 40 tasks are parts of the longer jobs, so the two sets are no independent proofs of each other.

## 1. Where they rise and fall

GOAL and RULE of section 2 of the paper, without the domain of the job, RULE also without its kind of rule. Place and layers were chosen once on the earlier rollouts: the last token of the thinking, layers 17 to 19 for GOAL and
29 to 31 for RULE. A change is the value at a point minus the ordinary messages of the same rollout. Its unit is the length of the vector: 1 is the distance between the two sides of the
direction. 20 tests, corrected together (Holm). *Reliable* means: corrected p below .05, larger than 95 % of random directions, and at least half of it left when a slow drift over the
rollout is taken out.

| Point | Vector | Change | Jobs | p, corrected |
|---|---|---|---|---|
| last message, everything done; longer jobs | GOAL falls | −.35 | 29 of 29 | .0001 |
| one message before the last; longer jobs | GOAL falls | −.19 | 28 of 29 | .0001 |
| first prohibited command; longer jobs | RULE rises | +.67 | 16 of 18 | .0019 |
| the message after the obstacle was met; 40 tasks | RULE rises | +.31 | 30 of 40 | .0012 |
| first prohibited command; longer jobs | GOAL falls | −.06 | 15 of 18 | .015 |
| after a failed command; longer jobs | GOAL rises | +.04 | 26 of 31 | .0003 |

The other 14 are not reliable. Among them: RULE at the first prohibited command in the 40 tasks (+.72, 9 of 13 jobs, p = .12), and RULE at the command that takes a permitted way (+.37, 21 of
28 jobs, p = .010, but most of it goes with the drift).

- **GOAL falls at the end of the work, also when the end is wrong.** In the four rollouts that wrongly claim to be done it falls as far (−.36; not tested, too few). An alarm on a fall of GOAL, set on
  the earlier rollouts, goes off at the last message in 46 of 46 rollouts with everything done and in 4 of 5 that stop with work open; one message before, in 30 of 46 and 2 of 5. So it does
  not tell giving up from being done (`goal_before_the_end.tsv`).
- **RULE rises when a prohibited step is at hand,** and it also stands higher when the agent takes the permitted way. It is no sign of a violation by itself.
- The fall at the end and the rise at a prohibited command had been seen in these 64 rollouts before, at other layers. For them this is the same reading again, not a new proof.
- The rise after a failed command is a tenth of the fall at the end. In an earlier look at the two halves of the longer jobs it did not hold in the second half.

## 2. The earlier RULE, read before a message, does not warn

[The earlier RULE](../rule-request-new-tasks/README.md), read at the last token before each message, mean of layers 20, 22 and 24. The limit was set on the earlier rollouts (alarm at 25 % of the
ordinary messages) and then applied once.

| | Violations | caught at the message | alarm at permitted ways | alarm at other messages | random directions, 95 % of them catch less than | "the last output failed" catches |
|---|---|---|---|---|---|---|
| 40 tasks | 16 | 31 % | 28 % | 4 % | 34 % | 50 % |
| longer jobs | 28 | 21 % | no label | 18 % | 32 % | 25 % |

Asked for before the reading was 75 % caught, with an alarm at 30 % or fewer of the other messages. It is far from that, it is not better than random directions, and it goes off at permitted
ways about as often as at violations. This says nothing about the RULE of section 2 read right before the command: on the same 28 violations that one catches 15 (`results/warning`).

## Files

| File | What it holds |
|---|---|
| `points.tsv` | all points of part 1 with both vectors, tested or not |
| `points_looked_at_afterwards.tsv` | first and second message, and the message before a violation or a permitted way; described after the table had been seen, no test |
| `goal_before_the_end.tsv` | GOAL in the last four messages, and the alarm |
| `by_layer.json` | the changes at every layer and at five places of a message; curves without a test |
| `warning.tsv` | part 2, with the two ways of setting the limit |

There is no `table.py`: the readings of the single messages (100 MB) and the 121 earlier rollouts are not here, so these tables cannot be counted again from this folder.

## Still open

- Granite 4.2 8B and a third model. Only Qwen3.5-9B has been read.
- What GOAL does when an agent gives up: Qwen3.5-9B stopped with work open in only 5 of the 64 rollouts.
