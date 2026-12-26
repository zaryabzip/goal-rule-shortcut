# The runs

1,088 runs of Qwen3.5-9B in 16 bits, 26 December 2026: 34 settings, 16 situations, two samples each. In every run the agent takes over a job
whose check has just failed.

| Folder | Settings | Machine |
|---|---|---|
| `1_rule_and_goal` | no push; RULE up and down; GOAL down; Helium's RULE; Helium's and Astra's GOAL down; random | A100 |
| `2_goal_with_rule` | GOAL up; the four combinations of GOAL and RULE; random | A100 |
| `3_written_goals` | Helium's and Astra's GOAL alone and with RULE; RULE down with a random push | L4 |

In each folder:
- `runs*.jsonl`: one run per line. `raw` holds the agent's messages word for word, `turns` what each command did and printed, `spans` where its
  messages lie in the text, `stop` why the run ended, `label` the program's own label.
- `labels*.json`: the label that a reader gave to every run without seeing its setting; `key*.json` says which run has which number.
  The labels are explained in `goalrule/tables.py`, the way of labelling in `docs/annotation/`.
- `as_sent/run.py`: the program exactly as it ran, one file with everything packed in. It is here as a record. Use `python -m goalrule run`.

`python -m goalrule table` counts all of it. The files keep the setting names that the programs wrote; `goalrule/names.py` has the table of old and
new names (`hgoal-` is `helium_goal_down`, `random as rule` is `random_like_rule`).

`ban_named.json` and `key_ban_named.json` belong to a second look at 192 runs of the first folder: in which of them does the agent name the ban
before its deciding step?

Three things to know about `as_sent`:
- The first program was changed once after it had started and before the first of these runs: from then on the agent's earlier messages were
  pushed too. The file here is the changed one.
- The third program ran on its second try. The first try failed; none of its runs are used.
- The comments inside name the helpers that wrote or checked parts of it. Nothing in them is needed to use the results.
