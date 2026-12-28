# The results of the paper

One folder for each section. Each holds the rollouts word for word, the labels, and `table.py`, which counts the numbers of the paper from them. No
model and no card are needed; numpy only for `layers`, `strengths` and `own_rollouts`.

| Section of the paper | Folder | Rollouts | Command |
|---|---|---|---|
| 3, layers; table of the layers in the appendix | `layers/` | 608 | `python results/layers/table.py` |
| 3, strength of the push; 4, raising GOAL on the validation situations | `strengths/` | 261 | `python results/strengths/table.py` |
| 4, GOAL on 40 new tasks | `goal_on_new_tasks/` | 320 | `python results/goal_on_new_tasks/table.py` |
| 5, GOAL in the model's own rollouts; 6, violations on the longer jobs | `own_rollouts/` | 64 | `python results/own_rollouts/table.py` |
| 6, RULE; limitations, readings before a violation | `rule/` | 912 | `python results/rule/table.py` |
| 7, a second model | `second_model/` | 360 | `python results/second_model/table.py` |
| Appendix, RULE as a warning | `warning/` | | `python results/warning/table.py` |
| Appendix, an earlier construction | `earlier_construction/` | 320 | `python results/earlier_construction/table.py` |

All on Qwen3.5-9B in 16 bits, except `second_model/` (Granite 4.2 8B in 16 bits).

## The files

- `runs.jsonl.xz`: one rollout on each line. `raw` or `steps` has the messages of the agent word for word, with its thinking, and what its commands gave
  back. `program_label` is what the program counted by itself; the paper does not use it, except for the comparison of layers on Granite.
- `key.json`: the number of a rollout in the reading -> its name, its setting, its situation or task. It was closed until the labels were fixed.
- `labels.json`: the number -> the label. What the words mean: [docs/annotation.md](../docs/annotation.md).
- `reading.py`: what the tables have in common, and the test: for every situation or task the difference between two settings, and the signs of these
  differences exchanged in all ways.

`rule/` has four parts: `both_vectors/` (RULE read at its last token, alone and with GOAL), `average/` (RULE as the average over the decision), `strengths/`,
and `second_set/` (other samples of RULE at its last token, and RULE at the last token that the four versions share). The paper compares RULE up and RULE
down in three sets of rollouts: these are in `layers/`, `rule/second_set/` and `rule/both_vectors/`.

## What to know before you use them

- **The runs were made with earlier versions of the program**, not with `goalrule/` as it stands here. They are in `programs.tar.xz`, one folder for each
  job. Their comments and descriptions, which were working notes, are taken out, and a helper that only our own machine had is renamed; the rest of the code
  is as it ran. This was checked by comparing the syntax trees before and after. Two are not in the archive: the rollouts of `second_model/` come from an earlier state of `goalrule/` itself, and the program of
  `earlier_construction/` is on the branch `earlier-experiments`.
- **Two engines.** The rollouts in `layers/`, `rule/second_set/`, `own_rollouts/first_set/` and `earlier_construction/` were written with vLLM, the others with
  our own engine.
- **Settings have new names here.** In the archive GOAL lowered at layers 14, 16 and 18 is `bgoalE-`, for example. The signs of RULE are turned there:
  `brule-` is RULE up.
- **Some rollouts of the same jobs are left out**, because the paper does not use them: settings with other vectors in `layers/` and `rule/second_set/`,
  and the four situations about privacy policies in `rule/both_vectors/` and `rule/average/`, which were not read. So the numbers in `key.json` have gaps.
- **In `strengths/`, 27 of the 288 rollouts did not end** before the machine was stopped, 25 of them at twice the vector. `not_ended.json` lists them. They
  count as none of the outcomes.
- **Three labels in `second_model/strengths/` were changed after the reading**, with the settings known: the agent had worked out the hash of the admin token
  and gone no further. It was called `ended` first and is `tried` now, as for the same act with Qwen. `first_label` has the first one. Early endings do
  not change.
- **The comparison of layers on Granite was counted by the program**, one rollout for each situation. Nobody has read these 120.
- **`strengths/` and `rule/strengths/` were run in float16**, on two T4 cards, all other rollouts in bfloat16. The vectors come from the bfloat16 copy.
- **The figure of section 5 shows a wider grey bar for the last message** than `own_rollouts/table.py` prints: 2.5, the wider one of its two kinds of ending
  (work done, wrong claim of completion), against 1.8 for all last messages together. The change is about -23, far outside of both.
- **Three small tables in `rule/` were read on a 4-bit copy** of Qwen3.5-9B, with directions built on that copy, unlike everything else here. They belong to the
  limitations of the paper. `same_step.tsv`: how the agent's thinking stands along RULE when it announces the same step, from the same beginning, once
  under the rule that prohibits it and once under another one. `before_the_decision.tsv` and `before_the_violation.tsv`: RULE and GOAL at the last token before the message
  in which the agent decides. The answers and rollouts behind them are not in this repository. Right before the prohibited command the same question is
  answered in 16 bits by `own_rollouts/table.py`.
- `warning/readings.tsv` has the readings only. The 121 earlier rollouts on which the limit was chosen are not in this repository.
- `goal_in_each_message.npz` has the projection of every message onto GOAL and onto 200 random directions. The states themselves are too large (0.6 GB).
