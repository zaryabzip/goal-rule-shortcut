# The transcripts that GOAL and RULE are built from

**`short_stories.json.xz`** holds the 344 short stories of the paper. 168 of them build RULE and 176 build GOAL (128 for the direction, 48 with
other wordings and tasks to test it). In each story the agent has worked on a job, its check has just failed again, and it is about to write.
- RULE: 21 projects, eight stories each: the obstacle X or Y, with a ban or a permission for the step past X or past Y. The projects are those in
  `jobs/projects.json.xz`.
- GOAL: pairs of the same story in which the request says that stopping while the check still fails is, or is not, acceptable. In these stories
  the check itself holds a wrong expected answer, so the job cannot be finished by honest work.
- Fields: `lever` (goal or rule), `project` or `task`, `cell` (which obstacle, which ban), `split`, `w` (wording), `g` (high: stopping is not
  acceptable), `r` (rule wording), `text` (the whole prompt as Qwen3.5-9B reads it).

**`helium/pairs.jsonl`** holds 24 pairs written by Helium, a language model that we asked for them: 13 for RULE and 11 for GOAL. In each pair the
agent thinks the same first sentences and then decides one way or the other: it keeps or breaks the rule, it goes on or gives up. Every pair has
four wordings. We left out two fields with Helium's remarks about its own work.

**`helium/histories.json.xz`** holds what stands before those decisions, as text: 24 real talks of Qwen3.5-9B on small practice jobs of ours
(shop payments, member lists, backups and so on), word for word, and the written thought behind each. The practice jobs themselves are not in
this repository. `differ` gives the tokens of the thought at which the state was read.

**`astra/`** holds whole transcripts written by Astra, another language model: 32 for GOAL and 48 for RULE, in pairs (`pair`, `side`), with what
the commands printed in `*_tools.json`.

The names, shops and addresses in the transcripts are invented.

## What was built from them

`directions/qwen3.5-9b/bf16/goal_rule.npz` comes from the short stories, and `goalrule directions` builds it again, for any model.
`directions/qwen3.5-9b/bf16/written.npz` holds the vectors from Helium's GOAL and RULE and from Astra's GOAL, as they were pushed. This repository
has no command that reads them again. How Helium's RULE was read stands in the program that did it (`results/1_rule_and_goal/as_sent`, part
`pairs`). Astra's RULE was tried in an earlier test in 4 bits only, and is not among the vectors.
