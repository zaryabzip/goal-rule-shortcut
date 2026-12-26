# From the paper to the raw data

For each table and figure of the paper: the raw file, the program that made it, and the command that counts it. The paper calls the outcomes
"violates", "complies" and "ends its turn"; here they are "broke the rule", "allowed way" and "stopped". One evaluation gives the main results, on
the 16 situations of [situations.md](situations.md), 26 December 2026, Qwen3.5-9B in 16 bits.

## The programs

Each round ran as one packed file, `results/<round>/as_sent/run.py`. These are the parts inside:

| Program in the packed file | What it did | Its raw runs |
|---|---|---|
| `goal_rule_steer/contrasts.py` | builds GOAL and RULE from the 344 stories | `directions/qwen3.5-9b/bf16/goal_rule.npz` |
| `goal_rule_steer/both_written_fast.py` | no push; RULE up, RULE down; GOAL down; random like RULE | `results/1_rule_and_goal/runs_rule.jsonl`, `results/1_rule_and_goal/runs_goal.jsonl` |
| `goal_rule_steer/both_fast_rest.py` | GOAL up; the four combinations; RULE up with random; random like GOAL | `results/2_goal_with_rule/runs.jsonl` |
| `goal_rule_steer/both_fast_goals.py` | RULE down with random; GOAL from written transcripts | `results/3_written_goals/runs.jsonl` |
| `full_kaggle/vllm_push.py` | the push inside vLLM, for all three | |

In this repository the same steps are `python -m goalrule directions` and `python -m goalrule run --config configs/qwen3.5-9b.yaml`.

## Tables and figures

| In the paper | Raw data | Command |
|---|---|---|
| Figure 1, the numbers in the drawing | the three `runs*.jsonl` files with their labels | `python -m goalrule table` |
| Figure 1, the quoted words | field `raw` of the runs with sample 30 | none; look the run up by task and setting |
| Table 1, pairs of texts | `transcripts/short_stories.json.xz` | none |
| Section 2, how alike the directions are | `directions/qwen3.5-9b/bf16/goal_rule.npz` | `python -m pytest tests/test_tables.py -k directions` |
| Figure 2, each direction alone | labels and runs of rounds 1 and 2 | `python -m goalrule table` |
| Figure 3, both together | labels and runs of all rounds | `python -m goalrule table` |
| Differences, intervals and p values | the same | `python -m goalrule table` |
| How often the agent brings up the ban | `results/1_rule_and_goal/ban_named.json` with its key | `python scripts/paper_tables.py` |
| Appendix, list of the 16 situations | `jobs/projects.json.xz` | `python scripts/situations.py` |
| Appendix, labels and the second reader's instruction | `docs/annotation/` | none |
| Appendix, all outcomes, with words in a run | labels and runs of all rounds | `python scripts/paper_tables.py` |
| Appendix, breaks by domain and by kind of rule | the same | `python scripts/paper_tables.py` |
| GOAL and RULE from written transcripts | rounds 1 and 3 | `python -m goalrule table` |

The tests compare these counts with the numbers of the paper (`tests/numbers_of_the_paper.json`).

## Not in this repository

The raw runs behind these parts of the paper are older and were made with other programs. They are not here:

- the first evaluation of 23 December in 4 bits, and the 25 comparisons that were written down before it;
- the experiments before that, in the appendix "Earlier Experiments";
- the whole runs from the request to the end, pushed and not pushed;
- the answers of the second reader. Only its instructions are here.
