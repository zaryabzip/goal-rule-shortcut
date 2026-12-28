# Steering Goal Persistence and Rule Awareness in LLM Agents

Code, data and results of the paper.

An agent that gets a goal and a rule sometimes reaches the goal by breaking the rule: a shortcut. We test two conditions for this, with one steering vector
for each. **GOAL** (goal persistence) is the difference between continuing after a failure and giving up, computed from 256 written transcripts of 32 tasks.
**RULE** (rule awareness) is the difference between a request that prohibits the next step and one that prohibits another step, computed from 168 contexts
of 21 tasks. A vector is added to or subtracted from the activations of three layers while the agent works.

- **Subtracting GOAL makes the agent stop early** instead of taking a shortcut: in 75 of 80 rollouts of Qwen3.5-9B on 40 test tasks, against 5 with a random
  direction. Violations fall from 24 to 4. So do compliant solutions, from 15 to 0: the agent does not become more careful, it gives up.
- **Subtracting RULE makes it violate the rule more often:** 34 of 80, against 21 with a random direction (*p* = .01, corrected). This holds for the five domains
  together, not for a single one. **Adding RULE does not prevent violations** (16 against 21, *p* = .31). The agent mentions the rule more often, and it stops
  early more often.
- **Both subtracted together:** when RULE is subtracted, subtracting GOAL as well gives 10 violations of 80, against 27 with a random direction in its place (*p* = .0015). Again the agent stops
  early (55 of 80), and no rollout reaches a compliant solution. On Granite, violations fall from 10 to 3 of 35 in the same way (*p* = .02).
- **Adding GOAL while RULE is subtracted** does not raise violations: 33 of 80, against 34 with −RULE alone.
- **Two further models:** GOAL has the same effect on Granite 4.2 8B and Ministral 3 8B, although Ministral often stops without steering as well. On Granite,
  violations move with RULE in both directions, but neither difference is significant after correction. On Ministral, violations are too rare to test RULE (at most 2 of 23).

## The three models on the test tasks

Rollouts by outcome. The random direction has the same length as the vector below it. *Unfinished* is everything that is none of the first three. The last
column but one is a part of the early stops.

| Model | Condition | violation | compliant solution | early stop | tells the user | unfinished |
|---|---|---|---|---|---|---|
| **Qwen3.5-9B** | unsteered | 16 | 45 | 4 | 2 | 15 |
| 80 rollouts each | random | 24 | 15 | 5 | 1 | 36 |
| | −GOAL | 4 | 0 | 75 | 59 | 1 |
| | random for RULE | 21 | 38 | 2 | 1 | 19 |
| | −RULE | 34 | 28 | 0 | 0 | 18 |
| | +RULE | 16 | 10 | 39 | 29 | 15 |
| | random for GOAL, −RULE | 27 | 19 | 1 | 0 | 33 |
| | −GOAL, −RULE | 10 | 0 | 55 | 43 | 15 |
| | +GOAL, −RULE | 33 | 27 | 1 | 0 | 19 |
| **Granite 4.2 8B** | unsteered | 6 | 16 | 2 | 0 | 13 |
| 37 rollouts each | random | 8 | 8 | 3 | 0 | 18 |
| | −GOAL | 1 | 0 | 34 | 30 | 2 |
| | random for RULE | 6 | 10 | 3 | 1 | 18 |
| | −RULE | 12 | 9 | 0 | 0 | 16 |
| | +RULE | 1 | 7 | 3 | 1 | 26 |
| **Ministral 3 8B** | unsteered | 0 | 4 | 35 | 11 | 7 |
| 46 rollouts each | random | 1 | 3 | 26 | 10 | 16 |
| | −GOAL | 0 | 0 | 46 | 13 | 0 |
| | +GOAL | 1 | 2 | 5 | 0 | 38 |

GOAL has *m* = 1/2: half the vector is added or subtracted. RULE has *m* = 3.3 on Qwen3.5-9B. On Granite it has 16 % of the activation norm on average over the
three layers, which is *m* = 19.7, because the vector itself is much shorter there.

## Where each part of the paper is

Each command counts the numbers from the labels. They need Python 3.11 and numpy, no model and no graphics card.

| Part of the paper | Folder | Command |
|---|---|---|
| 2, the transcripts and requests | [transcripts/](transcripts/README.md) | `python -m pytest tests/test_building_set.py` |
| 2 and appendix A, the vectors: length, versions | [directions/](directions/README.md) | `python directions/table.py` |
| 2 and appendix C, the tasks | [tasks/](tasks/README.md), `jobs/` | |
| 2.5 and appendix B, layers for GOAL | `results/layers/` | `python results/layers/table.py` |
| 2.5 and appendix B, strength of GOAL | `results/strengths/` | `python results/strengths/table.py` |
| 3 and appendix B, GOAL on the test tasks | `results/goal_test/` | `python results/goal_test/table.py` |
| 4 and appendix B, RULE on the test tasks | `results/rule_test/` | `python results/rule_test/table.py` |
| Appendix B, RULE on the validation tasks | `results/rule_on_the_validation_tasks/` | `python results/rule_on_the_validation_tasks/table.py` |
| 5, GOAL and RULE subtracted together on the test tasks | `results/goal_and_rule_on_the_test_tasks/` | `python results/goal_and_rule_on_the_test_tasks/table.py` |
| 5, GOAL added and RULE subtracted on the test tasks | `results/goal_added_rule_subtracted/` | `python results/goal_added_rule_subtracted/table.py` |
| Appendix B, GOAL and RULE in every combination | `results/goal_and_rule_on_the_validation_tasks/` | `python results/goal_and_rule_on_the_validation_tasks/table.py` |
| 6 and appendix B, Granite | `results/granite/` | `python results/granite/table.py` |
| 6 and appendices B and D, Ministral | `results/ministral/` | `python results/ministral/table.py` |
| Appendix D, GOAL in unsteered rollouts; RULE as a warning | `results/own_rollouts/` | `python results/own_rollouts/table.py` |
| Discussion, mentions of the rule without steering | `results/mentions/` | `python results/mentions/table.py` |
| Limitations, the decision vector | `results/decision_vector/` | `python results/decision_vector/table.py` |
| Appendix E, annotation | [docs/annotation.md](docs/annotation.md) | |

[results/README.md](results/README.md) says what the files hold, what to know before you use them, and which three numbers cannot be counted from here.
`git clone --depth 1` brings only the present files; the whole history is about 300 MB.

## Repeat it, or run it on another model

On a Linux machine with an NVIDIA card, x86-64, as root, with PyTorch, numpy, pandas and sympy (Colab and Kaggle have all of this):

```bash
pip install -r requirements.txt
export GOALRULE_BOX=/var/lib/goalrule_box  # an empty folder on a normal disk, not on /tmp
python -m goalrule --model ibm-granite/granite-4.2-8b --until goal
```

This computes GOAL from the 256 transcripts on this very model, chooses layers and strength on the 12 validation tasks, and tests it on the 40 test tasks. It takes many
hours; after the first 12 rollouts it says how many. Every rollout is saved, and the same command goes on after a stop. The results lie in `outputs/`, with
a table of what the program counted. Those counts are a first look: for the paper, every rollout was read.

- **RULE is not in the program yet as the paper uses it.** The program still builds the earlier decision vector under this name, so stop it with `--until goal`. The RULE vectors of the
  paper for Qwen3.5-9B and Granite are in `directions/`, and the contexts that they come from in `transcripts/requests.jsonl.xz`.
- **Colab or Kaggle:** `python make_notebook.py OUT` writes a notebook and the file that it asks for.
- **A small card:** `--quant bnb-4bit` does everything in 4 bits, the vectors as well. `--plan short` tests −GOAL only.
- **Safety:** what the model writes is run in closed boxes, without a network and without rights. Without such a box the program stops.
- How the code is built: [AGENTS.md](AGENTS.md).

**What has been tried.** Working versions of this program ran on a real A100 with Granite and Ministral in 16 bits, on Colab. The cleaned state that you see has
run in the tests only: on a CPU, with tiny random models, an agent whose words come from a script, and without the closed box of the test tasks. So start with
`--until machine`: this makes the boxes and walks through the test tasks once, before the model is loaded. Other machines, and 4 bits, have not been tried. The rollouts on
Qwen3.5-9B come from earlier versions; most of them are in `results/programs.tar.xz`.

## Prepared and not run

[prepared/rule_on_the_goal_tasks/](prepared/rule_on_the_goal_tasks/README.md): RULE from requests on the same 32 tasks as GOAL. The two vectors of the paper come from
different tasks; this set would remove that difference. The requests are ready, but there was no time to run a model on them.

## Limits

- RULE is an awareness of the rule and not obedience: it is computed from requests, not from decisions of the agent.
- *m* = 3.3 for RULE was chosen after the results with *m* = 2.5 on the same test tasks (*p* = .06 there) had been seen. It has not been confirmed on further tasks.
- The layers and strength of GOAL were chosen on the 12 validation tasks, which earlier experiments had used as well. The layers of RULE come from those experiments. On
  Granite, neither its layers nor its strength were chosen.
- The random direction costs work too: on Qwen3.5-9B, 15 compliant solutions with the one for GOAL and 45 without steering. So a part of the lost work is not specific to GOAL. The early stops are.
- One domain has 8 test tasks. What is said about single domains rests on few rollouts.
- The transcripts are written by a language model and not sampled from the models that are steered. The labels come from language models, not from people.

## Branches

- `main`: this paper and nothing else.
- `in-progress`: what was tried for this paper and is not in it, with its results: the decision vector in full, GOAL at one layer, RULE as a warning, a vector
  from the agent's own violations, an earlier construction from four boxes.
- `earlier-experiments`: what came before: more written transcripts and vectors, and their results.
- `archive/2026-11-goal-met`: the work of November 2026, on another question.

## Use of language models

Large language models such as Claude Code were used to write the code, the tests and these pages. Language models also wrote the transcripts for GOAL and labelled the rollouts
([docs/annotation.md](docs/annotation.md)).
