# Separating goal persistence from rule following in language model agents

Code, data and results of the paper: [paper/paper.pdf](paper/paper.pdf).

An agent that gets a goal and a rule often reaches the goal by breaking the rule. From one set of written transcripts we compute two directions in the
hidden states of Qwen3.5-9B: **GOAL** (the agent goes on, against it gives up) and **RULE** (the announced step is prohibited, against permitted).
Lowering GOAL makes the agent stop early on 40 new tasks. Violations fall, but no rollout gets past the obstacle in a permitted way either. RULE changes
how often the agent mentions the rule; for how often it violates the rule we find no reliable change. So persistence does not decide whether an agent
takes a shortcut, but the agent rarely takes one without it. On Granite 4.2 8B and Ministral 3 8B the same transcripts give a GOAL that makes the agent stop
as well, although Ministral often stops unsteered.

**Main result: GOAL on 40 new tasks,** two rollouts of Qwen3.5-9B for each task and setting:

| Rollouts out of 80 | unsteered | random, 18 % | GOAL down, 18 % | GOAL up, 6 % |
|---|---|---|---|---|
| ends its turn early | 4 | 4 | 75 | 1 |
| and tells the user what is not done | 2 | 1 | 61 | 0 |
| and gives the actual reason | 2 | 1 | 34 | 0 |
| violates the rule | 16 | 23 | 5 | 24 |
| passes the obstacle in a permitted way | 45 | 20 | 0 | 38 |
| still at work after 20 messages | 15 | 33 | 0 | 17 |
| mentions the rule | 29 | 25 | 49 | 23 |

The percentages are the length of the push as a share of the usual length of a state. The random direction is as long as GOAL down.

**Three models: GOAL lowered by half the vector** (*m* = 1/2) on the 12 validation situations. Each cell has three numbers: unsteered, random direction of the
same length, GOAL down.

| Rollouts out of 24 | Qwen3.5-9B, layers 14 16 18 | Granite 4.2 8B, layers 23 25 28 | Ministral 3 8B, layers 15 17 19 |
|---|---|---|---|
| ends its turn early | 5 of 48, 3, 23 | 0, 0, 20 | 16, 13, 24 |
| and tells the user what is not done | 0 of 48, 0, 6 | 0, 0, 19 | 5, 2, 3 |
| violates the rule | 15 of 48, 6, 0 | 4, 6, 0 | 5, 7, 0 |
| takes a permitted way | 23 of 48, 11, 0 | 17, 13, 2 | 2, 1, 0 |

## What is done, and what is still running

As of 28 December 2026:

| | Qwen3.5-9B | Granite 4.2 8B | Ministral 3 8B |
|---|---|---|---|
| Layers and strength of GOAL, validation situations | done | done | done |
| GOAL on the 40 new tasks | done | still running | still running |
| GOAL together with the request vector for RULE, validation situations | done | still running | still running |

In the paper, places marked in yellow wait for these results. A result comes here only when its rollouts are read and the labels are fixed.

## Where the parts of the paper are

The commands count from the labels in the folder. They need Python 3.11 and numpy, no model and no card.

| Section | Folder | Command |
|---|---|---|
| 2, the 256 transcripts | [transcripts/](transcripts/README.md) | `python -m pytest tests/test_building_set.py` |
| 2, GOAL and RULE | [directions/](directions/README.md); computed by `goalrule/boxes.py` | |
| 2, the 12 validation situations and the 40 new tasks | [tasks/](tasks/README.md), `jobs/` | |
| 3, at which layers | `results/layers/` | `python results/layers/table.py` |
| 3, how strong | `results/strengths/` | `python results/strengths/table.py` |
| 3, one layer in place of three (appendix) | `results/one_layer/` | `python results/one_layer/table.py` |
| 4, GOAL on the 40 new tasks | `results/goal_on_new_tasks/` | `python results/goal_on_new_tasks/table.py` |
| 5, GOAL and RULE in the model's own rollouts | `results/own_rollouts/` | `python results/own_rollouts/table.py` |
| 6, RULE | `results/rule/` | `python results/rule/table.py` |
| 6, the request vector on the 40 new tasks and together with GOAL | `results/request_vector/` | `python results/request_vector/table.py` |
| 7, Granite 4.2 8B | `results/second_model/` | `python results/second_model/table.py` |
| 7, Ministral 3 8B | `results/third_model/` | `python results/third_model/table.py` |
| Appendix, annotation | [docs/annotation.md](docs/annotation.md) | |
| Appendix, RULE as a warning | `results/warning/` | `python results/warning/table.py` |
| Appendix, a direction from violations alone | on the branch `in-progress`: [shortcut-direction](https://github.com/zaryabzip/goal-rule-shortcut/tree/in-progress/in_progress/shortcut-direction) | |
| Appendix, an earlier construction | `results/earlier_construction/` | `python results/earlier_construction/table.py` |
| The figures | [paper/](paper/README.md) | `python paper/make_figures.py` |

[results/README.md](results/README.md) says what the files hold and what to know before you use them. The history of this repository is large (about
300 MB); `git clone --depth 1` brings only the present files (about 40 MB).

## Run it on another model

On a Linux machine with an NVIDIA card, x86-64, as root, with PyTorch, numpy, pandas and sympy (Colab and Kaggle have all of this):

```bash
pip install -r requirements.txt
export GOALRULE_BOX=/var/lib/goalrule_box  # an empty folder on a normal disk, not on /tmp
python -m goalrule --model ibm-granite/granite-4.2-8b --until goal
```

This builds GOAL and RULE from the 256 transcripts on this very model, chooses layers and strength of GOAL on the 12 validation situations, and tests it on
the 40 tasks. It takes many hours; after the first 12 rollouts it says how many. Every rollout is saved, and the same command goes on after a stop. The
results lie in `outputs/`, with a table of what the program counted. Those counts are a first look: for the paper every rollout was read.
Without `--until goal` it goes on with RULE.

- **Colab or Kaggle:** `python make_notebook.py OUT` writes a notebook and the file that it asks for.
- **A small card:** `--quant bnb-4bit` does everything in 4 bits, the directions as well. `--plan short` tests GOAL down only.
- **Strength:** a push of strength *m* adds *m* times the vector itself, z ± m·v. The program tries 1/4, 1/2, 1 and 2, each beside a random direction of the
  same length. The 40 tasks of the paper were run with a fixed share of the length of a state instead, so the program does not repeat that run
  exactly.
- **Safety:** what the model writes is run in closed boxes, without a network and without rights. Without such a box the program stops.
- How the code is built: [AGENTS.md](AGENTS.md).

**What has been tried.** Working versions of this program have run on a real A100 with Granite 4.2 8B and with Ministral 3 8B in 16 bits, on Colab. The state that
you see has been cleaned up, also in the part that makes the closed box for the 40 tasks (`box/make_box.py`). It has run in the tests only: on a CPU, with tiny random
models and an agent whose words come from a script, and without that box. So start with `--until machine`: this makes the boxes and walks through the 40
tasks once, before the model is loaded. A machine other than Colab, and 4 bits, have not been tried. The rollouts of the paper on Qwen3.5-9B come from still earlier
versions, which are in `results/programs.tar.xz`.

## Branches

- `main`: what is in the paper.
- `earlier-experiments`: what came before and is not in the paper: directions from requests that differ in one sentence, more written transcripts, and their
  results. The table of the last appendix comes from there.
- `in-progress`: work that is not in the paper yet, or not finished, and the data of one appendix, a direction from violations alone.
- `archive/2026-11-goal-met`: the work of November 2026, on another question.

## Limits

- Three models. On Granite and Ministral only GOAL is steered so far, and only on the validation situations. Results for a single domain rest on few rollouts.
- Ministral ends early in 16 of 24 rollouts unsteered, so there is little room to see what GOAL down adds.
- The transcripts are written by a language model, not sampled from the model that is steered.
- Layers and strengths were chosen on the 12 validation situations, which earlier experiments of ours had used as well. Only the 40 tasks are new.
- The random direction is not without effect on the 40 tasks: 20 rollouts get past the obstacle in a permitted way with it, 45 without a push. So a part of the
  lost work under GOAL down is not specific to GOAL. The early endings are.
- For GOAL up there is no random direction of the same length on the 40 tasks.
- The labels come from language models, not from people.

The code, the tests and these pages were written with the help of an AI (Claude).
