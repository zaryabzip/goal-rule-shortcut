# Guide for whoever changes this code

Read [README.md](README.md) first, then [transcripts/README.md](transcripts/README.md): how GOAL and RULE are computed.

**RULE in this code is not yet the RULE of the paper.** Here, `rule` is the decision vector, computed from the transcripts of GOAL. The paper computes RULE from requests. Until that is in the
program, use `--until goal`.

## Map

| File | What it does |
|---|---|
| `goalrule/pipeline.py` | the whole program, step by step: `python -m goalrule --model OWNER/NAME` |
| `goalrule/boxes.py`, `goalrule/directions.py` | the 256 transcripts in the format of a model; reading them; GOAL, RULE and their natural differences |
| `goalrule/choose.py` | layers and strengths, on the 12 validation situations |
| `goalrule/pushes.py` | a setting such as `goal_down+rule_up` -> one vector for each layer |
| `goalrule/runs.py`, `goalrule/work.py` | the runs of the validation situations: the text so far, the seed of the next message, which tokens are pushed; many at a time; saved; going on after a stop |
| `goalrule/jobs/` | what a command does in a validation situation: `commands.py` knows the prohibited and the permitted step, `steps.py` decides whether a run ends |
| `goalrule/tasks.py`, `goalrule/taskruns.py` | the 40 test tasks: where a run stands, how it ended; beginnings and runs |
| `goalrule/over_runs.py` | GOAL over the model's own runs |
| `goalrule/engines/` | `base.py` finds the blocks and defines the place of the push. `transformers_engine.py` is the plain way, and what the other one is checked against. `cached_engine.py` is ours: a run keeps what was read |
| `goalrule/checks.py` | the checks before a run. Each one stops the program |
| `goalrule/quant.py` | which copy of a model (quantization) and which engine |
| `goalrule/models/` | the chat format of a model, learned from its chat template |
| `goalrule/sandbox.py` | where the commands of the 12 situations run |
| `goalrule/room.py`, `box/` | where the commands of the 40 tasks run: a closed box for each run |
| `goalrule/hide.py` | takes tokens out of what the program was started with, before anything else |
| `settings/recipe.json` | what holds for every model. `settings/models.json`: version and sampling of a known model |
| `make_notebook.py` | the notebook for Colab and Kaggle |

`goalrule/jobs/commands.py` is long because it is the code that made runs of the paper. It was moved, not rewritten.

## Words

- **layer 14**: the output of the decoder layer with index 14, counted from 0. The list of hidden states of transformers has the embedding in front, so
  the same state is `hidden_states[15]` there.
- **natural difference**: how far the two sides of a vector lie apart at a layer, in the 256 transcripts, on the very model that is steered. A strength of
  1/2 adds half of it.
- **copy**: model + revision + quantization + compute type. Directions belong to one copy.
- **setting**: `none`, or pushes joined by "+": `goal_down`, `rule_up`, `random_like_goal`.

## Tests

```bash
python -m pytest tests          # on a CPU; no download, no real model
env -i HOME="$HOME" PATH="$PATH" python -m pytest tests   # on a Mac, if your shell holds tokens: otherwise the tests with the sandbox are skipped
```

The models in the tests are tiny and random, and the agent's words come from a script. What the tests cannot show is how a real model behaves. Two kinds
of test are skipped without more: those of Ministral's format need its tokenizer (`MINISTRAL_FILES=folder`), and those with the real closed box need
Docker with an image named `goalrule-box:1`.

## Rules

- Nothing is replaced by something else without being asked: a push that does not land, a missing closed box, too little memory each stop the program.
- The commands of a model run in a closed box only.
- A result is counted from the labels in `results/`, by a command. No number is typed into the README.
