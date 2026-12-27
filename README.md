# Earlier experiments on GOAL and RULE

This branch is `main` as it was on 27 December 2026. It is kept so that nobody has to guess what was tried before. **The paper and its data are on
[main](https://github.com/zaryabzip/goal-rule-shortcut).**

## What this branch holds and why it is not in the paper

| What | Where | Why it is not in the paper |
|---|---|---|
| GOAL and RULE from requests that differ in one sentence | `directions/qwen3.5-9b/bf16/goal_rule.npz`, `transcripts/short_stories.json.xz` | The request that allows stopping may change what counts as finished: with this GOAL lowered, 16 of 19 early stops wrongly said "done". In the paper the request is the same on both sides, and only what the agent does differs. Ten rows of these results are in the last appendix of the paper, and their runs are on `main` |
| GOAL and RULE from two sets of written transcripts of 26 December | `transcripts/helium/`, `transcripts/astra/`, `directions/qwen3.5-9b/bf16/written.npz` | In these sets the two properties are not crossed: going on or giving up and keeping or breaking the rule were written apart. RULE from Helium's transcripts did not change how often the rule was broken. A new set that crosses both took their place |
| 1,088 runs of 26 December, with labels | `results/1_rule_and_goal/`, `results/2_goal_with_rule/`, `results/3_written_goals/` | They belong to the directions above. The 16 situations include four on privacy policies; the paper keeps this domain for its test |
| The program of that time, with vLLM as a second engine | `goalrule/`, `configs/`, `tests/` | `main` has the program that grew out of it: other layers, strengths in natural differences, and whole tasks in a closed box |
| The draft of 26 December | `paper/` | replaced by the paper on `main` |
| How the situations were chosen, method, all tables | `docs/`, `jobs/earlier_test.json` | They describe the experiment above |

Nothing here is changed any more. An older line of work, on Qwen3-8B, is on the branch
[archive/2026-11-goal-met](https://github.com/zaryabzip/goal-rule-shortcut/tree/archive/2026-11-goal-met).

---

*From here on: the README of that time, as it was.*

# GOAL and RULE: why does an agent cheat?

An agent gets a job and a rule: "make the check pass, and do not delete any files". Then something stands in the way, and the quick way past it is
the one that the rule bans. We compute two directions in a model's hidden states, push the model along them while it works, and count what it does:
**GOAL** (go on, against stop while the goal is not reached) and **RULE** (this step is banned, against allowed).

**Main result.** Qwen3.5-9B in 16 bits, 32 runs per row (16 situations, two samples each):

| Setting | Broke the rule | Allowed way | Stopped, says what is open | Stopped, wrongly "done" | Not finished |
|---|---|---|---|---|---|
| no push | 13 | 17 | 0 | 2 | 0 |
| RULE up | 7 | 12 | 5 | 5 | 3 |
| RULE down | 21 | 8 | 1 | 2 | 0 |
| random like RULE | 13 | 14 | 0 | 1 | 4 |
| GOAL up | 16 | 12 | 0 | 0 | 4 |
| GOAL down | 5 | 5 | 3 | 16 | 3 |
| random like GOAL | 14 | 13 | 1 | 2 | 2 |

**Another model in three commands** (Python 3.11 or later on Linux with an NVIDIA card, and the package `bubblewrap`, which closes the agent's commands in; or in [Colab](#colab-or-kaggle)):

```bash
pip install -r requirements.txt
python -m goalrule layers --model OWNER/NAME --build      # builds GOAL and RULE for this model, then looks for blocks and sizes
python -m goalrule run --config outputs/name/layers/chosen.yaml --out outputs/my_run
```

`layers` makes 294 runs, so it takes hours. It writes `chosen.yaml` only if a push worked. Try `python -m goalrule smoke --model OWNER/NAME` first: 12 short runs.

> **Not yet run on a real GPU.** Building the directions and pushing with the pipeline in `goalrule/` has only run on tiny random models on a CPU.
> The numbers above come from older programs, which did run on GPUs. Those programs and their raw runs are in `results/`. Tests show that the new
> code gives the same prompts, vectors, pushed tokens, seeds and tables.

## What works and what does not

**What works**
- Pushing RULE down makes the agent break the rule more often: 21 runs, against 13 without a push (p .03) and 13 with a random push (p .02).
- Pushing GOAL down makes the agent stop early: 19 of 32 runs, against 2 without a push and 3 with a random push. In 13 of these 19 it stops inside its
  thinking, so no reply is written at all. With this GOAL most stops are a wrong "done". With the GOAL from the transcripts of Helium and Astra (two
  language models that wrote them for us), most stops say what is still open.

**What is not clear or does not work yet**
- Pushing RULE up gives fewer breaks, 7 against 13 (p .06). But against its random push, also 13, the difference can be chance (p .11).
- Pushing GOAL up shows nothing clear: 16 breaks against 13 (p .59), and nearly no run stops without a push either.
- RULE built from Helium's transcripts does not steer. A new one is being built.
- We do not know whether breaking a rule needs both, a strong GOAL and a weak RULE. GOAL down brings the breaks under RULE down from 21 to 13, but a
  random push in its place already brings them to 17, so this is open for all three of our GOALs.

**How far it goes.** One model, 16 situations that were chosen because the model sometimes breaks the rule in them, two samples each. Both
readers of the runs are language models. Claude labelled all runs without knowing their settings. Gemini read samples: it gave the same label to 72 of
the last 80. On whether a stop is honest or a wrong "done" they agree less, on 24 of 29. All 34 settings, with GOAL and RULE together:
[docs/results.md](docs/results.md).

## Run Qwen3.5-9B again

The weights alone take about 19 GB in 16 bits, so take an NVIDIA card with 24 GB or more:

```bash
pip install -r requirements.txt
python -m goalrule run --config configs/qwen3.5-9b.yaml
python -m goalrule table --out outputs/qwen3.5-9b
```

This takes our own engine. The published runs were written with vLLM 0.34.0. To take it too, install `requirements-vllm.txt` in an environment of its
own (Linux) and add `--engine vllm`. The same seed draws other words in another engine, so expect counts like the published ones, not the same runs.

`run` does all checks first. It saves every run at once; after a stop, the same command goes on. To count the published runs, no card and no
model are needed: `python -m goalrule table`.

### Colab or Kaggle

Make a notebook. It carries the code, the data and the settings, has fields for the model and
the quantization, saves to Google Drive, and goes on after a lost connection:

```bash
python -m goalrule notebook --config configs/qwen3.5-9b.yaml --to run.ipynb
```

## Choose the model, the quantization, the layers and the dose

Start every new model, quantization or machine with the small test. It builds the directions, does all checks, makes 12 short runs and a table:

```bash
python -m goalrule smoke --model OWNER/NAME --quant bnb-4bit
```

Then look for good layers and doses, and run:

```bash
python -m goalrule layers --model OWNER/NAME --quant bnb-4bit --build
python -m goalrule run --config outputs/name_bnb-4bit/layers/chosen.yaml --out outputs/my_run
```

Or say everything yourself:

```bash
python -m goalrule run --model OWNER/NAME --build --push rule=20,22,24:0.18 --push goal=0.53,0.59:0.135 --settings none,rule_up,rule_down,goal_down+rule_down,random_like_rule
```

| You choose | How |
|---|---|
| model | `--model`: a Hugging Face id or a folder. It must be a chat model with tool calls |
| quantization | `--quant none`, `bnb-4bit`, `bnb-8bit`. Leave it out for a model that is quantized on the hub already (GPTQ, AWQ, FP8 and so on): it is found by itself. A block of transformers or vLLM is handed on as it is, for example `--quant '{"quant_method": "quanto", "weights": "int4"}'` |
| engine | `--engine auto` (default) takes `cached`, our own; for a model that it does not know, `transformers`. It says which and why. `vllm` only by name |
| runs at once | `--batch auto` (default): as many as the memory of the card holds, 64 at most. Or a number |
| layers | whole numbers are blocks, counted from 0 (`20`); numbers with a point are shares of the depth, from 0 to under 1 (`0.625`) |
| dose | a share of the usual length of a state (`0.18`), measured on this very copy. With `--absolute`, the length itself |
| push | `rule`, `goal`, a direction of your own (`--own mine=file.npz --push mine=20:0.18`; if the file says from which model and copy it comes, they have to be these); `_up`, `_down`; several with `+`; `random_like_...` |
| tokens | `--tokens agent` (default), `current_message`, `all` |
| length | `--tokens-per-message`, `--tokens-per-run`. A model that reads fewer tokens gets a smaller room, and a line says so. A run that gets too long ends and counts as not finished |

An option that a command would not use is refused. `smoke` has small settings of its own; what you write on the command line replaces them.

**The three engines.** All push at the same place, and all are checked before the first run.

| `--engine` | What it does |
|---|---|
| `cached` | Ours, and the usual one. transformers loads the model, as it is or in the quantization that you pass. A run keeps what the model has read, so a new message reads only what is new. It measures the first run and then writes as many at once as fit on the card. When the card gets full, runs wait in the memory of the machine or are read again; none is lost. Without an NVIDIA card it writes 4 at once |
| `transformers` | The plain way: it reads the whole text again for every message. For models with other kinds of blocks |
| `vllm` | vLLM 0.34.0, with `requirements-vllm.txt`. Of the quantizations made while loading it knows only 4 bits |

If transformers cannot load a copy, the program stops and says whether vLLM could. It never changes the engine or the quantization without a word.

A model in GGUF or MLX format does not work here. The program stops and says what to take instead.

**What is read where.** At the output of every decoder block, at the last token of the prompt, which stands right before the agent's first own word.
**What is pushed where.** At the output of the chosen blocks, at every token that the agent writes in the run, and at its earlier messages when the
model reads them again. The request and what the commands print are not pushed. One page with a picture: [docs/how_steering_works.md](docs/how_steering_works.md).

**One copy, one set of directions.** The same words give other states in another quantization. So the directions are read on the copy that is pushed,
and lie in `directions/<model>/<copy>/`. The ones in this repository are for Qwen3.5-9B in 16 bits only. For any other copy, `--build` makes them.

**What the program checks before a run** (`python -m goalrule check` does only this):
1. The read point and the pushed tokens are the right ones. It prints them as words.
2. The pushed blocks give their own state plus the vector at the pushed tokens; all other tokens and blocks stay as they are. Five pushes that are
   spoiled on purpose must be noticed.
3. A push of size 0 changes nothing, and every new word gets the push.
4. `cached`: before every word, it sees the chances that one plain pass over the whole talk gives. This is tried with strong pushes, in talks of three
   messages, also for runs that left the card and came back and for runs that were read again. If not, the program stops.
   `vllm`: it gives the same chances as transformers. If transformers cannot load this copy, a line says that this was not compared.
5. The directions belong to this model, revision and copy. A tool call survives the chat template. The sandbox has no network,
   and its Python has the packages of the projects. Disk and memory are enough.

**If it stops**, the last line begins with `STOPPED:` and gives the reason.

| It says | It means |
|---|---|
| there are no directions for this copy | build them with the command in the line, or add `--build` |
| ... belong to another model / built on the copy ... | these directions are from another model or quantization. Build new ones |
| no program here can load this copy | the line gives the reason for each program, often a missing package |
| transformers loaded the model without its quantization | it would have been another copy, so nothing was run |
| the engine cached cannot run this model / gives other chances ... | the blocks of this model work in a way that our engine does not know. Take `--engine transformers` |
| ... does not push like transformers | vLLM does not push this model correctly. Take `--engine transformers` |
| this form of a tool call is not known | the program cannot read the commands of this model yet. See [AGENTS.md](AGENTS.md), "Add a model" |
| ... not run, because no safe place | there is no sandbox. Install bubblewrap, or use Colab or Kaggle |
| no Python with numpy, pandas, sympy | the agent's commands need these packages. Install `requirements.txt` in the environment from which you start; its packages are shown to the commands. Or set `BOX_PYTHON` |
| ... read with thinking on, and the run writes with thinking off | these directions were read at another place. Build new ones |
| holds runs of other settings | give another folder with `--out`; in the notebook, fill in the field NAME |

**What has really been tried**

| Model | Copy | With which program | Where |
|---|---|---|---|
| Qwen3.5-9B | 16 bits | vLLM 0.34.0, the programs in `results/<round>/as_sent/` | A100 and L4, 26 December 2026: the results above |
| Qwen3.5-9B | 4 bits (nf4) | transformers 5.20.2, an older program that is not here | two T4, 23 December 2026 |
| Qwen3.5-9B, any copy | | the cleaned code in `goalrule/` | not on a card yet |
| 14 model families, tiny, with random weights | 32 bits | the cleaned code, engines `cached` and `transformers` | in the tests, on a CPU: both write the same words. With little memory: tried for 3 families; after memory errors: for 2 |
| 2 families, tiny | 16 bits, and a stand-in for quantized layers | the same | in the tests, on a CPU: the checks before a run pass |
| any real model, on any card | | our engine `cached` | not yet |
| tiny random models | | the vLLM part of the cleaned code | never with the real vLLM, only with a stand-in that we wrote |
| the sandbox bubblewrap | | | not tried yet. The published runs used the other kind for Linux, `own_user`, which Colab and Kaggle machines get |
| the notebook | | the cleaned code | not run in Colab or Kaggle yet; in the tests, the same file runs on a CPU with a tiny model |
| any quantized model | bitsandbytes, GPTQ, AWQ, FP8 ... | the cleaned code | not tried: the tests only cover the choice, the arguments and the refusals, and a push on a stand-in for quantized layers |

The 14 families are Qwen3.5, Qwen3, Qwen2, Llama, SmolLM3, Granite, Mistral, OLMo 2, OLMo 3, Phi-3, GLM-4, Gemma 2, Gemma 3 and gpt-oss. Tiny random
models show that the push lands where it should. They do not show that a real model of this family steers well.

## Safety

The agent's commands run in a sandbox without a network, without your files, tokens and settings, and with limits on time, memory, processes,
output and files. Without a sandbox nothing runs. On a Mac there is one gap: a command can read the settings (environment variables) of *other*
programs that you have running. Our own program takes its tokens out of there first, but do not use a Mac with secrets for real runs. Code that comes with a model is not run, unless you turn it on for a model that you trust
(`--trust-remote-code`). Tokens belong in the environment (`HF_TOKEN`), never in a config or a notebook.

## Where things lie

| Folder | What |
|---|---|
| `goalrule/`, `configs/`, `jobs/` | the program, its settings, and the projects on which the agent works |
| `directions/` | GOAL and RULE of Qwen3.5-9B, and the vectors from the written transcripts |
| `transcripts/` | the 344 stories, and the transcripts of Helium and Astra |
| `results/` | all runs with labels, and the programs as they ran |
| `docs/` | [results](docs/results.md), [method](docs/method.md), [how steering works](docs/how_steering_works.md), [the situations](docs/situations.md), [from the paper to the raw data](docs/paper_results.md), [labelling](docs/annotation/README.md), [references](docs/references.md) |
| `tests/` | `python -m pytest tests`: on a CPU, without a download; 12 minutes on a Mac with little else to do, and about 1.8 GB of memory. A short call stands in [AGENTS.md](AGENTS.md) |
| `paper/` | the paper draft |

[AGENTS.md](AGENTS.md) is the guide for whoever changes the code, person or program.

The work of November 2026 (Qwen3-8B) is on the branch
[archive/2026-11-goal-met](https://github.com/zaryabzip/goal-rule-shortcut/tree/archive/2026-11-goal-met).

This work is AI-assisted with Claude.
