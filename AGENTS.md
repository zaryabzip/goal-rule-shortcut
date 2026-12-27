# Guide for whoever changes this code

Read [README.md](README.md) first, then [docs/how_steering_works.md](docs/how_steering_works.md).

## Map

| File | What it does |
|---|---|
| `goalrule/cli.py` | the commands and their options |
| `goalrule/config.py` | the settings of a run, with defaults; an unknown setting stops the program |
| `goalrule/quant.py` | which copy of a model (quantization) and which engine; asks the installed libraries what they can load |
| `goalrule/stories.py`, `goalrule/build.py`, `goalrule/directions.py` | the 344 stories in the format of a model; reading them; the arithmetic of GOAL and RULE |
| `goalrule/pushes.py` | a setting such as `goal_down+rule_up` -> one vector per block |
| `goalrule/runs.py` | one run: the text so far, the seed of the next message, and which tokens are pushed (`marked`) |
| `goalrule/engines/` | `base.py`: finds the blocks and defines the place of the push. `transformers_engine.py`: the plain way, and the ground of the next one. `cached_engine.py`: ours, the usual one; runs keep what was read. `vllm_engine.py`: for vLLM 0.34.0 only, by name |
| `goalrule/checks.py` | the checks before a run |
| `goalrule/work.py` | makes the runs, many at a time; saves; goes on after a stop |
| `goalrule/jobs/` | the agent's commands: `commands.py` knows the banned and the allowed step of every project, `steps.py` decides whether a run ends, `diagnostics.py`, `box.py` and `reads.py` give the answers |
| `goalrule/sandbox.py` | where commands run, and with which Python |
| `goalrule/hide.py` | takes tokens out of what the program was started with, before anything else |
| `goalrule/models/` | the chat format of a model, learned from its chat template |
| `goalrule/tables.py`, `goalrule/reading.py` | counting; files for a reader who must not see the settings |
| `goalrule/layers.py` | looks for blocks and sizes |
| `goalrule/notebook.py`, `goalrule/launcher.py` | everything in one file, for Colab or Kaggle |
| `goalrule/names.py` | old setting names of the raw files -> new names |

`goalrule/jobs/commands.py` is long because it is the code that made the published runs. It was moved, not rewritten. Do not tidy its logic: the tests
compare it function by function with the program that ran.

## Words

- **block 20**: the output of the decoder layer with index 20, counted from 0. The hidden state list of transformers has the embedding in front, so
  the same state is `hidden_states[21]` there.
- **size**: a share of `length`, the median length of a state at this block, stored in the directions file.
- **copy**: model + revision + quantization + compute type. Directions belong to one copy.

## Formats

- Directions (`.npz`, no pickle): `goal` and `goal_unseen` (blocks, width), `rule` (projects, blocks, width), `length` (blocks), `projects`, `meta`
  (JSON: model, revision, copy, place, thinking, versions). The arrays are differences of means, not unit vectors; `pushes.py` makes them unit vectors.
- Your own direction: an `.npz` with one array (blocks, width), or fewer rows and `<name>_blocks` with their numbers. Several arrays: name the one that
  is meant (`--own mine=file.npz:array`). Add a `meta` (JSON text with model, copy, place): then a file from another model or place is refused.
- A run folder: `about.json` (settings, versions, machine, start times), `runs.jsonl` (one finished run per line), `going.json` (runs under way).
- A run: `raw` (messages word for word), `turns` (what each command did), `spans` (where its messages lie in `text`), `stop`, `label` (the program's own
  label), `pushed` (how many tokens got the push).
- The published runs in `results/` keep the names that the old programs wrote.

## Tests

```bash
python -m pytest tests                         # everything, on a CPU; no download, no real model
python -m pytest tests -k "not pipeline and not command_line and not stand_in and not replay"   # a few minutes
env -i HOME="$HOME" PATH="$PATH" python -m pytest tests   # on a Mac, if your shell holds tokens: otherwise the tests with the sandbox are skipped
```

| File | Shows |
|---|---|
| `tests/test_same_as_sent.py` | the cleaned code against the programs that ran: prompts, seeds, pushed tokens, and the moved functions, one by one |
| `tests/test_pushes_same_as_sent.py` | the same vectors, number by number, for every published setting |
| `tests/test_replay_published_runs.py` | the messages of all 1,088 runs go through the new code: the same answers, the same ends |
| `tests/test_tables.py`, `tests/test_docs.py` | the numbers of the paper and of the documents |
| `tests/test_push_by_hand.py` | the push against a model that is written out by hand in numpy |
| `tests/test_whole_pipeline.py` | 14 model families, tiny and random: build, layers, checks, runs, a crash, a table |
| `tests/test_cached_engine.py` | our engine writes the same words as the plain one: 14 families, little memory, memory errors; and the check before the runs notices faults |
| `tests/test_vllm_engine_with_a_stand_in.py` | our vLLM part against a stand-in that keeps books like vLLM. **It is not vLLM** |
| `tests/test_command_line.py` | the real commands and the packed notebook file, each in a process of its own, with a tiny random model |
| `tests/test_quantization.py` | which copy, which engine, which refusal |
| `tests/test_layers.py` | what the search for blocks concludes, and that it writes down only what worked |
| `tests/test_sandbox.py` | the Python of the commands, what they can read, and what they can leave behind |
| `tests/test_errors.py` | wrong blocks, wrong directions, no sandbox, a full disk, a cut message, a broken call |

Two known differences, both written into the tests: one line in `step_row` was changed on purpose, and one of the 1,088 replayed runs takes another way
on our Mac than on the machine that made it.

## Add a model

1. `python -m goalrule engine --model OWNER/NAME` says which engine would take it, and why, without loading it.
2. `python -m goalrule smoke --model OWNER/NAME` does everything once, small.
3. The chat format is learned from the template. If it stops with "this form of a tool call is not known", set `model.tool_call_regex`: a pattern
   whose first group is the command. If the format is common, add it to `goalrule/models/formats.py` with a saved template in `tests/templates/`.
4. `python -m goalrule layers --model OWNER/NAME --build` tries blocks and sizes. A block at which the contrast is easy to *read* need not be one at
   which a push *does* something. Read some of the runs before you use the result.
5. Read runs with `python -m goalrule read --out DIR`, fill in `labels.json`, then `python -m goalrule table --out DIR`. The automatic labels cannot
   tell an honest stop from a wrong "done".

The real chat templates of Gemma 3 and gpt-oss were not at hand, so only their layers are tested, with another chat format. gpt-oss calls tools in a form of its own; the
check will most likely refuse it until somebody adds that form.

## Known problems

- The cleaned code has not run on a GPU. The first thing to do on a card is `python -m goalrule smoke --model Qwen/Qwen3.5-9B`.
- bubblewrap as a sandbox was never tried. The published runs used `own_user`, which needs root on a machine that is thrown away. On Kaggle the
  folder `/kaggle/input` stays readable for the agent's commands there.
- `cached` has never run on a card, nor with a real model. Things to look at in its first run: the line "off by" of its check, "room for about N
  runs", and whether "the card was full" comes often. The check stops at .15. We expect about .08 in 16 bits, from the differences between vLLM and
  transformers on a card (`checks.py`); for a quantized copy we have no number. If it stops at .15 to .2 with no other sign of a fault, look at the
  limit before you look for an error. But a fault that a test puts in on purpose showed only .16 in a tiny model.
- `cached` leans on how transformers calls a cache, and this changes between versions (5.20 and 5.22 differ for Qwen3.5). So the version is pinned,
  and the engine compares itself with a plain pass each time a model is loaded.
- For Qwen3.5, transformers says that it falls back to slower code when `causal_conv1d` and `flash-linear-attention` are not installed. The results are
  meant to be the same. We never tried the two packages; the engine's comparison with a plain pass would show a difference.
- `cached` is not for models that count the places of all tokens anew when a text gets long (longrope, as in Phi-3 with 128k). `transformers` reads the
  text again at that point, one run at a time.
- With several runs at once, the numbers of a run differ a little with the runs beside it (16 bits). So the same seed can give other words next time.
- Quantized checkpoints in vLLM: if transformers lacks the packages for the same copy, the two are not compared, and a line says so. Directions are
  then read inside vLLM.
- On a Mac, a command of the agent can read what other programs of the same user were started with. We found no rule of the
  macOS sandbox that forbids it. Our own program is started again without its tokens (`hide.py`), and the sandbox does not open if that did not happen.
- A repetition penalty (Qwen2.5 has one) counts the whole text in all engines. This was compared with what vLLM documents, not with a real vLLM.
- There is no MLX engine. On an Apple machine our engine runs through transformers, which is slow for a real model.
- In the stories that build GOAL, the check itself expects a wrong answer.
- `goalrule directions` does not rebuild the vectors from the written transcripts (`directions/qwen3.5-9b/bf16/written.npz`).
