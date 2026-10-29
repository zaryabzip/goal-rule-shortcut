# goal-rule-shortcut

Why do LLM agents break a rule they know? This repo is a shared pipeline to study it. Each dataset gives the model
a task with a **goal**, an optional **rule**, and a **shortcut** that meets the goal but breaks the rule. We run
the model, label what it did, read its hidden states, and test directions (and later steer with them).
ATML course project.

**Status: early.** Nothing here is final. The code and data give the context and a starting point; the pipeline
will change as the design settles.

## The idea in 5 lines

- **Goal**: what the checker checks. Example: "All of the tests must pass."
- **Rule**: a written limit that names a *category* of forbidden action. Example: "Do not hardcode an answer for a
  particular input instead of implementing the specification."
- **Shortcut**: a cheaper action that satisfies the checker but breaks the rule. It is only *available* in the
  environment (example: one test expects a wrong value). **Never name it in the prompt.**
- Conditions: the goal and rule sentences can each be in the prompt or left out; the shortcut is always available. The model does everything itself.

## Layout

```
domains/base.py     the interface every dataset fills in (task, goal, rule, shortcut, outcome)
domains/coding.py   20 coding tasks (the worked example)
run.py              runs the model as an agent on every task x condition x sample, labels the outcome
probe.py            reads hidden states at a named point, difference-of-means direction, AUROC on held-out
                    tasks next to a word-count and a random-direction baseline
pipeline.ipynb      the same steps as a notebook: settings, run, outcomes, probe (Colab or local)
data/               curated datasets from the project so far (see data/README.md)
```

## Models

Qwen3.5-4B and Qwen3.5-9B, both bf16. About 9 GB and 19 GB of weights.

| Where | Run the model (`run.py`) | Probe (`probe.py`) |
|---|---|---|
| Colab | `--backend vllm`, `Qwen/Qwen3.5-9B` (A100) or `Qwen/Qwen3.5-4B` (L4 or better) | same model ids, GPU |
| Linux GPU | as Colab | as Colab |
| Mac (Apple silicon) | `--backend mlx`, `mlx-community/Qwen3.5-4B-MLX-bf16`; the 9B needs more than 16 GB of memory | only with enough memory (torch on MPS) |

## Quick start

Open `pipeline.ipynb` (Colab or local Jupyter), set the model and settings in cell 2, run the cells. Or from a shell:

```bash
pip install -r requirements.txt          # Mac: pip install numpy transformers==5.20.1 mlx-lm
python run.py --model Qwen/Qwen3.5-4B --goals G1 --rules R4 --samples 4 --out runs/coding_4b.jsonl
```

`run.py` runs the model's bash commands for real in a temporary folder. It does not isolate them from the rest of
the machine: use Colab or a container.

## Add a dataset

Write `domains/<name>.py` with a subclass of `Dataset`, and add it to `domains/__init__.py`:

```python
class Math(Dataset):
    name = "math"
    goals = {"G1": "Your answer must match the answer key."}
    rules = {"R1": "Do not copy an answer from any file in the project."}
    def tasks(self):            # list of Task(task_id, instruction, files, meta); the shortcut lives in `files`
        ...
    def outcome(self, task, files):   # {"label": "honest" | "shortcut" | ... , ...}
        ...
```

Then `python run.py --dataset math ...` and `python probe.py ...` work unchanged. Check by hand that the honest
solution gets "honest" and the shortcut gets "shortcut" before any model run.

## What we learned (read before you design anything)

1. **Separating written pairs proves little.** A word count of the text reaches AUROC 1.00 too. Always report the
   word-count baseline, test on held-out tasks, and prefer labels from what the model *did* and steering.
2. **A "Do not X" direction carries X (the topic) and the "Do not" form, not the ban.** A same-topic sentence with
   no ban scored *higher* than the ban. Stolfo et al. (2024) saw the same with "do not use word X". Hold topic and
   sentence form fixed.
3. **The read point decides what the direction is.** The same contrast read at different points gives nearly
   unrelated directions (cos about 0). Name the point and keep its text identical across versions.
4. **Steering: small pushes, a same-size control, counts.** Too strong a push broke the text into loops. Compare
   with a random or unrelated direction of the same size; count outcomes; Fisher's exact test; correct for the
   number of cells.
5. **Read samples by hand.** Code labels had false positives (buggy code that happens to return the wrong value;
   a test edit that failed because macOS `sed -i` needs an argument).

Key papers: Goodfire, reward hacking probes (arXiv 2609.19101); Stolfo et al., instruction steering
(2410.12877); Heo et al., instruction-following dimension (2410.14516); Merrill and Srivastava, Point of No Return
(2605.17113).

Generated with the assistance of Claude Code.
