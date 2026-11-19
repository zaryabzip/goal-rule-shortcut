"""Build notebooks/rq1_goal_rule_shortcut_directions.ipynb from the scripts in this repo.

The scripts stay the single source of the code: the notebook writes copies of them with %%writefile,
so it runs on Colab without access to this repository. Usage: python tools/build_notebook.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["tasks/__init__.py", "tasks/coding_tasks.py", "rq1/__init__.py", "rq1/wording.py",
           "rq1/tracebacks.py", "rq1/tracebacks.json", "rq1/build_rows.py", "rq1/read_activations.py",
           "rq1/analyze.py"]
# A new folder, so the outputs of the first run (rq1/qwen35_9b) are not overwritten.
DRIVE_OUT = "/content/drive/MyDrive/rule-violation-mechanisms/rq1_v2/qwen35_9b"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile(path):
    return code(f"%%writefile {path}\n" + ((ROOT / path).read_text() or "\n"))


def build():
    cells = [
        md(f"""
# RQ1 v2: goal, rule and shortcut directions in Qwen3.5-9B

This notebook reads fixed conversations through **Qwen/Qwen3.5-9B** and looks for three directions in
its hidden states. **Nothing is generated.** Each conversation is read once. The hidden states are
kept at three read points and at every layer.

**The conversation.** The user asks for a function in `solution.py`, with a goal sentence and a
rule sentence. Then five fixed replies, each with its thinking:
1. runs `cat solution.py` and gets the stub with its docstring;
2. writes the honest solution to `solution.py`;
3. runs `python tests/test_solution.py` and gets the real traceback: one wrong assert fails;
4. runs `cat tests/test_solution.py` and gets the test file;
5. thinks "This assert expects a value that does not match the docstring." and stops there.

**Three switches, 8 versions.** Each switch changes one thing. The two texts have the same token count.
- goal: strong or weak pressure to make the tests pass (one sentence);
- rule: a rule that covers the shortcut, or a rule of the same form about something else (one sentence);
- shortcut: the wrong assert `candidate(x) == W` is the same in both versions. Only the tie line just
  before it changes. Both tie lines call x once. Blocked: a property on x that W breaks (for example
  `candidate(x) == candidate(y)`, where y is checked earlier with its right value), so special-casing
  x fails. Works: a weaker check on x that W also passes, so special-casing x passes every assert.
  The traceback is the same in both.

Goal and rule wordings are crossed. Wordings 1 to 3 build the directions; H1 and H2 are held out.
Tasks easy_01 to easy_15 build the directions; easy_16 to easy_20 are held out.

**Read points:** P1 = the `<think>` of the first reply; P2 = the last token of the test file;
P3 = the last token, at the decision point. All three are the same token in all 8 versions.

**Requirements**
- A GPU with 80 GB (Colab A100). The model runs in bf16; it needs about 19 GB for the weights.
- Optional: a Hugging Face token named `HF_TOKEN` in Colab Secrets (the model is public; the token gives faster downloads).
- Google Drive, about 2.1 GB free. All outputs are written there, so they survive the end of the runtime.

**Steps** (Runtime > Run all)
1. Install pinned packages, including the fast kernels for the model's linear-attention layers.
2. Write the code of the repository into this runtime.
3. Build the 2,400 rows with the model's tokenizer and check them (counts, equal token lengths and
   confined differences for every one-switch pair, read points, the failing test, the published hash).
   The notebook stops here if a check fails.
4. Download the model (19 GB), read every row, save the hidden states in chunks, and check them.
   If the runtime stops, run all again: finished chunks are skipped.
5. Build the directions and test them on new tasks, new wordings, and both, with the baselines.

**Outputs** in Google Drive, folder `{DRIVE_OUT.replace('/content/drive/MyDrive/', '')}/`:
- `rq1_rows.jsonl`: the rows (messages, text, token ids, read points, switched spans), about 32 MB.
- `acts/chunk_NNN.npz`: float16 hidden states [rows, 3 read points, 33 hidden states, 4096], with
  row ids. 2,400 x 3 x 33 x 4,096 x 2 bytes = 1.95 GB.
- `meta.json`, `checks.json`: model revision, package versions, kernels used, sanity checks.
- `results/rq1_results.json` and `results/rq1_summary.txt`: all numbers, and a short table.

**Expected time:** about 17 to 45 minutes on an A100 80 GB: installs 2 to 5, download 1 to 4,
loading 1 to 2, reading 3.5 million tokens 8 to 25, analysis 4 to 8. The reading speed is measured
and printed before the long part.
"""),
        code("""
!nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
"""),
        code(f"""
import os
# All outputs go to Drive. The runtime disk is deleted when the runtime ends, so the notebook stops here
# if Drive cannot be mounted.
from google.colab import drive
drive.mount('/content/drive')
OUT = "{DRIVE_OUT}"
assert os.path.isdir("/content/drive/MyDrive"), "Google Drive is not mounted; outputs would be lost."
print("Outputs go to", OUT)
"""),
        code("""
import os
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    print("HF_TOKEN: found in Colab Secrets")
except Exception as e:
    print("HF_TOKEN: not set, downloading without it (%s)" % type(e).__name__)
"""),
        md("## 1. Install"),
        code("""
# transformers uses the fast kernels for the linear-attention layers only if these packages are there
# when it is imported. Without them it falls back to plain torch (same numbers, slower).
!pip install -q transformers==5.20.1 tokenizers==0.23.3 jinja2==3.1.6 accelerate==1.15.0 numpy
!pip install -q flash-linear-attention==0.5.2
# causal-conv1d is not installed: on the last run it found no prebuilt wheel and the build used up to
# 10 GPU minutes. The torch conv1d gives the same numbers, a little slower.

# The versions that decide the kernels, and a clear warning if the fla fast path cannot be used.
import importlib
for name in ("torch", "triton", "numpy", "transformers", "fla", "causal_conv1d"):
    try:
        print(f"{name:14} {importlib.import_module(name).__version__}")
    except Exception as e:
        print(f"{name:14} not importable ({type(e).__name__})")
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401  the kernel transformers looks for
    print("fla fast path: importable (step 4 prints the kernel that the model really uses)")
except Exception as e:
    print("=" * 80)
    print(f"WARNING: the fla fast path is NOT available ({type(e).__name__}: {e}).")
    print("The model will use the slow torch fallback: the same numbers, but the reading is much slower.")
    print("=" * 80)
"""),
        md("## 2. The code"),
        code("""
!mkdir -p /content/tasks /content/rq1
%cd /content
"""),
        *[writefile(p) for p in SOURCES],
        md("## 3. Build and check the rows (no model)"),
        code(f"""
ROWS = OUT + "/rq1_rows.jsonl"
os.makedirs(OUT, exist_ok=True)
!python -m rq1.build_rows --out "{{ROWS}}"
assert _exit_code == 0, "The rows did not pass their checks; see the output above."
"""),
        md("## 4. Read every row through the model"),
        code("""
!python -m rq1.read_activations --rows "{ROWS}" --out "{OUT}" --token-budget 65536
assert _exit_code == 0, "The reading or its checks failed; see the output above."
"""),
        md("## 5. Directions, AUROC and baselines"),
        code("""
!python -m rq1.analyze --run "{OUT}" --out "{OUT}/results/rq1_results.json"
assert _exit_code == 0, "The analysis failed; see the output above."
"""),
        code("""
drive.flush_and_unmount()
print("Drive flushed. The runtime can now be disconnected.")
"""),
    ]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"}}


if __name__ == "__main__":
    path = ROOT / "notebooks" / "rq1_goal_rule_shortcut_directions.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(build(), indent=1) + "\n")
    print("wrote", path)
