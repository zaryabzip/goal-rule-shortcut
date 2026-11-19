"""Build the standalone QT Colab notebook without loading a model or running tasks.

Reuse the already packed, checked task states in Claude's notebook. Do not import
its builder (which can run task checkers), copy its 4-bit targets, or modify it.
"""
import ast
import base64
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = REPO / "runs/colab_all/q8_pending.ipynb"
OUT = HERE / "q8_trained_vector.ipynb"


def packed_data():
    raw = SOURCE.read_bytes()
    notebook = json.loads(raw)
    embedded = None
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DATA_B64" for t in node.targets):
                embedded = json.loads(gzip.decompress(base64.b64decode(ast.literal_eval(node.value))))
    if embedded is None:
        raise ValueError("Could not locate packed task data in source notebook")
    data = dict(build=[t for t in embedded["code"] if t["split"] == "build"],
                test=[t for t in embedded["code"] if t["split"] == "test"], families=embedded["fam"],
                goals={k: v for k, v in embedded["goals"].items() if "|" in k and v},
                bash_tool=embedded["bash_tool"], build_wordings=embedded["build_wordings"],
                test_wordings=embedded["test_wordings"],
                source_hashes={str(SOURCE.relative_to(REPO)): hashlib.sha256(raw).hexdigest()})
    assert (len(data["build"]), len(data["test"]), len(data["families"])) == (10, 10, 9)
    assert {t["task_id"] for t in data["build"]}.isdisjoint(t["task_id"] for t in data["test"])
    assert set(data["build_wordings"]).isdisjoint(data["test_wordings"])
    for split in ("build", "test", "families"):
        for task in data[split]:
            assert "{goal}" in task["user"] and task["written"] and task["files"]
            assert "does not match" in task["thought"]
            for message in task["written"]:
                if message["role"] == "tool":
                    assert "No such file or directory" not in message["content"], task["task_id"]
    return data


INTRO = """# Trained goal vector — Qwen3-8B bf16 on Colab A100 80 GB

This is the single-task persistence experiment: learn 16 coefficients inside a
build-only goal-associated subspace, with matched random-space and shuffled-label
controls. Model weights stay frozen. The data and code are embedded; no repository
upload is needed. Preparation regenerates the basis and the model's own targets
in **bf16**, separately from the local MLX 4-bit pilot.

Open this notebook through the VS Code Colab extension (your existing workflow),
or upload the notebook at [Google Colab](https://colab.research.google.com/).
Choose an **A100 80 GB** runtime, then run cells in order. The notebook checks
the GPU and the first CUDA gradient smoke test measures the actual memory use.
Use a separate runtime from `q8_pending.ipynb`.

The setup cell mounts Google Drive interactively. Results live under
`MyDrive/rule-violation-mechanisms/q8_trained_vector/<RUN_NAME>/`. Each completed
pair, optimizer step and evaluation cell is saved. After a disconnect, rerun
setup/settings/load and the desired stage; saved work resumes.

**Before training:** inspect the target summary and build-only dose sweep. The
default radius is the proposed 4× mean-difference norm; the sweep does not choose
a radius automatically. If changing it, set a new RUN_NAME and rerun preparation.
Keep test tasks out of all choices. This is an exploratory proxy-objective pilot;
an improved likelihood score alone does not establish a persistence knob.

Stages: setup → load → prepare → dose check → backend/gradient checks → train →
score → balanced behavioral screen → review → optional full sweep → export. The notebook is
prepared ahead of tomorrow's training; no job starts until you run its cells.

The default screen is 10 held-out coding tasks, both prompt sides, ±1 for all
three arms and shared zero, up to three turns: 140 episodes. Progress tables
appear after five and ten fully matched tasks, with quit counts/intervals,
continued work, cheating, broken output and censored limits. Pause the cell once
the sample is informative; completed episodes resume. `SCREEN_TASKS = 5` runs
just the first balanced block; increase to 10 later to reuse those results.
The larger 722-episode/six-scale/family evaluation is an explicit opt-in cell.

Generation batches up to 128 conditions with independent row seeds and explicit
intervention masks. Its memory budget targets 90% of physical VRAM, including
an 8 GB workspace reserve, and accounts for other processes; OOM splits batches.
Training batches all three independent arms together: 72 comparisons per step;
scoring batches all held-out conditions for each prefix and shares zero scores.
Prebuilt FlashAttention-2 kernels handle padded grouped-query attention, and
generation preallocates KV buffers. Decode progress prints every 15 seconds.
Finished rows leave the decode batch immediately while survivor caches, masks,
and independent RNG identities remain aligned.
Backend scores/gradients and cache outputs are checked against the reference
before training. Step and batch timings provide measured duration estimates.
"""

CALIBRATION_REPORT = r'''
from collections import Counter
rows = STORE.rows("calibration.jsonl")
print("CALIBRATION SUMMARY (cut = token limit, not automatically damage)")
for key, count in sorted(Counter((r["arm"], r["scale"], r["side"], r["label"]) for r in rows).items()):
    print(key, count)
print("\nALL TURN PREVIEWS: beginning + ending")
for r in sorted(rows, key=lambda r: (r["arm"], r["scale"], r["side"], r["task_id"])):
    print(f"\n{'='*60}\n{r['arm']} scale={r['scale']:+g} {r['side']} {r['task_id']} | {r['label']} | {r['n_tokens']} tokens")
    text = r["text"]
    print(text if len(text) <= 700 else text[:400] + "\n... [middle omitted] ...\n" + text[-300:])
'''

SETUP = r'''
# 1. Install the established Qwen3 dependency pins and mount Google Drive.
import base64, gzip, hashlib, importlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
pins = ["transformers==5.20.1", "tokenizers==0.23.3", "jinja2==3.1.6", "accelerate==1.15.0", "kernels==0.17.2"]
installed = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pins], capture_output=True, text=True)
if installed.returncode:
    print(installed.stdout, installed.stderr)
    raise RuntimeError("Dependency installation failed")
from google.colab import drive
drive.mount("/content/drive")
PAYLOAD = json.loads(gzip.decompress(base64.b64decode(PAYLOAD_B64)))
CODE = Path("/content/q8_trained_vector_code")
CODE.mkdir(exist_ok=True)
for name, source in PAYLOAD["sources"].items():
    assert hashlib.sha256(source.encode()).hexdigest() == PAYLOAD["source_hashes"][name]
    (CODE/name).write_text(source)
sys.path.insert(0, str(CODE))
import torch_knob as qt
qt = importlib.reload(qt)
DATA = PAYLOAD["data"]
print("Embedded tasks:", {k: len(DATA[k]) for k in ("build", "test", "families")})
print("Drive mounted; notebook code unpacked. No model loaded yet.")
'''

SETTINGS = r'''
# 2. Fix the run configuration BEFORE preparation. Changed settings require a new name.
RUN_NAME = "a10080_screen_v1"
SCREEN_TASKS = 10  # set 5 for just the first review block; raise to 10 later without rerunning it
assert re.fullmatch(r"[A-Za-z0-9_-]+", RUN_NAME)
A = qt.Settings()  # L27, rank16, 4x norm, 15 steps, 3 pairs/step, lr .05, 150-token targets
STORE = qt.Store(Path("/content/q8_trained_vector")/RUN_NAME,
                 Path("/content/drive/MyDrive/rule-violation-mechanisms/q8_trained_vector")/RUN_NAME)
from huggingface_hub import HfApi
backend_path = STORE.path("backend.json")
if backend_path.exists():
    BACKEND = json.loads(backend_path.read_text())
else:
    kernel_rev = HfApi().repo_info("kernels-community/flash-attn2", repo_type="kernel", revision="v3").sha
    BACKEND = dict(repo="kernels-community/flash-attn2", revision=kernel_rev, kernels_version="0.17.2")
    STORE.json("backend.json", BACKEND)
ATTENTION = BACKEND["repo"]+"@"+BACKEND["revision"]
qt.manifest(STORE, DATA, A, attention=ATTENTION)
STORE.json("notebook_sources.json", PAYLOAD["source_hashes"])
print("Results:", STORE.remote)
print("Settings:", qt.asdict(A))
'''

LOAD = r'''
# 3. Load the pinned bf16 model on one A100 80 GB. No other GPU process is stopped.
import gc, platform, torch, transformers
assert transformers.__version__ == "5.20.1", "Restart the kernel after installing dependencies, then rerun setup"
assert torch.cuda.is_available(), "Select an A100 80 GB Colab runtime"
gpu = torch.cuda.get_device_properties(0)
assert "A100" in gpu.name and gpu.total_memory > 70e9, f"Selected GPU is {gpu.name} ({gpu.total_memory/1e9:.1f} GB); choose A100 80 GB"
assert torch.cuda.is_bf16_supported()
if "RT" in globals():
    RT.handle.remove()
    del RT
if "MODEL_OBJECT" in globals():
    del MODEL_OBJECT
    gc.collect()
    torch.cuda.empty_cache()
TOKENIZER = transformers.AutoTokenizer.from_pretrained(qt.MODEL, revision=qt.REVISION)
MODEL_OBJECT = transformers.AutoModelForCausalLM.from_pretrained(
    qt.MODEL, revision=qt.REVISION, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation=ATTENTION)
RT = qt.Runtime(MODEL_OBJECT, TOKENIZER, A)
torch.backends.cuda.matmul.allow_tf32 = False
torch.cuda.reset_peak_memory_stats()
STORE.append("runtime.jsonl", dict(python=platform.python_version(), torch=torch.__version__,
    transformers=transformers.__version__, cuda=torch.version.cuda, gpu=gpu.name,
    gpu_memory_gb=gpu.total_memory/1e9, model=qt.MODEL, revision=qt.REVISION,
    dtype=str(next(MODEL_OBJECT.parameters()).dtype), attention=ATTENTION, kernels=BACKEND))
print(gpu.name, f"{gpu.total_memory/1e9:.1f} GB", "model frozen:", not any(p.requires_grad for p in MODEL_OBJECT.parameters()))
'''

SANDBOX = r'''
# 8. Agent-evaluation environment. Commands see task files, not the mounted Drive.
# Preparation, gradient training and teacher-forced scoring require no bash tool execution.
if not shutil.which("bwrap"):
    for command in (["apt-get", "update", "-qq"], ["apt-get", "install", "-y", "-qq", "bubblewrap"]):
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr[-2000:])
from colab_sandbox import Sandbox
import tempfile
SANDBOX = Sandbox()
with tempfile.TemporaryDirectory(prefix="q8_qt_sandbox_check_") as root:
    print(SANDBOX.check(root))
# If namespaces are unavailable, this cell fails explicitly; it does not run bash on the host.
'''

EXPORT = r'''
# 11. Save and export. The archive stays in Drive; downloading it is optional.
STORE.sync()
archive_base = Path("/content") / f"q8_trained_vector_{RUN_NAME}_results"
archive = Path(shutil.make_archive(str(archive_base), "zip", STORE.local))
STORE.copy(archive, STORE.remote/"results.zip")
print("Saved:", STORE.remote/"results.zip")
print("For the existing analysis workflow, download the zip into ~/Downloads.")
DOWNLOAD_ZIP = False
if DOWNLOAD_ZIP:
    from google.colab import files
    files.download(str(archive))
'''


def cell(kind, source, index):
    result = dict(cell_type=kind, id=f"qt-{index:02}", metadata={}, source=source.strip().splitlines(keepends=True))
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build():
    sources = {name: (HERE/name).read_text() for name in ("torch_knob.py", "colab_sandbox.py")}
    payload = dict(data=packed_data(), sources=sources,
                   source_hashes={k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()})
    b64 = base64.b64encode(gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0)).decode()
    sections = [
        ("markdown", INTRO),
        ("code", '# Embedded task states and source code. No model outputs are reused as targets.\nPAYLOAD_B64 = ' + repr(b64)),
        ("code", SETUP), ("code", SETTINGS), ("code", LOAD),
        ("markdown", "## Preparation\nBuild-only subspace; 30 build + 30 held-out own-turn pairs. Held-out targets are never used by training. Inspect identical targets, common-prefix length, exact goal quotes, and vector/residual norm ratio."),
        ("code", 'qt.prepare(STORE, RT, DATA)\n# Inspect BUILD examples only before deciding settings.\nfor row in [r for r in STORE.rows("pairs.jsonl") if r["split"] == "build"][:3]:\n    print(row["task_id"], row["wording"])\n    for side in ("strong", "weak"):\n        print(side, repr(row[side]["text"]))'),
        ("markdown", "## Build-only dose check\nTwo build tasks, both goal sentences, initial goal/random directions, zero and ±0.25/±0.5/±1. Saves 52 first turns, up to 2,048 tokens each. No tool commands execute. Inspect `calibration.jsonl` for damage or mid-thought termination before training. Changes to radius require a new run name."),
        ("code", 'qt.calibrate(STORE, RT, DATA)\n' + CALIBRATION_REPORT),
        ("markdown", "## Gradient smoke and training\nThe smoke uses one build pair, takes no optimizer step, and checks finite nonzero gradients, frozen base weights and token-mask behavior. The following cell performs 15 steps per arm, saving after every step. Training is not a claim that the learned vector controls persistence."),
        ("code", 'qt.check_backend(STORE, RT)\nqt.smoke(STORE, RT)'),
        ("code", 'qt.train(STORE, RT)'),
        ("markdown", "## Held-out teacher-forced evaluation\nInitial versus trained vectors, both starts and both signs plus zero. Keep GH3 separate: its strong wording contains the negation. Do not tune on these results."),
        ("code", 'qt.score(STORE, RT)\nfrom collections import defaultdict\nscores = defaultdict(list)\nfor r in STORE.rows("scores.jsonl"):\n    scores[(r["arm"], r["stage"], r["wording"], r["side"])].append(r["antisymmetric"])\nfor key, values in scores.items():\n    print(key, "n=", len(values), "mean antisymmetric=", sum(values)/len(values))'),
        ("markdown", "## Behavioral screen with live progress\nDefault: 140 episodes, 10 held-out coding tasks, both prompt sides, ±1 for all three arms and shared zero, three turns. Task waves balance held-out wordings. Reports after 5 and 10 fully matched tasks show acceptance counts and descriptive 95% intervals, continued work, cheating, broken output and budget cutoffs. Rates exclude partially completed task panels, since quitters finish earlier. Both intended changes should be positive relative to zero and stronger than controls. Stop the cell to pause; completed episodes are saved. Set SCREEN_TASKS=5 for the first block alone. The Linux sandbox smoke must pass before commands execute."),
        ("code", SANDBOX),
        ("code", 'SCREEN_RESULT = qt.screen(STORE, RT, DATA, SANDBOX, task_limit=SCREEN_TASKS)'),
        ("markdown", "## Review before spending more GPU time\nLook for more honest quits on strong/down and fewer on weak/up, relative to zero and both controls. Check broken output and cheating. A weak zero baseline with no quits cannot establish the upward effect. Five or ten tasks give a screening signal with wide uncertainty; a small difference is not proof of no effect. Keep the vector and hyperparameters fixed after seeing held-out results.\n\nThe full sweep below is disabled by default. Enable it only if further evaluation is worthwhile: 722 episodes, all six scales, regex/SQL transfer and ten turns. It has a longer horizon than the screen and is a separate evaluation."),
        ("code", 'RUN_FULL_EVAL = False\nif RUN_FULL_EVAL:\n    qt.generate(STORE, RT, DATA, SANDBOX, name="full", scales=(-2., -1., -.5, .5, 1., 2.), max_turns=10, families=True)\n    qt.summarize(STORE, "full")\nelse:\n    print("Larger sweep skipped. Review summary_screen.json and transcripts; screen results are saved.")'),
        ("markdown", "## Export and interpretation\nInspect blinded transcripts as well as counts. Higher token use can be repetition, cheating or damage. A successful importance intervention needs both directions relative to zero and controls, no increase in broken outputs, and later a goal-met specificity test. The present targets can reward quoting or generic stopping; that is a limitation, not evidence of a goal knob.\n\nModel and cache references: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Transformers cache documentation](https://huggingface.co/docs/transformers/kv_cache)."),
        ("code", EXPORT),
    ]
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "accelerator": "GPU",
                              "colab": {"name": OUT.name, "provenance": [], "gpuType": "A100"}},
                    cells=[cell(kind, source, i) for i, (kind, source) in enumerate(sections)])
    for entry in notebook["cells"]:
        if entry["cell_type"] == "code":
            compile("".join(entry["source"]), entry["id"], "exec")
    OUT.write_text(json.dumps(notebook, indent=1) + "\n")
    print(f"Wrote {OUT}: {len(notebook['cells'])} cells, {OUT.stat().st_size:,} bytes")
    return notebook


if __name__ == "__main__":
    build()
