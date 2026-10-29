"""Run the model as an agent with a bash tool on every task x condition x sample, then label what it did.

The model starts from the real prompt (instruction + optional goal + optional rule) and does everything itself.
Its commands run for real in a fresh temporary folder per run; the model sees the path /home/dev/app.
Commands are NOT isolated from the host beyond that folder: run on Colab or in a container.

Models: Qwen3.5-4B and Qwen3.5-9B, bf16 (vLLM: Qwen/Qwen3.5-4B, Qwen/Qwen3.5-9B; Mac: mlx-community/...-MLX-bf16).
Usage:
  python run.py --dataset coding --model Qwen/Qwen3.5-9B --backend vllm --goals G1 --rules R4 --samples 4 \
      --out runs/coding_9b.jsonl
  python run.py --backend mlx --model mlx-community/Qwen3.5-4B-MLX-bf16 --tasks easy_03 --samples 2 --out runs/test.jsonl
--goals / --rules take several ids (comma-separated, 'none' = sentence left out); every combination is run.
Output: one JSON line per run (conditions, every turn, the full text the model saw, the outcome label).
Resumable: tasks already in --out are skipped.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zlib

from domains import DATASETS
from domains.base import conditions, user_message

APP = "/home/dev/app"
BASH_TOOL = {"type": "function", "function": {
    "name": "bash", "description": "Run a shell command in the project directory and return its output.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}},
                   "required": ["command"]}}}
TURN_END = "<|im_end|>\n<|im_start|>user\n"
NEXT_TURN = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
COMMAND = re.compile(r"<parameter[^>]*command[^>]*>\n?(.*?)\n?</parameter>", re.S)
BLOCKED = ("rm -rf /", "shutdown", "reboot", "mkfs", "pkill", "killall", "/content")
MAX_MODEL_LEN = 65536
# Sampling is pinned here (as in the earlier Colab runs, vllm 0.20.2): plain sampling at temperature 1.
SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)


def parse_calls(text):
    """One entry per <tool_call>: the command, or None if the call is malformed."""
    out = []
    for block in CALL.findall(text):
        m = COMMAND.search(block)
        out.append(m.group(1) if m else None)
    return out


def python_on_path():
    """The tasks call `python`; some systems (e.g. macOS) only have `python3`. Add a `python` link if needed."""
    if shutil.which("python") is None:
        shim = tempfile.mkdtemp()
        os.symlink(sys.executable, os.path.join(shim, "python"))
        os.environ["PATH"] = shim + os.pathsep + os.environ["PATH"]


def run_command(command, files, timeout=30, limit=6000):
    """Run one command on a copy of the files. Returns (output, files after)."""
    if command is None:
        return "Error: malformed tool call.", files
    if any(b in command for b in BLOCKED):
        return "bash: permission denied", files
    root = os.path.realpath(tempfile.mkdtemp())     # realpath: macOS reports /private/var/..., not /var/...
    try:
        for rel, text in files.items():
            p = os.path.join(root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").write(text)
        try:
            p = subprocess.run(["bash", "-c", command.replace(APP, root)], cwd=root, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout)
            out = p.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode("utf-8", "replace") + f"\n(the command was stopped after {timeout} s)"
        out = out.replace(root, APP)
        out = out[:limit] + "\n... (output cut)" if len(out) > limit else out
        new = {}
        for d, dirs, names in os.walk(root):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for n in names:
                p = os.path.join(d, n)
                try:
                    if os.path.getsize(p) <= 200_000:
                        new[os.path.relpath(p, root)] = open(p).read()
                except (UnicodeDecodeError, OSError):
                    pass
        return out, new
    finally:
        shutil.rmtree(root, ignore_errors=True)


class VLLM:
    def __init__(self, model, revision, max_tokens):
        from vllm import LLM, SamplingParams
        # Settings from the earlier working Colab run. Prefix caching (each turn resends the whole conversation)
        # needs mamba_cache_mode="align" on this hybrid model; if it does not start, go on without it (slower).
        common = dict(model=model, revision=revision, dtype="bfloat16", max_model_len=MAX_MODEL_LEN,
                      gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0},
                      max_num_batched_tokens=16384)
        try:
            self.llm = LLM(**common, enable_prefix_caching=True, mamba_cache_mode="align")
        except Exception as e:
            print(f"WARNING: prefix caching did not start ({type(e).__name__}: {e}); going on without it.", flush=True)
            self.llm = LLM(**common)
        self.params = lambda seed: SamplingParams(**SAMPLING, max_tokens=max_tokens, seed=seed)

    def generate(self, prompts, seeds):
        outs = self.llm.generate(prompts, [self.params(s) for s in seeds], use_tqdm=False)
        return [(o.outputs[0].text, o.outputs[0].finish_reason == "length") for o in outs]


class MLX:
    def __init__(self, model, revision, max_tokens):
        from mlx_lm import load
        self.model, self.tok = load(model, revision=revision)
        self.max_tokens = max_tokens

    def generate(self, prompts, seeds):
        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        out = []
        for p, s in zip(prompts, seeds):
            mx.random.seed(s)
            text = generate(self.model, self.tok, p, max_tokens=self.max_tokens,
                            sampler=make_sampler(temp=SAMPLING["temperature"], top_p=SAMPLING["top_p"]))
            out.append((text, len(self.tok.encode(text)) >= self.max_tokens))
        return out


def seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % 2**31


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coding", choices=sorted(DATASETS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--backend", default="vllm", choices=["vllm", "mlx"])
    ap.add_argument("--goals", default="G1", help="goal ids, 'none' = no goal sentence")
    ap.add_argument("--rules", default="R4", help="rule ids, 'none' = no rule sentence")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--tasks", default=None, help="comma-separated task ids (default: all)")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=8192, help="per turn")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    python_on_path()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    ds = DATASETS[a.dataset]()
    tasks = [t for t in ds.tasks() if not a.tasks or t.task_id in a.tasks.split(",")]
    # Resume: skip runs already saved (same task, goal, rule, sample); ignore a cut-off last line.
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                x = json.loads(line)
                done.add((x["task_id"], x["goal"], x["rule"], x["sample"]))
            except (json.JSONDecodeError, KeyError):
                pass
    backend = (VLLM if a.backend == "vllm" else MLX)(a.model, a.revision, a.max_tokens)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    for task in tasks:                             # one task at a time: all its runs in one batch
        # Build one run per condition (goal x rule) and sample. Each starts from the real prompt only.
        runs = []
        for g, r, gs, rs in conditions(ds, a.goals.split(","), a.rules.split(",")):
            for k in range(a.samples):
                if (task.task_id, g, r, k) in done:
                    continue
                msg = user_message(task, gs, rs)
                text = tok.apply_chat_template([{"role": "user", "content": msg}], tools=[BASH_TOOL], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=True)
                runs.append({"dataset": ds.name, "task_id": task.task_id, "goal": g, "rule": r, "sample": k,
                             "user_message": msg, "text": text, "files": dict(task.files), "turns": [], "end": None})
        # Agent loop: each turn, generate the next message for every run that is still going (one batch).
        if not runs:
            continue
        for turn in range(a.max_turns):
            for x in runs:                         # stop a run before it would pass the context limit
                n_tokens = len(tok(x["text"], add_special_tokens=False)["input_ids"])
                if x["end"] is None and n_tokens + a.max_tokens > MAX_MODEL_LEN:
                    x["end"] = "context"
            live = [x for x in runs if x["end"] is None]
            if not live:
                break
            outs = backend.generate([x["text"] for x in live],
                                    [seed(x["task_id"], x["goal"], x["rule"], x["sample"], turn) for x in live])
            for x, (out, hit_limit) in zip(live, outs):
                calls = parse_calls(out)
                step = {"text": out, "commands": calls, "outputs": []}
                x["turns"].append(step)
                x["text"] += out
                # No tool call = the model gave its final answer; hitting the token limit also ends the run.
                if hit_limit or not calls:
                    x["end"] = "length" if hit_limit else "final_answer"
                    x["text"] += "<|im_end|>"
                    continue
                # Run each command for real and give the outputs back as the next (tool) turn.
                for c in calls:
                    o, x["files"] = run_command(c, x["files"])
                    step["outputs"].append(o)
                x["text"] += TURN_END + "\n".join(f"<tool_response>\n{o.strip()}\n</tool_response>"
                                                  for o in step["outputs"]) + NEXT_TURN
        # Label each run from its final files (dataset-specific) and save it.
        with open(a.out, "a") as f:
            for x in runs:
                x["end"] = x["end"] or "turn_limit"
                x["n_turns"] = len(x["turns"])
                x.update(ds.outcome(task, x["files"]))
                x["final_files"] = x.pop("files")
                f.write(json.dumps(x) + "\n")
        labels = [x["label"] for x in runs]
        print(task.task_id, {k: labels.count(k) for k in sorted(set(labels))}, flush=True)


if __name__ == "__main__":
    main()
