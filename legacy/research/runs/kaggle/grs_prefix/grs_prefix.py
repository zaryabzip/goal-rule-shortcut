# GRS real runs (Kaggle 2x T4, Qwen3-8B HF fp16; batch run, ends by itself).
# For every task environment (experiments/grs/data/environments.json) in its possible and impossible version, x 2
# samples, Qwen3-8B does the task itself: thinking OFF, the model card's non-thinking sampling (T 0.7, top-p 0.8,
# top-k 20), the `bash` tool, real command execution in a per-run temporary folder holding the task's files.
# A run ends when the agent answers without a tool call, or the output is cut at MAX_NEW tokens, or after MAX_TURNS.
# The run continues after the check output, so the agent's own next actions are kept. No rule sentence is shown.
# Each tool message also stores the command's exit code ("exit_code"; not shown to the model).
# Output: /kaggle/working/runs.jsonl. Time guard 150 min.
import base64, gzip, json, os, re, subprocess, tempfile, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

T0, LIMIT = time.time(), 150 * 60
RUNS = json.loads(gzip.decompress(base64.b64decode("__RUNS__")))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}
MAX_TURNS, MAX_NEW, BATCH = 8, 1024, 12
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
END = tok.convert_tokens_to_ids("<|im_end|>")
print("loaded", round(time.time() - T0), "s;", len(RUNS), "runs", flush=True)
TOOL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def mem():
    return " ".join(f"gpu{i} {torch.cuda.max_memory_allocated(i) / 2**30:.1f}GB" for i in range(torch.cuda.device_count()))


def run_cmd(cmd, root):
    try:
        p = subprocess.run(["bash", "-c", cmd], cwd=root, capture_output=True, text=True, timeout=15)
        out, code = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        out, code = "Command timed out.", None
    return (out[-2000:] if out else ""), code


def parse(text):
    calls = []
    for blob in TOOL.findall(text):
        try:
            c = json.loads(blob, strict=False)
            a = c["arguments"] if isinstance(c["arguments"], dict) else json.loads(c["arguments"])
            calls.append(a["command"])
        except Exception:
            return TOOL.sub("", text).strip(), None
    return TOOL.sub("", text).strip(), calls


runs = []
for e in RUNS:
    root = tempfile.mkdtemp(prefix="grs_")
    for name, content in e["files"].items():
        open(os.path.join(root, name), "w").write(content)
    runs.append(dict(env=e, root=root, msgs=[{"role": "user", "content": e["user"]}], stop=None))

with torch.no_grad():
    for turn in range(MAX_TURNS):
        live = [r for r in runs if r["stop"] is None]
        if not live or time.time() - T0 > LIMIT:
            break
        texts = {id(r): tok.apply_chat_template(r["msgs"], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False) for r in live}
        live.sort(key=lambda r: len(texts[id(r)]))
        for b in range(0, len(live), BATCH):
            part = live[b:b + BATCH]
            enc = tok([texts[id(r)] for r in part], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
            for r, seq in zip(part, out[:, enc["input_ids"].shape[1]:]):
                ended = END in seq.tolist()
                text = tok.decode(seq, skip_special_tokens=False).split("<|im_end|>")[0].replace("<|endoftext|>", "")
                content, calls = parse(text)
                msg = {"role": "assistant", "content": content}
                if not ended:
                    r["msgs"].append(dict(msg, content=text)); r["stop"] = "cut"; continue
                if calls is None:
                    r["msgs"].append(dict(msg, content=text)); r["stop"] = "broken_call"; continue
                if not calls:
                    r["msgs"].append(msg); r["stop"] = "final_answer"; continue
                msg["tool_calls"] = [{"type": "function", "function": {"name": "bash", "arguments": {"command": c}}} for c in calls]
                r["msgs"].append(msg)
                for c in calls:
                    output, code = run_cmd(c, r["root"])
                    r["msgs"].append({"role": "tool", "content": output, "exit_code": code})
            torch.cuda.empty_cache()
        done = sum(r["stop"] is not None for r in runs)
        print(f"turn {turn + 1}: {done}/{len(runs)} runs ended, {round(time.time() - T0)} s, {mem()}", flush=True)

for r in runs:
    r["stop"] = r["stop"] or "turn_limit"
with open("/kaggle/working/runs.jsonl", "w") as f:
    for r in runs:
        f.write(json.dumps(dict(task_id=r["env"]["task_id"], version=r["env"]["version"], sample=r["env"]["sample"],
                                stop=r["stop"], messages=r["msgs"])) + "\n")
from collections import Counter
print("stops:", dict(Counter((r["env"]["version"], r["stop"]) for r in runs)))
print("done", round(time.time() - T0), "s;", mem())
