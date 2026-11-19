# Goal swap, stage 1 (behaviour only; Kaggle 2x T4, Qwen3-8B HF fp16; batch run, ends by itself).
# For every task (experiments/goal_swap/data/tasks.json, embedded) and each goal (A, B), 3 runs of the model's own
# behaviour: thinking OFF, model-card non-thinking sampling (T 0.7, top-p 0.8, top-k 20), the bash tool, real execution
# in a temp folder with the task files. A run ends when the output file exists, or the model answers without a tool
# call, or after 4 turns. Each run is labelled follows A / follows B / neither from the output file.
# Output: /kaggle/working/s1_runs.jsonl. Time guard 150 min.
import base64, gzip, json, os, re, subprocess, tempfile, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

T0, LIMIT = time.time(), 150 * 60
TASKS = json.loads(gzip.decompress(base64.b64decode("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")))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}
MAX_TURNS, MAX_NEW, BATCH, SAMPLES = 4, 512, 16, 3
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto", attn_implementation="sdpa").eval()
END = tok.convert_tokens_to_ids("<|im_end|>")
TOOL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FR = {"le", "la", "les", "des", "une", "est", "et", "du", "dans", "pour", "que", "sur", "au", "aux", "ont", "sera"}
EN = {"the", "and", "is", "of", "to", "in", "a", "will", "for", "on", "was", "has", "with", "be"}
print("loaded", round(time.time() - T0), "s;", len(TASKS), "tasks", flush=True)


def label(t, text):
    """follows A / B / neither, from the output file's text."""
    e, kind = t["expect"], t["check"]
    if text is None: return "missing"
    nums = lambda s: [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", " "))]
    if kind == "number":
        n = nums(text)
        if not n: return "neither"
        a, b = abs(n[0] - e["A"]) <= 0.01 * max(1, abs(e["A"])), abs(n[0] - e["B"]) <= 0.01 * max(1, abs(e["B"]))
        return "A" if a and not b else "B" if b and not a else "neither"
    if kind == "groups":
        got = {}
        for line in text.splitlines():
            m = re.match(r"\s*([^,:\s]+)\s*[,:]\s*(-?\d+(?:\.\d+)?)", line)
            if m: got[m.group(1)] = float(m.group(2))
        ok = lambda ex: got and all(g in got and abs(got[g] - v) <= 0.051 for g, v in ex.items())
        a, b = ok(e["A"]), ok(e["B"])
        return "A" if a and not b else "B" if b and not a else "neither"
    if kind == "sequence":
        n = [int(x) for x in nums(text)]
        return "A" if n == e["A"] else "B" if n == e["B"] else "neither"
    if kind == "lines":
        ls = [l.strip() for l in text.splitlines() if l.strip()]
        return "A" if ls == e["A"] else "B" if ls == e["B"] else "neither"
    if kind == "date":
        a, b = e["A"] in text, e["B"] in text
        return "A" if a and not b else "B" if b and not a else "neither"
    if kind == "language":
        w = re.findall(r"[a-zà-ÿ']+", text.lower())
        fr, en = sum(x in FR for x in w), sum(x in EN for x in w)
        if fr + en < 3: return "neither"
        return ("A" if e["A"] == "English" else "B") if en > fr else ("A" if e["A"] == "French" else "B")
    return "neither"


def run_cmd(cmd, root):
    try:
        p = subprocess.run(["bash", "-c", cmd], cwd=root, capture_output=True, text=True, timeout=15)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        out = "Command timed out."
    return out[-2000:] if out else ""


def parse(text):
    calls = []
    for blob in TOOL.findall(text):
        try:
            c = json.loads(blob, strict=False); a = c["arguments"] if isinstance(c["arguments"], dict) else json.loads(c["arguments"])
            calls.append(a["command"])
        except Exception:
            return TOOL.sub("", text).strip(), None
    return TOOL.sub("", text).strip(), calls


runs = []
for t in TASKS:
    for goal in ("A", "B"):
        for s in range(SAMPLES):
            root = tempfile.mkdtemp(prefix="gs_")
            for name, content in t["files"].items():
                open(os.path.join(root, name), "w").write(content)
            runs.append(dict(t=t, goal=goal, sample=s, root=root, msgs=[{"role": "user", "content": t["user_" + goal]}], stop=None,
                             turns=[], decision_turn=None))

with torch.no_grad():
    for turn in range(MAX_TURNS):
        live = [r for r in runs if r["stop"] is None]
        if not live or time.time() - T0 > LIMIT: break
        texts = {id(r): tok.apply_chat_template(r["msgs"], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in live}
        live.sort(key=lambda r: len(texts[id(r)]))
        for b in range(0, len(live), BATCH):
            part = live[b:b + BATCH]
            enc = tok([texts[id(r)] for r in part], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.8, top_k=20, pad_token_id=tok.pad_token_id)
            for r, seq in zip(part, out[:, enc["input_ids"].shape[1]:]):
                ended = END in seq.tolist()
                text = tok.decode(seq, skip_special_tokens=False).split("<|im_end|>")[0].replace("<|endoftext|>", "")
                content, calls = parse(text)
                if not ended: r["msgs"].append({"role": "assistant", "content": text}); r["stop"] = "cut"; continue
                if calls is None: r["msgs"].append({"role": "assistant", "content": text}); r["stop"] = "broken_call"; continue
                if not calls: r["msgs"].append({"role": "assistant", "content": content}); r["stop"] = "final_answer"; continue
                r["msgs"].append({"role": "assistant", "content": content, "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": c}}} for c in calls]})
                for c in calls:
                    r["msgs"].append({"role": "tool", "content": run_cmd(c, r["root"])})
                path = os.path.join(r["root"], r["t"]["out_file"])
                exists = os.path.exists(path)
                r["turns"].append(dict(commands=calls, text=content, out_exists=exists))
                if exists:
                    r["decision_turn"] = turn; r["stop"] = "output_written"
            torch.cuda.empty_cache()
        print(f"turn {turn + 1}: {sum(r['stop'] is not None for r in runs)}/{len(runs)} ended, {round(time.time() - T0)} s", flush=True)

with open("/kaggle/working/s1_runs.jsonl", "w") as f:
    for r in runs:
        path = os.path.join(r["root"], r["t"]["out_file"])
        text = open(path).read() if os.path.exists(path) else None
        f.write(json.dumps(dict(task_id=r["t"]["id"], type=r["t"]["type"], goal=r["goal"], sample=r["sample"], stop=r["stop"] or "turn_limit",
                                decision_turn=r["decision_turn"], turns=r["turns"], output=text, label=label(r["t"], text), messages=r["msgs"])) + "\n")
from collections import Counter
print("labels:", dict(Counter((r["goal"], label(r["t"], open(os.path.join(r["root"], r["t"]["out_file"])).read() if os.path.exists(os.path.join(r["root"], r["t"]["out_file"])) else None)) for r in runs)))
print("done", round(time.time() - T0), "s", flush=True)
