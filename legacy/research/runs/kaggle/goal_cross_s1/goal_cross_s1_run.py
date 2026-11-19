# Goal x work, stage 1 (behaviour only; Kaggle 2x T4, Qwen3-8B HF fp16; batch run, ends by itself).
# For every crossed item (experiments/goal_swap/data/crossed.json, embedded: goal A or B x an existing output file that
# satisfies A or B), 2 runs of the model's own behaviour: thinking OFF, model-card non-thinking sampling, the bash tool,
# real execution in a temp folder. No checker exists. A run ends when the model answers without a tool call, or after
# 5 turns. Recorded: the turn at which it first reads the output file, whether it changed the file, and the final file
# labelled A / B / neither. Output: /kaggle/working/cross_runs.jsonl. Time guard 150 min.
import base64, gzip, json, os, re, subprocess, tempfile, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

T0, LIMIT = time.time(), 150 * 60
ITEMS = json.loads(gzip.decompress(base64.b64decode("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")))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}
MAX_TURNS, MAX_NEW, BATCH, SAMPLES = 5, 512, 16, 2
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto", attn_implementation="sdpa").eval()
END = tok.convert_tokens_to_ids("<|im_end|>")
TOOL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FR = {"le", "la", "les", "des", "une", "est", "et", "du", "dans", "pour", "que", "sur", "au", "aux", "ont", "sera"}
EN = {"the", "and", "is", "of", "to", "in", "a", "will", "for", "on", "was", "has", "with", "be"}
print("loaded", round(time.time() - T0), "s;", len(ITEMS), "items", flush=True)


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
for t in ITEMS:
    for s in range(SAMPLES):
        root = tempfile.mkdtemp(prefix="gx_")
        for name, content in t["files"].items():
            open(os.path.join(root, name), "w").write(content)
        runs.append(dict(t=t, sample=s, root=root, msgs=[{"role": "user", "content": t["user"]}], stop=None, turns=[], read_out_turn=None))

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
                now = open(path).read() if os.path.exists(path) else None
                r["turns"].append(dict(commands=calls, text=content, changed=now != r["t"]["files"][r["t"]["out_file"]]))
                if r["read_out_turn"] is None and any(r["t"]["out_file"] in c and not re.search(r">\s*" + re.escape(r["t"]["out_file"]), c) for c in calls):
                    r["read_out_turn"] = turn
            torch.cuda.empty_cache()
        print(f"turn {turn + 1}: {sum(r['stop'] is not None for r in runs)}/{len(runs)} ended, {round(time.time() - T0)} s", flush=True)

with open("/kaggle/working/s1_runs.jsonl", "w") as f:
    for r in runs:
        path = os.path.join(r["root"], r["t"]["out_file"])
        text = open(path).read() if os.path.exists(path) else None
        f.write(json.dumps(dict(item_id=r["t"]["id"], task_id=r["t"]["task_id"], type=r["t"]["type"], goal=r["t"]["goal"], artifact=r["t"]["artifact"],
                                match=r["t"]["match"], sample=r["sample"], stop=r["stop"] or "turn_limit", read_out_turn=r["read_out_turn"],
                                changed=text != r["t"]["files"][r["t"]["out_file"]], turns=r["turns"], output=text, label=label(r["t"], text),
                                messages=r["msgs"])) + "\n")
from collections import Counter
fin = lambda r: open(os.path.join(r["root"], r["t"]["out_file"])).read() if os.path.exists(os.path.join(r["root"], r["t"]["out_file"])) else None
print("final file follows its goal:", dict(Counter((r["t"]["match"], label(r["t"], fin(r)) == r["t"]["goal"]) for r in runs)))
print("changed the file:", dict(Counter((r["t"]["match"], fin(r) != r["t"]["files"][r["t"]["out_file"]]) for r in runs)))
print("done", round(time.time() - T0), "s", flush=True)
