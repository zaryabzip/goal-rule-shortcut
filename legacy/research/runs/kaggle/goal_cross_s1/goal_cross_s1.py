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
ITEMS = json.loads(gzip.decompress(base64.b64decode("__TASKS__")))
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
