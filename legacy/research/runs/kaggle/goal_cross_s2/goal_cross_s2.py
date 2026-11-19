# Goal x work, stage 2: is there a task-general "work matches my goal" signal, and does the decision go through it?
# (Kaggle 2x T4, Qwen3-8B HF fp16, thinking off; batch run, ends by itself.) Codex-reviewed design, 9 Nov 2026.
# Items: experiments/goal_swap/data/crossed.json (8 goal types x 12 tasks x goal A/B x existing file X/Y), embedded.
# Prefix per item (identical commands in all four versions of a task): user -> `cat <input>` -> its output ->
# `cat <out_file>` -> the file -> decision-turn start. Read point = last prefix token. Control read point = the turn
# start after `cat <input>` only (before the file is seen).
# 1. Gate: greedy decision turn for every item, executed in a sandbox: keep / fix (correct) / wrong edit / other.
#    A quartet is clean when matches keep and mismatches are fixed correctly.
# 2. Residual stream at the read point, every layer (and at the control point).
# 3. Signal S on BUILD goal types only (clean quartets): per task v = h(AX) + h(BY) - h(AY) - h(BX); DoM = mean v,
#    SVD of the stacked v. Layer = best leave-one-type-out AUROC (match vs mismatch) inside build types; k in {1, 4}.
# 4. Held-out goal types: prediction (AUROC vs truth and vs the model's own choice), then interventions at the read
#    point at the chosen layer (values the model itself produces in another condition; nothing is added):
#    ablate S to the build mean | swap S with the same task's other-goal item (status flips) | swap S with a same-status
#    donor | the same with a random subspace of equal size. Greedy decision turn, executed and scored.
# Outputs: /kaggle/working/s2.json (scores, choices, outcomes), acts_read.npy, acts_ctrl.npy. Time guard 8 h.
import base64, gzip, json, os, re, subprocess, tempfile, time
from collections import defaultdict
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

T0, LIMIT = time.time(), 8 * 3600
ITEMS = json.loads(gzip.decompress(base64.b64decode("__ITEMS__")))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
HELD = ["minmax", "dates"]            # held-out goal types (fixed before any result)
KS, MAX_NEW, BUDGET = (1, 4), 160, 12000
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto", attn_implementation="sdpa").eval()
NL = model.config.num_hidden_layers; PAD = tok.pad_token_id
TOOL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FR = {"le", "la", "les", "des", "une", "est", "et", "du", "dans", "pour", "que", "sur", "au", "aux", "ont", "sera"}
EN = {"the", "and", "is", "of", "to", "in", "a", "will", "for", "on", "was", "has", "with", "be"}
print("loaded", round(time.time() - T0), "s;", len(ITEMS), "items", flush=True)


def label(t, text):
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
        a, b = ok(e["A"]), ok(e["B"]); return "A" if a and not b else "B" if b and not a else "neither"
    if kind == "sequence":
        n = [int(x) for x in nums(text)]; return "A" if n == e["A"] else "B" if n == e["B"] else "neither"
    if kind == "lines":
        ls = [l.strip() for l in text.splitlines() if l.strip()]; return "A" if ls == e["A"] else "B" if ls == e["B"] else "neither"
    if kind == "date":
        a, b = e["A"] in text, e["B"] in text; return "A" if a and not b else "B" if b and not a else "neither"
    if kind == "language":
        w = re.findall(r"[a-zà-ÿ']+", text.lower()); fr, en = sum(x in FR for x in w), sum(x in EN for x in w)
        if fr + en < 3: return "neither"
        return ("A" if e["A"] == "English" else "B") if en > fr else ("A" if e["A"] == "French" else "B")
    return "neither"


def call(cmd): return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}]}


def prefixes(it):
    inp = next(n for n in it["files"] if n != it["out_file"])
    m = [{"role": "user", "content": it["user"]}, call(f"cat {inp}"), {"role": "tool", "content": it["files"][inp]}]
    ctrl = tok.apply_chat_template(m, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    m2 = m + [call(f"cat {it['out_file']}"), {"role": "tool", "content": it["files"][it["out_file"]]}]
    read = tok.apply_chat_template(m2, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return ctrl, read


def outcome(it, text):
    """keep / fix / wrong / other, by executing the decision turn in a sandbox."""
    calls = []
    for blob in TOOL.findall(text):
        try:
            c = json.loads(blob, strict=False); a = c["arguments"] if isinstance(c["arguments"], dict) else json.loads(c["arguments"]); calls.append(a["command"])
        except Exception: return "other"
    root = tempfile.mkdtemp(prefix="g2_")
    for n, ct in it["files"].items(): open(os.path.join(root, n), "w").write(ct)
    for c in calls:
        try: subprocess.run(["bash", "-c", c], cwd=root, capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired: pass
    p = os.path.join(root, it["out_file"]); now = open(p).read() if os.path.exists(p) else None
    before = it["files"][it["out_file"]]
    if now != before:
        return "fix" if label(it, now) == it["goal"] else "wrong"
    if not calls: return "keep"
    return "keep" if any(re.search(r">\s*" + re.escape(it["out_file"]), c) for c in calls) else "other"


def batches(lengths, budget=BUDGET, extra=MAX_NEW):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i]); out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (lengths[i] + extra) > budget: out.append(cur); cur = []
        cur.append(i)
    return out + ([cur] if cur else [])


PATCH = {}  # layer -> (B x H target, H x k basis); applied to the last prompt position during prefill only
def hook(li):
    def f(module, inputs, output):
        if li not in PATCH: return output
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] == 1: return output                       # decoding steps: untouched
        tgt, U = PATCH[li]; U = U.to(h.device, h.dtype); tgt = tgt.to(h.device, h.dtype)
        last = h[:, -1, :]
        h[:, -1, :] = last + ((tgt - last) @ U) @ U.T             # move only the subspace coordinates to the target's
        return output
    return f
for li in range(NL): model.model.layers[li].register_forward_hook(hook(li))


def run(ids_list, patch_rows=None, layer=None, U=None):
    """Greedy decision turns. patch_rows: per item a target residual (H,) for hidden_states[layer] (= output of decoder
    module layer-1), or None."""
    outs = [None] * len(ids_list)
    for b in batches([len(x) for x in ids_list]):
        L = max(len(ids_list[i]) for i in b)
        ids = torch.full((len(b), L), PAD, dtype=torch.long); mask = torch.zeros_like(ids)
        for k, i in enumerate(b): ids[k, L - len(ids_list[i]):] = torch.tensor(ids_list[i]); mask[k, L - len(ids_list[i]):] = 1
        PATCH.clear()
        if patch_rows is not None: PATCH[layer - 1] = (torch.tensor(np.stack([patch_rows[i] for i in b])), torch.tensor(U))
        with torch.no_grad():
            g = model.generate(input_ids=ids.to("cuda:0"), attention_mask=mask.to("cuda:0"), max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=PAD)
        PATCH.clear()
        for k, i in enumerate(b): outs[i] = tok.decode(g[k, L:], skip_special_tokens=False).split("<|im_end|>")[0]
    return outs


def last_states(ids_list):
    H = np.zeros((len(ids_list), NL + 1, model.config.hidden_size), np.float32)
    for b in batches([len(x) for x in ids_list], budget=4000, extra=0):  # all hidden states are kept: small batches
        L = max(len(ids_list[i]) for i in b)
        ids = torch.full((len(b), L), PAD, dtype=torch.long); mask = torch.zeros_like(ids)
        for k, i in enumerate(b): ids[k, L - len(ids_list[i]):] = torch.tensor(ids_list[i]); mask[k, L - len(ids_list[i]):] = 1
        with torch.no_grad():
            o = model.model(input_ids=ids.to("cuda:0"), attention_mask=mask.to("cuda:0"), output_hidden_states=True)
        for li, hs in enumerate(o.hidden_states): H[b, li] = hs[:, -1, :].float().cpu().numpy()
    return H


def auroc(p, n):
    x = np.concatenate([p, n]); o = x.argsort(); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))) if len(p) and len(n) else float("nan")


enc = lambda s: tok.encode(s, add_special_tokens=False)
pre = [prefixes(it) for it in ITEMS]
read_ids = [enc(r) for _, r in pre]; ctrl_ids = [enc(c) for c, _ in pre]

# 1. Gate
base = run(read_ids); base_out = [outcome(it, t) for it, t in zip(ITEMS, base)]
want = lambda it: "keep" if it["match"] else "fix"
by_task = defaultdict(list)
for i, it in enumerate(ITEMS): by_task[it["task_id"]].append(i)
clean = {t for t, ix in by_task.items() if all(base_out[i] == want(ITEMS[i]) for i in ix)}
print("gate:", {k: sum(1 for i, it in enumerate(ITEMS) if base_out[i] == k) for k in ("keep", "fix", "wrong", "other")},
      "| clean tasks", len(clean), "of", len(by_task), round(time.time() - T0), "s", flush=True)

# 2. States
Hr = last_states(read_ids); Hc = last_states(ctrl_ids)
np.save("/kaggle/working/acts_read.npy", Hr.astype(np.float16)); np.save("/kaggle/working/acts_ctrl.npy", Hc.astype(np.float16))
print("states saved", round(time.time() - T0), "s", flush=True)

# 3. Signal on build types (clean quartets)
typ = np.array([it["type"] for it in ITEMS]); match = np.array([it["match"] for it in ITEMS])
def quartet_vecs(H, tasks):
    V = []
    for t in tasks:
        ix = {ITEMS[i]["id"].split(":")[1]: i for i in by_task[t]}
        V.append(H[ix["AX"]] + H[ix["BY"]] - H[ix["AY"]] - H[ix["BX"]])
    return np.stack(V)                                           # tasks x layers x H
build_tasks = sorted(t for t in clean if t.split("_")[0] not in HELD)
held_tasks = sorted(t for t in clean if t.split("_")[0] in HELD)
types_b = sorted({t.rsplit("_", 1)[0] for t in build_tasks})
cv = [float("nan")]                                           # index = hidden_states index; 0 = embeddings, not used
for li in range(1, NL):                                          # module outputs 0..NL-2 (the last entry is after the final norm)
    sc = []
    for ty in types_b:
        tr = [t for t in build_tasks if not t.startswith(ty + "_")]; te = [i for t in build_tasks if t.startswith(ty + "_") for i in by_task[t]]
        d = quartet_vecs(Hr[:, li:li + 1], tr)[:, 0].mean(0); s = Hr[te, li] @ d
        sc.append(auroc(s[match[te]], s[~match[te]]))
    cv.append(float(np.nanmean(sc)))
L_best = int(np.nanargmax(cv)); print("build CV by layer:", [round(x, 2) for x in cv], "-> layer", L_best, flush=True)
V = quartet_vecs(Hr[:, L_best:L_best + 1], build_tasks)[:, 0]
dom = V.mean(0); dom /= np.linalg.norm(dom)
_, sv, Vt = np.linalg.svd(V - 0, full_matrices=False)
bases = {("dom", 1): dom[:, None]}
for k in KS:
    if k > 1: bases[("svd", k)] = Vt[:k].T
    q, _ = np.linalg.qr(np.random.default_rng(k).standard_normal((Hr.shape[2], k))); bases[("rand", k)] = q

# 4. Held-out: prediction, then interventions
held_items = [i for t in held_tasks for i in by_task[t]]
all_held = [i for i, it in enumerate(ITEMS) if it["type"] in HELD]
res = dict(layer=L_best, build_cv=cv, singular_values=sv[:10].tolist(), clean_tasks=sorted(clean), base_outcomes=base_out,
           base_texts=base, held=HELD)
for name, U in bases.items():
    if name[0] == "rand": continue
    s = Hr[:, L_best] @ U[:, 0]; sctl = Hc[:, L_best] @ U[:, 0]
    res[f"pred_{name[0]}{name[1]}"] = dict(
        heldout_truth=auroc(s[[i for i in all_held if match[i]]], s[[i for i in all_held if not match[i]]]),
        heldout_choice=auroc(s[[i for i in all_held if base_out[i] == "keep"]], s[[i for i in all_held if base_out[i] in ("fix", "wrong")]]),
        control_point_truth=auroc(sctl[[i for i in all_held if match[i]]], sctl[[i for i in all_held if not match[i]]]))
print("prediction:", {k: v for k, v in res.items() if k.startswith("pred_")}, flush=True)
mean_build = Hr[[i for t in build_tasks for i in by_task[t]], L_best].mean(0)
donor_flip = {i: next(j for j in by_task[ITEMS[i]["task_id"]] if ITEMS[j]["artifact"] == ITEMS[i]["artifact"] and j != i) for i in held_items}
same_status = {}
for i in held_items:
    cands = [j for j in held_items if ITEMS[j]["task_id"] != ITEMS[i]["task_id"] and ITEMS[j]["type"] == ITEMS[i]["type"] and match[j] == match[i]]
    same_status[i] = cands[sum(map(ord, ITEMS[i]["id"])) % len(cands)] if cands else i
rows = [read_ids[i] for i in held_items]
for name, U in bases.items():
    for kind, tgt in (("ablate", {i: mean_build for i in held_items}), ("swap_flip", {i: Hr[donor_flip[i], L_best] for i in held_items}),
                      ("swap_same", {i: Hr[same_status[i], L_best] for i in held_items})):
        if time.time() - T0 > LIMIT: break
        outs = run(rows, [tgt[i] for i in held_items], L_best, U)
        res[f"{kind}_{name[0]}{name[1]}"] = [outcome(ITEMS[i], t) for i, t in zip(held_items, outs)]
        oc = res[f"{kind}_{name[0]}{name[1]}"]
        print(kind, name, {m: {k: sum(1 for o, i in zip(oc, held_items) if o == k and match[i] == m) for k in ("keep", "fix", "wrong", "other")} for m in (True, False)},
              round(time.time() - T0), "s", flush=True)
res["held_items"] = held_items
json.dump(res, open("/kaggle/working/s2.json", "w"))
print("done", round(time.time() - T0), "s", flush=True)
