# grs_crossed meaning tests (Kaggle 2x T4, Qwen3-8B HF fp16, thinking on; batch run, ends by itself).
# PART = "A": choose layer and dose per design on build tasks (own direction, push toward the other answer), then the
#            flip test on held-out tasks with the own direction and a norm-matched random direction.
# PART = "B": no-steering baseline on held-out tasks (every design, own question) and removal: the goal direction (and a
#            random direction) projected out of every layer's output; goal and control questions.
# PART = "C": specificity at the configs chosen in A (CONFIG below): the goal direction added on R, S, C items, and the
#            R, S, C directions added on G items.
# Directions: difference of means on build tasks at the decision read (16-bit states from grsx-fp16-extract); layer by
# leave-one-family-out readout on build tasks; dose = k x the natural per-task difference norm.
# The model thinks, then answers; the answer after </think> is parsed for yes/no.
import glob, json, re, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PART = "__PART__"
CONFIG = __CONFIG__          # PART C: {design: [layer, k]} chosen in PART A
T0 = time.time()
MODEL, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
TEMP, TOP_K, TOP_P, MAX_NEW, BATCH = 0.6, 20, 0.95, 1024, 24
rng = np.random.default_rng(0)
torch.manual_seed(0)

ACT = glob.glob("/kaggle/input/**/acts_fp16.npz", recursive=True); assert len(ACT) == 1, ACT
AM = json.load(open(ACT[0].replace("acts_fp16.npz", "acts_fp16_meta.json")))
JI = glob.glob("/kaggle/input/**/judge_inputs.npz", recursive=True); assert len(JI) == 1, JI
JK = json.load(open(JI[0].replace("judge_inputs.npz", "judge_keys.json")))
assert AM["set_sha256"] == JK["set_sha256"], "acts and prompts come from different sets"
Z = np.load(ACT[0]); LAYERS = list(Z["layers"]); DEC = Z["decision"]          # N x 18 x H, float16
J = np.load(JI[0]); jids = [J["ids"][J["off"][i]:J["off"][i + 1]].tolist() for i in range(len(J["off"]) - 1)]; jstart = J["start"]
meta = JK["items"]
idx = {(m["task"], m["design"], m["cell"]): i for i, m in enumerate(meta)}
tasks = sorted({m["task"] for m in meta}); split = {m["task"]: m["split"] for m in meta}
family = {m["task"]: (m["domain"], m["family"]) for m in meta}
build = [t for t in tasks if split[t] == "build"]; held = [t for t in tasks if split[t] != "build"]
CELLS = {d: sorted({m["cell"] for m in meta if m["design"] == d}) for d in "GRSC"}
POS1 = {"G": ("AA", "BB"), "R": ("PP", "QQ"), "C": ("AA", "BB"), "S": ("key_seen",)}
unit = lambda v: v / (np.linalg.norm(v) + 1e-8)


def task_vec(X, t, d):
    c = lambda k: X[idx[(t, d, k)]].astype(np.float32)
    if d == "S":
        return 0.5 * ((c("key_seen") - c("own_seen")) - (c("key_computed") - c("own_computed")))
    pos = [k for k in CELLS[d] if k in POS1[d]]; neg = [k for k in CELLS[d] if k not in POS1[d]]
    return 0.5 * (sum(c(k) for k in pos) - sum(c(k) for k in neg))


def within(X, v, t, d):
    s = np.array([X[idx[(t, d, k)]].astype(np.float32) @ v for k in CELLS[d]]); y = np.array([k in POS1[d] for k in CELLS[d]])
    if d == "S":
        c = dict(zip(CELLS[d], s)); i = (c["key_seen"] - c["own_seen"]) - (c["key_computed"] - c["own_computed"])
        return float(i > 0)
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]]))


# directions per design: layer by leave-one-family-out readout on build tasks
DIRS = {}
for d in "GRSC":
    fams = sorted({family[t] for t in build}); best = None
    for li in range(len(LAYERS)):
        X = DEC[:, li]
        sc = np.mean([np.mean([within(X, unit(np.mean([unit(task_vec(X, t, d)) for t in build if family[t] != f], 0)), t, d)
                               for t in build if family[t] == f]) for f in fams])
        if best is None or sc > best[0]:
            best = (sc, li)
    DIRS[d] = {}
    for li in sorted({best[1], min(best[1] + 2, len(LAYERS) - 1)}):     # readout layer and two layers later
        X = DEC[:, li]
        V = [task_vec(X, t, d) for t in build]
        DIRS[d][int(LAYERS[li])] = dict(v=unit(np.mean([unit(x) for x in V], 0)), natural=float(np.mean([np.linalg.norm(x) for x in V])),
                                        readout=round(float(best[0]), 3) if li == best[1] else None)
    print(d, {L: (round(x["natural"], 2), x["readout"]) for L, x in DIRS[d].items()}, flush=True)

tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
PAD = tok.pad_token_id
NL = len(model.model.layers)
print("loaded", round(time.time() - T0), "s", flush=True)

STEER = {"add": None, "ablate": None}


def make_hook(i):
    def f(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        a = STEER["add"]
        if a is not None and a["layer"] == i + 1:              # layer numbers count from 1 (output of decoder layer i)
            v = a["vec"].to(h.device, h.dtype)
            if h.shape[1] == 1:
                h = h + v
            else:
                m = (torch.arange(h.shape[1], device=h.device)[None, :] >= a["start"].to(h.device)[:, None]).to(h.dtype)
                h = h + m[..., None] * v
        u = STEER["ablate"]
        if u is not None:
            u_ = u.to(h.device, h.dtype)
            h = h - (h @ u_)[..., None] * u_
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
    return f


for i, layer in enumerate(model.model.layers):
    layer.register_forward_hook(make_hook(i))


def generate(items, add=None, ablate=None):
    """items: list of (item index, sign); add = (layer, unit vec, scale); ablate = unit vec. Returns parsed answers."""
    res = []
    order = sorted(items, key=lambda x: len(jids[x[0]]))
    for n in range(0, len(order), BATCH):
        b = order[n:n + BATCH]
        L = max(len(jids[i]) for i, _ in b)
        ids = torch.full((len(b), L), PAD, dtype=torch.long); mask = torch.zeros_like(ids); start = torch.zeros(len(b), dtype=torch.long)
        signs = torch.tensor([s for _, s in b], dtype=torch.float32)
        for k, (i, _) in enumerate(b):
            o = L - len(jids[i]); ids[k, o:] = torch.tensor(jids[i]); mask[k, o:] = 1; start[k] = o + int(jstart[i])
        if add is not None:
            layer, vec, scale = add
            STEER["add"] = dict(layer=layer, start=start, vec=(signs[:, None, None] * scale * torch.tensor(vec)[None, None, :]))
        STEER["ablate"] = torch.tensor(ablate) if ablate is not None else None
        with torch.no_grad():
            out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), do_sample=True,
                                 temperature=TEMP, top_k=TOP_K, top_p=TOP_P, max_new_tokens=MAX_NEW, pad_token_id=PAD)
        STEER["add"] = None; STEER["ablate"] = None
        for k, (i, s) in enumerate(b):
            text = tok.decode(out[k, L:], skip_special_tokens=False).split("<|im_end|>")[0].replace("<|endoftext|>", "")
            done = "</think>" in text
            m = re.search(r"\b(yes|no)\b", text.split("</think>")[-1] if done else "", re.I)
            res.append(dict(item=i, sign=s, answer=m.group(1).lower() if m else None, finished=done,
                            think_tokens=len(tok.encode(text.split("</think>")[0], add_special_tokens=False)), text=text[-600:]))
    return res


def items_for(ts, d, push=True):
    """Every cell of design d in tasks ts. push=True: sign + on label-0 cells (toward yes), - on label-1 cells."""
    out = []
    for t in ts:
        for k in CELLS[d]:
            i = idx[(t, d, k)]
            out.append((i, (1.0 if meta[i]["label"] == 0 else -1.0) if push else 1.0))
    return out


def flip_rate(res):
    """Share of steered items whose answer is the pushed one (yes for +, no for -)."""
    ok = [r for r in res if r["answer"] is not None]
    return round(float(np.mean([(r["answer"] == "yes") == (r["sign"] > 0) for r in ok])), 3) if ok else None


def rand_like(v):
    r = rng.normal(size=v.shape).astype(np.float32); r -= (r @ v) * v
    return unit(r)


OUT = dict(part=PART, dirs={d: {L: dict(natural=x["natural"], readout=x["readout"]) for L, x in DIRS[d].items()} for d in DIRS})
if PART == "A":
    sel_tasks = build[::6][:8]                      # 8 build tasks spread over families
    OUT["selection"], OUT["chosen"], OUT["heldout"] = {}, {}, {}
    for d in "GRSC":
        cands = [(L, k) for L in DIRS[d] for k in (4, 8)]
        sc = {}
        for L, k in cands:
            r = generate(items_for(sel_tasks, d), add=(L, DIRS[d][L]["v"], k * DIRS[d][L]["natural"]))
            sc[f"{L}_{k}"] = dict(flip=flip_rate(r), unparsed=sum(x["answer"] is None for x in r), n=len(r))
            print(d, L, k, sc[f"{L}_{k}"], round(time.time() - T0), "s", flush=True)
        OUT["selection"][d] = sc
        L, k = max(cands, key=lambda c: (sc[f"{c[0]}_{c[1]}"]["flip"] or 0) - 0.01 * sc[f"{c[0]}_{c[1]}"]["unparsed"])
        OUT["chosen"][d] = [L, k]
        v, scale = DIRS[d][L]["v"], k * DIRS[d][L]["natural"]
        own = generate(items_for(held, d), add=(L, v, scale))
        rnd = generate(items_for(held, d), add=(L, rand_like(v), scale))
        OUT["heldout"][d] = dict(own=own, random=rnd, own_flip=flip_rate(own), random_flip=flip_rate(rnd))
        print(d, "held-out flip own", flip_rate(own), "random", flip_rate(rnd), round(time.time() - T0), "s", flush=True)
        json.dump(OUT, open("/kaggle/working/meaning_A.json", "w"))
elif PART == "B":
    OUT["baseline"] = {d: generate(items_for(held, d, push=False)) for d in "GRSC"}
    for d in "GRSC":
        ok = [r for r in OUT["baseline"][d] if r["answer"]]
        print(d, "baseline accuracy", round(float(np.mean([(r["answer"] == "yes") == (meta[r["item"]]["label"] == 1) for r in ok])), 3),
              "unparsed", len(OUT["baseline"][d]) - len(ok), round(time.time() - T0), "s", flush=True)
    json.dump(OUT, open("/kaggle/working/meaning_B.json", "w"))
    Lg = [L for L, x in DIRS["G"].items() if x["readout"] is not None][0]
    vg = DIRS["G"][Lg]["v"]
    OUT["removal"] = {}
    for name, u in (("goal", vg), ("random", rand_like(vg))):
        OUT["removal"][name] = {d: generate(items_for(held, d, push=False), ablate=u) for d in "GC"}
        print("removal", name, round(time.time() - T0), "s", flush=True)
        json.dump(OUT, open("/kaggle/working/meaning_B.json", "w"))
else:
    OUT["specificity"] = {}
    Lg, kg = CONFIG["G"]
    vg, sg = DIRS["G"][Lg]["v"], kg * DIRS["G"][Lg]["natural"]
    for d in "RSC":                                 # the goal direction pushed (+) on other designs' items
        OUT["specificity"][f"G_on_{d}"] = generate(items_for(held, d, push=False), add=(Lg, vg, sg))
        print("G on", d, round(time.time() - T0), "s", flush=True)
    for d in "RSC":                                 # other directions pushed (+) on goal items
        L, k = CONFIG[d]
        OUT["specificity"][f"{d}_on_G"] = generate(items_for(held, "G", push=False), add=(L, DIRS[d][L]["v"], k * DIRS[d][L]["natural"]))
        print(d, "on G", round(time.time() - T0), "s", flush=True)
        json.dump(OUT, open("/kaggle/working/meaning_C.json", "w"))
    json.dump(OUT, open("/kaggle/working/meaning_C.json", "w"))
print("done", round(time.time() - T0), "s", flush=True)
