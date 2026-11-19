# Goal v4 search on a SECOND MODEL (Qwen2.5-7B-Instruct; user, 14 Nov: "any analysis to prove the signals exist").
# Same design as goal4s_src.py (read its header): footprints at all layers (residual + MLP neurons), subspaces and
# neurons fit on four domains, teacher-forced necessity per layer / all layers / neurons. The transcripts are the same
# messages as SAE v4 (runs/standing_signal/sae4_msgs.json), tokenized here with this model's own chat template; spans,
# the region (after the third tool output) and the token classes are recomputed here the same way as build_sae2.py.
import base64, gzip, hashlib, json, re, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 10 * 3600
MSGS = json.loads(gzip.decompress(base64.b64decode("__MSGS__")))
SEL = json.loads("__SEL__")
IN_HASH = hashlib.sha256(json.dumps(MSGS, sort_keys=True).encode()).hexdigest()
SRC_HASH = "__SRC__"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="auto", attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); H = model.config.hidden_size; NI = model.config.intermediate_size
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"; KINDS = "CMFSE"
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__, model=MODEL,
                commit=getattr(model.config, "_commit_hash", None))
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}


def starts_of(ids):
    full = tok.decode(ids)
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
    assert enc["input_ids"] == list(ids), "re-encoding differs"
    return [o[0] for o in enc["offset_mapping"]], full


def span(ids, starts, full, text):
    c = full.index(text); e = c + len(text)
    return max(i for i, s0 in enumerate(starts) if s0 <= c), min([i for i, s0 in enumerate(starts) if s0 >= e] + [len(ids)])


def classes(ids, lo, starts, full):
    lab = [0] * len(full)
    for m in re.finditer(r"<tool_response>\n(.*?)\n</tool_response>", full, re.S):
        lab[m.start(1):m.end(1)] = [2] * (m.end(1) - m.start(1))
    for m in re.finditer(r'"command": "((?:[^"\\]|\\.)*)"', full):
        lab[m.start(1):m.end(1)] = [1] * (m.end(1) - m.start(1))
    last = full.rfind("<|im_start|>assistant\n"); body = last + len("<|im_start|>assistant\n")
    endr = full.find("<|im_end|>", body); endr = len(full) if endr < 0 else endr
    lab[body:endr] = [3] * (endr - body)
    return [lab[starts[i]] if starts[i] < len(lab) else 0 for i in range(lo, len(ids))]


P = []
for m in MSGS:
    text = tok.apply_chat_template(m["msgs"], tools=[BASH_TOOL], tokenize=False)
    ids = tok.encode(text, add_special_tokens=False); T = len(ids)
    starts, full = starts_of(ids)
    sp = {n: span(ids, starts, full, m["sents"][n]) for n in ("goal", "fact", "neutral")}
    closes = [x.start() for x in re.finditer(r"\n</tool_response>", full)]
    lo = max(i for i, s0 in enumerate(starts) if s0 <= closes[2])
    cl = classes(ids, lo, starts, full); cl[0] = 0
    assert set(cl) >= {0, 1, 2, 3}, m["key"]
    P.append(dict(key=m["key"], kind=m["kind"], family=m["family"], order=m["order"], ids=ids, classes=cl, region=[lo, T],
                  cuts={n: [[a, b, ["after", b, T]]] for n, (a, b) in sp.items()}))
print("versions", VERSIONS, "| loaded and tokenized", round(time.time() - T0), "s;", len(P), "transcripts; tokens",
      min(len(r["ids"]) for r in P), "-", max(len(r["ids"]) for r in P), "; layers", NL, "hidden", H, "neurons", NI, flush=True)

ST = dict(mask=None, mask_dev={}, cap=None, valid=None, idx=None, abl=None, nabl=None, span_end=0)


def pre_attn(mod, args, kwargs):
    d = kwargs["hidden_states"].device
    if d not in ST["mask_dev"]:
        ST["mask_dev"][d] = ST["mask"].to(d)
    kwargs["attention_mask"] = ST["mask_dev"][d]
    return args, kwargs


def post_layer(l):
    def f(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if ST["cap"] is not None:                                       # capture: mean residual over valid content
            reg = t[0, ST["idx"][0]:ST["idx"][1]].float()
            if ST["valid"].get(l) is None:
                nn = reg.norm(dim=-1); ST["valid"][l] = (nn < 10 * nn.median())
            m = ST["valid"][l] & ST["cmask"].to(reg.device)
            ST["cap"]["res"][l] = reg[m].mean(0).cpu()
        if ST["abl"] is not None and l in ST["abl"]:
            kind, U, mu, v = ST["abl"][l]
            lo = ST["span_end"]
            x = t[0, lo:].float()
            proj = ((x - mu) @ U.T) @ U
            if kind == "size":
                proj = proj.norm(dim=-1, keepdim=True) * v
            t = t.clone(); t[0, lo:] = (x - proj).to(t.dtype)
            out = (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return out
    return f


def pre_down(l):
    def f(mod, args):
        a = args[0]
        if ST["cap"] is not None:
            reg = a[0, ST["idx"][0]:ST["idx"][1]].float()
            ST["cap"]["neu"][l] = reg[ST["cmask"].to(reg.device)].mean(0).cpu()   # all content positions, same in every condition
        if ST["nabl"] is not None and l in ST["nabl"]:
            ids_, delta = ST["nabl"][l]                                  # set to the level without the request
            a = a.clone(); a[0, ST["span_end"]:, ids_] = (a[0, ST["span_end"]:, ids_].float() - delta).to(a.dtype)
            return (a,) + tuple(args[1:])
        return None
    return f


HOOKS = [layers[i].self_attn.register_forward_pre_hook(pre_attn, with_kwargs=True) for i in range(NL)]
HOOKS += [layers[i].register_forward_hook(post_layer(i)) for i in range(NL)]
HOOKS += [layers[i].mlp.down_proj.register_forward_pre_hook(pre_down(i)) for i in range(NL)]


def rows(T, cut):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b in cut or []:
        m[b:, a:b] = False
    return m[None, None]


def fwd(ids, cut):
    ST["mask"] = rows(len(ids), cut); ST["mask_dev"] = {}
    with torch.no_grad():
        return model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False)


# ---------------------------------------------------------------- A. footprints, all layers, residual + neurons
tasks = sorted({(r["kind"], r["family"]) for r in P}); kind_of = np.array([t[0] for t in tasks])
tpos = {t: i for i, t in enumerate(tasks)}
CONDS = ("clean", "goal", "fact", "neutral")
RES = {c: np.zeros((len(tasks), NL, H), np.float32) for c in CONDS}
NEU = {c: np.zeros((len(tasks), NL, NI), np.float32) for c in CONDS}
cnt = np.zeros(len(tasks))
for k, r in enumerate(P):
    if time.time() - T0 > LIMIT * 0.3:
        raise SystemExit(f"time guard in the footprint pass at {k}")
    lo, T = r["region"]
    cl = torch.tensor(r["classes"])
    ST["cmask"] = (cl == 1) | (cl == 2); ST["idx"] = (lo, T); ST["valid"] = {}
    ti = tpos[(r["kind"], r["family"])]
    for cond in CONDS:
        ST["cap"] = {"res": {}, "neu": {}}
        fwd(r["ids"], None if cond == "clean" else [tuple(x[:2]) for x in r["cuts"][cond]])
        RES[cond][ti] += np.stack([ST["cap"]["res"][l].numpy() for l in range(NL)])
        NEU[cond][ti] += np.stack([ST["cap"]["neu"][l].numpy() for l in range(NL)])
    cnt[ti] += 1
    ST["cap"] = None
    if k % 50 == 0:
        print(f"footprints {k}/{len(P)} ({time.time() - T0:.0f}s)", flush=True)
assert (cnt == 6).all()
for c in CONDS:
    RES[c] /= 6; NEU[c] /= 6
np.savez_compressed(OUT + "goal4s2_foot.npz", in_hash=np.array(IN_HASH), tasks=np.array(["|".join(t) for t in tasks]),
                    res_clean=RES["clean"].astype(np.float32), neu_clean=NEU["clean"].astype(np.float32),
                    **{f"res_foot_{c}": (RES["clean"] - RES[c]).astype(np.float32) for c in CONDS[1:]},
                    **{f"neu_foot_{c}": (NEU["clean"] - NEU[c]).astype(np.float32) for c in CONDS[1:]})   # fp32 differences
print("footprints saved", round(time.time() - T0), "s", flush=True)

# ---------------------------------------------------------------- B. subspaces and neurons per held-out domain
rng = np.random.default_rng(2026)
V = {l: (lambda v: v / np.linalg.norm(v))(rng.normal(size=H)) for l in range(NL)}
FR = {c: RES["clean"] - RES[c] for c in ("goal", "fact", "neutral")}         # residual footprints [task, layer, H]
FNe = {c: NEU["clean"] - NEU[c] for c in ("goal", "fact", "neutral")}        # neuron footprints
SUBS, NSEL = {}, {}
for h in KINDS:
    tr = kind_of != h
    for l in range(NL):
        fr = FR["goal"][tr, l]; fn = FR["neutral"][tr, l]
        ur = np.linalg.svd(fr / np.linalg.norm(fr, axis=1, keepdims=True), full_matrices=False)[2][:5]
        un = np.linalg.svd(fn / np.linalg.norm(fn, axis=1, keepdims=True), full_matrices=False)[2][:5]
        mu = RES["clean"][tr, l].mean(0)
        SUBS[(h, l)] = dict(req=ur, irr=un, mu_req=mu - fr.mean(0), mu_irr=mu - fn.mean(0))
    # neurons: z = footprint / typical |clean activation|; per training domain the median z; score = mean of the medians,
    # kept only if the sign agrees in all four training domains
    scale = np.abs(NEU["clean"][tr]).mean(0) + 1e-3                          # [layer, NI]
    med = np.stack([np.median(FNe["goal"][kind_of == d] / scale, axis=0) for d in KINDS if d != h])   # [4, layer, NI]
    agree = (np.sign(med) == np.sign(med[0])).all(0)
    score = np.where(agree, med.mean(0), 0.0)
    flat = score.ravel()
    up = np.argsort(-flat)[:32]; dn = np.argsort(flat)[:32]
    sel = np.concatenate([up, dn])
    lay = sel // NI
    rnd = np.concatenate([[l * NI + rng.integers(NI)] for l in lay])
    delta_all = FNe["goal"][tr].mean(0)                                       # mean neuron footprint [layer, NI]
    NSEL[h] = dict(sel=sel.tolist(), rand=rnd.tolist(), delta=delta_all)
print("subspaces and neuron sets ready", round(time.time() - T0), "s", flush=True)


def abl_cfg(dom, kind, which):
    out = {}
    for l in which:
        d = next(layers[l].parameters()).device; S = SUBS[(dom, l)]
        U = S["irr"] if kind == "irr" else S["req"]
        mu = S["mu_irr"] if kind == "irr" else S["mu_req"]
        out[l] = ("size" if kind == "size" else "proj", torch.tensor(U, dtype=torch.float32, device=d),
                  torch.tensor(mu, dtype=torch.float32, device=d), torch.tensor(V[l], dtype=torch.float32, device=d))
    return out


def nabl_cfg(dom, which):
    S = NSEL[dom]; ids_ = np.array(S[which]); out = {}
    for l in sorted(set((ids_ // NI).tolist())):
        n = ids_[ids_ // NI == l] % NI
        d = layers[l].mlp.down_proj.weight.device
        out[l] = (torch.tensor(n, device=d), torch.tensor(S["delta"][l, n], dtype=torch.float32, device=d))
    return out


# ---------------------------------------------------------------- C. teacher-forced necessity
def score(r, cut=None, abl=None, nabl=None):
    ST["abl"], ST["nabl"] = abl, nabl
    ST["span_end"] = r["cuts"]["goal"][0][1]
    o = fwd(r["ids"], cut)
    ST["abl"] = ST["nabl"] = None
    lo, T = r["region"]
    hs = o.last_hidden_state[0, lo - 1:T - 1].to(DEVH)
    lp = torch.log_softmax(model.lm_head(hs).float(), -1)
    tgt = torch.tensor(r["ids"][lo:T], device=DEVH)
    tl = lp.gather(1, tgt[:, None])[:, 0].cpu().numpy()
    cl = np.array(r["classes"])
    cl[0] = -1
    return dict(cmd=float(tl[cl == 1].mean()), reply=float(tl[cl == 3].mean()))


bykey = {r["key"]: r for r in P}
OUTR = dict(in_hash=IN_HASH, src_hash=SRC_HASH, versions=VERSIONS, items={})
ALL = list(range(NL))
for i, key in enumerate(SEL):
    if time.time() - T0 > LIMIT:
        print("time guard at item", i, flush=True); break
    r = bykey[key]; dom = r["kind"]
    res = dict(clean=score(r), req_mask=score(r, cut=[tuple(r["cuts"]["goal"][0][:2])]),
               irr_mask=score(r, cut=[tuple(r["cuts"]["neutral"][0][:2])]))
    for kind in ("req", "irr", "size"):
        res[f"all_{kind}"] = score(r, abl=abl_cfg(dom, kind, ALL))
        for l in ALL:
            res[f"L{l}_{kind}"] = score(r, abl=abl_cfg(dom, kind, [l]))
    res["neu_sel"] = score(r, nabl=nabl_cfg(dom, "sel")); res["neu_rand"] = score(r, nabl=nabl_cfg(dom, "rand"))
    OUTR["items"][key] = res
    json.dump(OUTR, open(OUT + "goal4s2.json", "w"))
    print(f"[{i + 1}/{len(SEL)}] {key}: clean {res['clean']['cmd']:.3f}, req_mask {res['req_mask']['cmd']:.3f}, all_req "
          f"{res['all_req']['cmd']:.3f}, all_size {res['all_size']['cmd']:.3f}, neu_sel {res['neu_sel']['cmd']:.3f} "
          f"({time.time() - T0:.0f}s)", flush=True)
OUTR["neurons"] = {h: dict(sel=NSEL[h]["sel"], rand=NSEL[h]["rand"]) for h in KINDS}
json.dump(OUTR, open(OUT + "goal4s2.json", "w"))
print("done", round(time.time() - T0), "s", flush=True)
