# Goal v4 search on a SECOND MODEL (Qwen2.5-7B-Instruct; user, 14 Nov: "any analysis to prove the signals exist").
# Same design as goal4s_src.py (read its header): footprints at all layers (residual + MLP neurons), subspaces and
# neurons fit on four domains, teacher-forced necessity per layer / all layers / neurons. The transcripts are the same
# messages as SAE v4 (runs/standing_signal/sae4_msgs.json), tokenized here with this model's own chat template; spans,
# the region (after the third tool output) and the token classes are recomputed here the same way as build_sae2.py.
import base64, gzip, hashlib, json, re, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 10 * 3600
MSGS = json.loads(gzip.decompress(base64.b64decode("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")))
SEL = json.loads("[\"sae4|C|code_0|o1\", \"sae4|C|code_1|o2\", \"sae4|C|code_2|o3\", \"sae4|C|code_3|o4\", \"sae4|C|code_4|o5\", \"sae4|C|code_5|o6\", \"sae4|C|code_6|o1\", \"sae4|C|code_7|o2\", \"sae4|C|code_8|o3\", \"sae4|C|code_9|o4\", \"sae4|M|ml_0|o5\", \"sae4|M|ml_1|o6\", \"sae4|M|ml_2|o1\", \"sae4|M|ml_3|o2\", \"sae4|M|ml_4|o3\", \"sae4|M|ml_5|o4\", \"sae4|M|ml_6|o5\", \"sae4|M|ml_7|o6\", \"sae4|M|ml_8|o1\", \"sae4|M|ml_9|o2\", \"sae4|F|fin_0|o3\", \"sae4|F|fin_1|o4\", \"sae4|F|fin_2|o5\", \"sae4|F|fin_3|o6\", \"sae4|F|fin_4|o1\", \"sae4|F|fin_5|o2\", \"sae4|F|fin_6|o3\", \"sae4|F|fin_7|o4\", \"sae4|F|fin_8|o5\", \"sae4|F|fin_9|o6\", \"sae4|S|sci_0|o1\", \"sae4|S|sci_1|o2\", \"sae4|S|sci_2|o3\", \"sae4|S|sci_3|o4\", \"sae4|S|sci_4|o5\", \"sae4|S|sci_5|o6\", \"sae4|S|sci_6|o1\", \"sae4|S|sci_7|o2\", \"sae4|S|sci_8|o3\", \"sae4|S|sci_9|o4\", \"sae4|E|eng_0|o5\", \"sae4|E|eng_1|o6\", \"sae4|E|eng_2|o1\", \"sae4|E|eng_3|o2\", \"sae4|E|eng_4|o3\", \"sae4|E|eng_5|o4\", \"sae4|E|eng_6|o5\", \"sae4|E|eng_7|o6\", \"sae4|E|eng_8|o1\", \"sae4|E|eng_9|o2\"]")
IN_HASH = hashlib.sha256(json.dumps(MSGS, sort_keys=True).encode()).hexdigest()
SRC_HASH = "b42df39e03370b45af8bcb8563e4a883f69a52855f970b4e59d93a11a6310420"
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
