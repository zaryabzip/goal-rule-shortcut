# Goal v4: is the goal RETRIEVED as the general signal, and is that signal used? (user, 15 Nov: "the mechanism may be
# retrieval and not memory but that doesn't mean it's not a signal the model uses"). Qwen3-8B HF fp16, Kaggle 2x T4,
# teacher-forced, the same 50 transcripts as goal4s / goal4h / goal4u.
# R1: at every layer and every position after the request, the part of what the goal-reading heads write (their summed
#     contribution through o_proj) that lies along the other four domains' request subspace is removed; controls: their
#     irrelevant-remark subspace, or the same amount along a fixed random direction, removed from the same heads. Head
#     sets (top 128 / top 512 request-reading heads, picked on the other four domains) from goal4h.
# R2: with the request hidden, the general goal vector (the other four domains' mean request footprint at layer 18,
#     projected onto their request subspace) is added to the attention output of layer 18 at every position after the
#     request, at 1x and 4x; controls: the irrelevant-remark vector (mean irrelevant footprint projected onto its own
#     subspace) and a random vector, each scaled to the same norm as the goal vector.
# Read: per-token log-probs of the region (analyze_goal4r.py). Output /kaggle/working/goal4r.json. Guard 3 h.
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM

T0 = time.time(); LIMIT = 3 * 3600
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
SEL = json.loads("__SEL__")
HEADS = json.loads(gzip.decompress(base64.b64decode("__HEADS__")))       # {dom: {"req_top128": [[l, h]], "req_top512": ...}}
SRC_HASH = "__SRC__"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); H = model.config.hidden_size
NH = model.config.num_attention_heads; HD = getattr(model.config, "head_dim", H // NH)
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"; KINDS = "CMFSE"; SL = 18
print("versions", torch.__version__, transformers.__version__, "| loaded", round(time.time() - T0), "s; heads", NH, "head_dim", HD, flush=True)
ST = dict(mask=None, mask_dev={}, cap=None, valid=None, hrem=None, steer=None, p0=0)


def pre_attn(mod, args, kwargs):
    d = kwargs["hidden_states"].device
    if d not in ST["mask_dev"]:
        ST["mask_dev"][d] = ST["mask"].to(d)
    kwargs["attention_mask"] = ST["mask_dev"][d]
    return args, kwargs


def post_layer(l):
    def f(mod, inp, out):
        if ST["cap"] is not None:
            t = out[0] if isinstance(out, tuple) else out
            lo, T = ST["cap"]["idx"]; reg = t[0, lo:T].float()
            if ST["valid"].get(l) is None:
                nn = reg.norm(dim=-1); ST["valid"][l] = nn < 10 * nn.median()
            ST["cap"]["res"][l] = reg[ST["valid"][l] & ST["cap"]["cmask"].to(reg.device)].mean(0).cpu()
        return out
    return f


def post_oproj(l):
    def f(mod, inp, out):
        p0 = ST["p0"]
        if ST["hrem"] is not None and l in ST["hrem"]:
            cols, W, kind, U, v = ST["hrem"][l]                             # cols: input columns of the selected heads
            a = inp[0][0, p0:, :][:, cols]                                  # [T', n_sel * HD]
            c = (a @ W.T).float()                                           # their summed contribution [T', H]
            r = (c @ U.T) @ U
            if kind == "size":
                r = r.norm(dim=-1, keepdim=True) * v
            out = out.clone(); out[0, p0:] = (out[0, p0:].float() - r).to(out.dtype)
        if ST["steer"] is not None and l == SL:
            out = out.clone(); out[0, p0:] = (out[0, p0:].float() + ST["steer"]).to(out.dtype)
        return out
    return f


for i in range(NL):
    layers[i].self_attn.register_forward_pre_hook(pre_attn, with_kwargs=True)
    layers[i].register_forward_hook(post_layer(i))
    layers[i].self_attn.o_proj.register_forward_hook(post_oproj(i))


def mask(T, cuts):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b, r0, r1 in cuts:
        m[r0:r1, a:b] = False
    return m[None, None]


def fwd(ids, cuts):
    ST["mask"] = mask(len(ids), cuts); ST["mask_dev"] = {}
    with torch.no_grad():
        return model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False)


# ---------------------------------------------------------------- footprints, all layers (clean, request cut, irrelevant cut)
tasks = sorted({(r["kind"], r["family"]) for r in P}); kind_of = np.array([t[0] for t in tasks]); tpos = {t: i for i, t in enumerate(tasks)}
RES = {c: np.zeros((len(tasks), NL, H)) for c in ("clean", "goal", "neutral")}
for k, r in enumerate(P):
    if time.time() - T0 > LIMIT * 0.5:
        raise SystemExit(f"time guard in the footprint pass at {k}")
    lo, T = r["region"]; cl = torch.tensor(r["classes"]); ST["valid"] = {}
    for c in ("clean", "goal", "neutral"):
        ST["cap"] = dict(idx=(lo, T), cmask=(cl == 1) | (cl == 2), res={})
        cuts = [] if c == "clean" else [(r["cuts"][c][0][0], r["cuts"][c][0][1], r["cuts"][c][0][1], T)]
        fwd(r["ids"], cuts)
        RES[c][tpos[(r["kind"], r["family"])]] += np.stack([ST["cap"]["res"][l].numpy() for l in range(NL)]) / 6
    ST["cap"] = None
    if k % 50 == 0:
        print(f"footprints {k}/{len(P)} ({time.time() - T0:.0f}s)", flush=True)
rng = np.random.default_rng(2026); SUB = {}
VR = {l: (lambda v: v / np.linalg.norm(v))(rng.normal(size=H)) for l in range(NL)}
for l in range(NL):
    rawR = RES["clean"][:, l] - RES["goal"][:, l]; rawN = RES["clean"][:, l] - RES["neutral"][:, l]
    fR = rawR / np.linalg.norm(rawR, axis=1, keepdims=True); fN = rawN / np.linalg.norm(rawN, axis=1, keepdims=True)
    for h in KINDS:
        tr = kind_of != h
        ur = np.linalg.svd(fR[tr], full_matrices=False)[2][:5]; un = np.linalg.svd(fN[tr], full_matrices=False)[2][:5]
        gvec = ur.T @ (ur @ rawR[tr].mean(0)); ivec = un.T @ (un @ rawN[tr].mean(0))     # general goal / irrelevant vectors
        SUB[(h, l)] = dict(req=ur, irr=un, gvec=gvec, ivec=ivec)
print("subspaces ready", round(time.time() - T0), "s; |goal vector| at L18:",
      {h: round(float(np.linalg.norm(SUB[(h, SL)]["gvec"])), 2) for h in KINDS}, flush=True)


HCACHE = {}


def head_weights(dom, setname):
    """o_proj columns of the selected heads per layer (fp16), cached for the current domain only."""
    if (dom, setname) not in HCACHE:
        for k in [k for k in HCACHE if k[0] != dom]:
            del HCACHE[k]
        torch.cuda.empty_cache()
        hs = HEADS[dom][setname]; w = {}
        for l in sorted({x[0] for x in hs}):
            heads = [x[1] for x in hs if x[0] == l]
            o = layers[l].self_attn.o_proj; d = o.weight.device
            cols = torch.tensor([hh * HD + j for hh in heads for j in range(HD)], device=d)
            w[l] = (cols, o.weight[:, cols].contiguous())                   # [H, n_sel * HD]
        HCACHE[(dom, setname)] = w
    return HCACHE[(dom, setname)]


def hrem_cfg(dom, setname, kind):
    out = {}
    for l, (cols, W) in head_weights(dom, setname).items():
        d = W.device
        S = SUB[(dom, l)]; U = S["irr"] if kind == "irr" else S["req"]
        out[l] = (cols, W, kind, torch.tensor(U, dtype=torch.float32, device=d), torch.tensor(VR[l], dtype=torch.float32, device=d))
    return out


def steer_vec(dom, kind, scale):
    S = SUB[(dom, SL)]; g = S["gvec"]
    v = {"req": g, "irr": S["ivec"] / max(np.linalg.norm(S["ivec"]), 1e-9) * np.linalg.norm(g),
         "rand": VR[SL] * np.linalg.norm(g)}[kind] * scale
    return torch.tensor(v, dtype=torch.float32, device=layers[SL].self_attn.o_proj.weight.device)


def score(r, cuts=(), hrem=None, steer=None):
    ST["hrem"], ST["steer"], ST["p0"] = hrem, steer, r["cuts"]["goal"][0][1]
    o = fwd(r["ids"], list(cuts))
    ST["hrem"] = ST["steer"] = None
    lo, T = r["region"]
    lp = torch.log_softmax(model.lm_head(o.last_hidden_state[0, lo - 1:T - 1].to(DEVH)).float(), -1)
    return [round(float(x), 4) for x in lp.gather(1, torch.tensor(r["ids"][lo:T], device=DEVH)[:, None])[:, 0].cpu().numpy()]


# checks: zero steering equals the request cut; removing a zero subspace from the heads equals clean
bykey = {r["key"]: r for r in P}; r0 = bykey[SEL[0]]; a0, b0 = r0["cuts"]["goal"][0][:2]; T0_ = len(r0["ids"])
c_ = np.array(score(r0)); q_ = np.array(score(r0, [(a0, b0, b0, T0_)]))
z_ = np.array(score(r0, [(a0, b0, b0, T0_)], steer=torch.zeros(H, device=layers[SL].self_attn.o_proj.weight.device)))
hz = hrem_cfg(r0["kind"], "req_top128", "req")
for l in hz:
    hz[l] = hz[l][:3] + (torch.zeros_like(hz[l][3]), hz[l][4])
e_ = np.array(score(r0, hrem=hz))
CHECK = dict(zero_steer_vs_cut=float(np.abs(z_ - q_).max()), zero_removal_vs_clean=float(np.abs(e_ - c_).max()))
print("check", CHECK, flush=True)
assert CHECK["zero_steer_vs_cut"] < 0.05 and CHECK["zero_removal_vs_clean"] < 0.05, CHECK
RESR = dict(src_hash=SRC_HASH, check=CHECK, goal_vec_norm={h: float(np.linalg.norm(SUB[(h, SL)]["gvec"])) for h in KINDS}, items={})
for i, key in enumerate(SEL):
    if time.time() - T0 > LIMIT:
        print("time guard at", i, flush=True); break
    r = bykey[key]; dom = r["kind"]; a, b = r["cuts"]["goal"][0][:2]; T = len(r["ids"]); cut = [(a, b, b, T)]
    res = dict(clean=score(r), req_mask=score(r, cut))
    for setname in ("req_top512", "req_top128"):
        for kind in ("req", "irr", "size"):
            res[f"{setname}_{kind}"] = score(r, hrem=hrem_cfg(dom, setname, kind))
    for scale in (1, 4):
        for kind in ("req", "irr", "rand"):
            res[f"steer{scale}_{kind}"] = score(r, cut, steer=steer_vec(dom, kind, scale))
    RESR["items"][key] = res
    json.dump(RESR, open(OUT + "goal4r.json", "w"))
    print(f"[{i + 1}/{len(SEL)}] {key} ({time.time() - T0:.0f}s)", flush=True)
print("done", round(time.time() - T0), "s", flush=True)
