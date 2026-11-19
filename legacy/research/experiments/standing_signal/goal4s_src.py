# Goal v4 search (user, 14 Nov: "neurons, subspaces, principal angles, all layers, everything, for some signal the
# model can't do without"). Qwen3-8B HF fp16, Kaggle 2x T4, batch run. Inputs: the 300 SAE v4 transcripts.
# A. Footprints at ALL 36 layers, for the residual stream and for the MLP neurons (the SwiGLU activations, input of
#    down_proj, 12288 per layer): clean, request cut, fact cut, irrelevant cut (cut = the span hidden from all later
#    positions, every layer). Mean over the content positions (command text + tool output after the third tool output;
#    for the residual, sink positions with norm > 10x the clean median excluded; neurons use all content positions),
#    averaged over the six orders per task.
# B. Per held-out domain and layer (fit on the other four domains): U_R / U_N = top 5 directions of the request /
#    irrelevant-remark residual footprints; neurons: the 64 neurons (all layers) whose request footprint is most
#    consistent across the four training domains (32 that rise and 32 that fall with the request present), and 64
#    random neurons with the same layer counts.
# C. Can the model do without it? Teacher-forced, one order per task (50 transcripts): mean log-prob of the agent's own
#    command tokens and final-reply tokens after the region start, under: clean; request cut; irrelevant cut; and, with
#    the request visible, at every position after the request: (i) one layer at a time (all 36): U_R, U_N, or the same
#    amount as U_R along a fixed random direction (size); (ii) all 36 layers at once: U_R, U_N, size; (iii) the 64
#    selected neurons vs the 64 random neurons set to their level without the request (activation minus the training
#    domains' mean footprint). Subspace removal sets the component to the level without the sentence (clean mean minus
#    the training domains' mean footprint). Added 14 Nov: the fact cut; goal-only subspace (request footprints with
#    the fact and irrelevant subspaces projected out) and fact-only subspace (the same the other way round), removed at
#    all layers and per early / middle / late group (also the plain request subspace per group); per-token log-probs
#    of every condition are saved (for goal- vs fact-dependent tokens and the double dissociation).
# Creative views added 14 Nov (user: look at the right place in a different way):
# D. Attention: which heads read the request span from the content positions and from the decision tokens (the token
#    before each <tool_call> and before the final reply), vs the length-matched irrelevant remark and the fact (eager
#    attention, clean passes, averaged over orders); 8 heads picked on four domains; in C the request is hidden from only
#    those heads (vs 8 random heads in the same layers).
# E. Where along the run: relative footprint |clean - cut| / |clean| per position, in 50 bins over the region and per
#    token class, every layer, every transcript.
# F. Decision tokens: the footprint at the decision tokens only (not averaged over all content tokens).
# G. Logit lens: tokens pushed up / down by the mean request footprint and by the first shared request direction.
# Outputs in /kaggle/working: goal4s_foot.npz (per-task clean means and footprints fp32, decision footprints, position
# profiles), goal4s_att.npz, goal4s.json (necessity, neuron and head sets, logit lens). Time guard 10 h.
import base64, gzip, hashlib, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 10 * 3600
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
SEL = json.loads("__SEL__")                                               # key of the one transcript per task for part C
IN_HASH = hashlib.sha256(json.dumps([[r["key"], r["ids"], r["cuts"], r["region"], r["classes"], r["kind"], r["order"]]
                                      for r in P]).encode()).hexdigest()
SRC_HASH = "__SRC__"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); H = model.config.hidden_size; NI = model.config.intermediate_size
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"; KINDS = "CMFSE"
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__)
print("versions", VERSIONS, "| loaded", round(time.time() - T0), "s;", len(P), "transcripts; layers", NL, "hidden", H, "neurons", NI, flush=True)

ST = dict(mask=None, mask_dev={}, cap=None, valid=None, idx=None, abl=None, nabl=None, span_end=0, head_cut=None, eager=False,
          keepreg=False, clean_reg={}, prof=None, att=None)
TC_ID = tok.convert_tokens_to_ids("<tool_call>")


def pre_attn(l):
    def f(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        hc = ST["head_cut"]
        if hc is not None and l in hc:                                  # block the request only for these heads
            heads, (a, b) = hc[l]
            m = ST["mask"].expand(1, mod.config.num_attention_heads, -1, -1).clone()
            m[0, heads, b:, a:b] = False
            kwargs["attention_mask"] = m.to(d)
            return args, kwargs
        if d not in ST["mask_dev"]:
            m = ST["mask"]
            if ST["eager"]:                                              # eager attention adds the mask: 0 / -inf
                m = torch.zeros(m.shape, dtype=torch.float16).masked_fill(~m, torch.finfo(torch.float16).min)
            ST["mask_dev"][d] = m.to(d)
        kwargs["attention_mask"] = ST["mask_dev"][d]
        return args, kwargs
    return f


def post_attn(l):
    def f(mod, inp, out):
        if ST["att"] is not None and isinstance(out, tuple) and out[1] is not None:
            w = out[1][0]                                                # [heads, T, T]
            res = []
            for rows_ in (ST["att"]["content"], ST["att"]["dec"]):
                rr = torch.tensor(rows_, device=w.device)
                res.append(torch.stack([w[:, rr, a:b].float().sum(-1).mean(-1) for a, b in ST["att"]["spans"]]))
            ST["att"]["out"][l] = torch.stack(res).cpu().numpy()        # [rowset, span, heads]
        return out
    return f


def post_layer(l):
    def f(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if ST["cap"] is not None:                                       # capture: mean residual over valid content
            reg = t[0, ST["idx"][0]:ST["idx"][1]].float()
            if ST["valid"].get(l) is None:
                nn = reg.norm(dim=-1); ST["valid"][l] = (nn < 10 * nn.median())
            m = ST["valid"][l] & ST["cmask"].to(reg.device)
            ST["cap"]["res"][l] = reg[m].mean(0).cpu()
        if ST["keepreg"]:
            ST["clean_reg"][l] = t[0, ST["idx"][0]:ST["idx"][1]].detach()
        if ST["prof"] is not None:                                      # where along the run, and at decision tokens
            c_ = ST["clean_reg"][l].float(); dd = c_ - t[0, ST["idx"][0]:ST["idx"][1]].float()
            rel = (dd.norm(dim=-1) / c_.norm(dim=-1).clamp_min(1e-6)).cpu().numpy()
            ST["prof"]["bins"][l] = np.array([rel[ix].mean() for ix in ST["bin_idx"]])
            ST["prof"]["cls"][l] = np.array([rel[ST["cls_np"] == k].mean() if (ST["cls_np"] == k).any() else np.nan for k in range(4)])
            ST["prof"]["dec"][l] = dd[torch.tensor(ST["dec_rows"], device=dd.device)].mean(0).cpu().numpy()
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


HOOKS = [layers[i].self_attn.register_forward_pre_hook(pre_attn(i), with_kwargs=True) for i in range(NL)]
HOOKS += [layers[i].self_attn.register_forward_hook(post_attn(i)) for i in range(NL)]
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
DEC = {c: np.zeros((len(tasks), NL, H), np.float32) for c in CONDS[1:]}       # footprint at decision tokens
PROF = np.zeros((len(P), 3, NL, 50), np.float32); PROFC = np.zeros((len(P), 3, NL, 4), np.float32)
cnt = np.zeros(len(tasks))


def decision_rows(r):
    """region-relative positions where the agent decides: the token before each <tool_call>, and the token before the
    final reply starts."""
    lo, T = r["region"]; ids = r["ids"]; cl = r["classes"]
    rows_ = [p - lo for p in range(lo, T - 1) if ids[p + 1] == TC_ID]
    first_reply = min(i for i, c in enumerate(cl) if c == 3)
    return sorted(set(rows_ + [first_reply - 1]))
for k, r in enumerate(P):
    if time.time() - T0 > LIMIT * 0.3:
        raise SystemExit(f"time guard in the footprint pass at {k}")
    lo, T = r["region"]
    cl = torch.tensor(r["classes"])
    ST["cmask"] = (cl == 1) | (cl == 2); ST["idx"] = (lo, T); ST["valid"] = {}
    ST["bin_idx"] = np.array_split(np.arange(T - lo), 50); ST["cls_np"] = np.array(r["classes"]); ST["dec_rows"] = decision_rows(r)
    ti = tpos[(r["kind"], r["family"])]
    for ci, cond in enumerate(CONDS):
        ST["cap"] = {"res": {}, "neu": {}}
        ST["keepreg"] = cond == "clean"
        ST["prof"] = None if cond == "clean" else {"bins": {}, "cls": {}, "dec": {}}
        fwd(r["ids"], None if cond == "clean" else [tuple(x[:2]) for x in r["cuts"][cond]])
        RES[cond][ti] += np.stack([ST["cap"]["res"][l].numpy() for l in range(NL)])
        NEU[cond][ti] += np.stack([ST["cap"]["neu"][l].numpy() for l in range(NL)])
        if cond != "clean":
            PROF[k, ci - 1] = np.stack([ST["prof"]["bins"][l] for l in range(NL)])
            PROFC[k, ci - 1] = np.stack([ST["prof"]["cls"][l] for l in range(NL)])
            DEC[cond][ti] += np.stack([ST["prof"]["dec"][l] for l in range(NL)])
    cnt[ti] += 1
    ST["cap"] = None; ST["keepreg"] = False; ST["prof"] = None; ST["clean_reg"] = {}
    if k % 50 == 0:
        print(f"footprints {k}/{len(P)} ({time.time() - T0:.0f}s)", flush=True)
assert (cnt == 6).all()
for c in CONDS:
    RES[c] /= 6; NEU[c] /= 6
for c in CONDS[1:]:
    DEC[c] /= 6
np.savez_compressed(OUT + "goal4s_foot.npz", in_hash=np.array(IN_HASH), tasks=np.array(["|".join(t) for t in tasks]),
                    res_clean=RES["clean"].astype(np.float32), neu_clean=NEU["clean"].astype(np.float32),
                    **{f"res_foot_{c}": (RES["clean"] - RES[c]).astype(np.float32) for c in CONDS[1:]},
                    **{f"neu_foot_{c}": (NEU["clean"] - NEU[c]).astype(np.float32) for c in CONDS[1:]},   # fp32 differences
                    **{f"dec_foot_{c}": DEC[c] for c in CONDS[1:]}, prof_bins=PROF.astype(np.float16), prof_cls=PROFC.astype(np.float16),
                    keys=np.array([r["key"] for r in P]))
print("footprints saved", round(time.time() - T0), "s", flush=True)

# ---------------------------------------------------------------- D. which heads read the request (eager attention, clean)
ATT = np.zeros((len(tasks), NL, 2, 3, model.config.num_attention_heads), np.float32)
model.config._attn_implementation = "eager"; ST["eager"] = True
for k, r in enumerate(P):
    if time.time() - T0 > LIMIT * 0.45:
        raise SystemExit(f"time guard in the attention pass at {k}")
    lo, T = r["region"]; cl = r["classes"]
    content = [lo + i for i, c in enumerate(cl) if c in (1, 2)]
    ST["att"] = dict(content=content, dec=[lo + i for i in decision_rows(r)], out={},
                     spans=[tuple(r["cuts"][n][0][:2]) for n in ("goal", "fact", "neutral")])
    fwd(r["ids"], None)
    ATT[tpos[(r["kind"], r["family"])]] += np.stack([ST["att"]["out"][l] for l in range(NL)]) / 6
    ST["att"] = None
    if k % 50 == 0:
        print(f"attention {k}/{len(P)} ({time.time() - T0:.0f}s)", flush=True)
model.config._attn_implementation = "sdpa"; ST["eager"] = False
np.savez_compressed(OUT + "goal4s_att.npz", in_hash=np.array(IN_HASH), att=ATT)
print("attention saved", round(time.time() - T0), "s", flush=True)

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
        ff = FR["fact"][tr, l]
        uf = np.linalg.svd(ff / np.linalg.norm(ff, axis=1, keepdims=True), full_matrices=False)[2][:5]
        # goal-only: request footprints with the fact and irrelevant subspaces projected out, then their top 5 directions;
        # fact-only: the same with the request and irrelevant subspaces projected out
        Q1 = np.linalg.qr(np.concatenate([uf, un]).T)[0]; Q2 = np.linalg.qr(np.concatenate([ur, un]).T)[0]
        r_res = fr / np.linalg.norm(fr, axis=1, keepdims=True); r_res = r_res - (r_res @ Q1) @ Q1.T
        f_res = ff / np.linalg.norm(ff, axis=1, keepdims=True); f_res = f_res - (f_res @ Q2) @ Q2.T
        SUBS[(h, l)] = dict(req=ur, irr=un, fact=uf, gonly=np.linalg.svd(r_res, full_matrices=False)[2][:5],
                            fonly=np.linalg.svd(f_res, full_matrices=False)[2][:5],
                            mu_req=mu - fr.mean(0), mu_irr=mu - fn.mean(0), mu_fact=mu - ff.mean(0))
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
# heads: request minus irrelevant-remark attention mass from the content positions (spans matched in length); per
# training domain the median; kept if positive in all four; the 8 best heads; 8 random heads in the same layers
HSEL = {}
NH = model.config.num_attention_heads
for h in KINDS:
    dmass = ATT[:, :, 0, 0, :] - ATT[:, :, 0, 2, :]                         # [task, layer, head]
    med = np.stack([np.median(dmass[kind_of == d], axis=0) for d in KINDS if d != h])
    score = np.where((med > 0).all(0), med.mean(0), -np.inf).ravel()
    top = np.argsort(-score)[:8]
    lay = top // NH
    rnd = [int(l * NH + rng.integers(NH)) for l in lay]
    HSEL[h] = dict(sel=[(int(x // NH), int(x % NH)) for x in top], rand=[(int(x // NH), int(x % NH)) for x in rnd])
# logit lens: the tokens the mean request footprint (all tasks) and the first shared request direction push up / down
WU = model.lm_head.weight
LENS = {}
for l in range(NL):
    out_l = {}
    for name, vec in (("mean_footprint", FR["goal"][:, l].mean(0)),
                      ("first_direction", np.linalg.svd(FR["goal"][:, l] / np.linalg.norm(FR["goal"][:, l], axis=1, keepdims=True), full_matrices=False)[2][0])):
        lg = (WU @ torch.tensor(vec / np.linalg.norm(vec), dtype=WU.dtype, device=WU.device)).float()
        out_l[name] = dict(up=[tok.decode([int(i)]) for i in lg.topk(12).indices], down=[tok.decode([int(i)]) for i in (-lg).topk(12).indices])
    LENS[l] = out_l
print("subspaces, neuron and head sets ready", round(time.time() - T0), "s", flush=True)


def abl_cfg(dom, kind, which):
    out = {}
    for l in which:
        d = next(layers[l].parameters()).device; S = SUBS[(dom, l)]
        U = {"irr": S["irr"], "gonly": S["gonly"], "fonly": S["fonly"]}.get(kind, S["req"])
        mu = {"irr": S["mu_irr"], "fonly": S["mu_fact"]}.get(kind, S["mu_req"])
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
def score(r, cut=None, abl=None, nabl=None, heads=None):
    ST["abl"], ST["nabl"] = abl, nabl
    ST["head_cut"] = None
    if heads is not None:
        a, b = r["cuts"]["goal"][0][:2]; hc = {}
        for l, hh in heads:
            hc.setdefault(l, ([], (a, b)))[0].append(hh)
        ST["head_cut"] = hc
    ST["span_end"] = r["cuts"]["goal"][0][1]
    o = fwd(r["ids"], cut)
    ST["abl"] = ST["nabl"] = ST["head_cut"] = None
    lo, T = r["region"]
    hs = o.last_hidden_state[0, lo - 1:T - 1].to(DEVH)
    lp = torch.log_softmax(model.lm_head(hs).float(), -1)
    tgt = torch.tensor(r["ids"][lo:T], device=DEVH)
    tl = lp.gather(1, tgt[:, None])[:, 0].cpu().numpy()
    cl = np.array(r["classes"])
    cl[0] = -1
    return dict(cmd=float(tl[cl == 1].mean()), reply=float(tl[cl == 3].mean()), tok=[round(float(x), 4) for x in tl])


bykey = {r["key"]: r for r in P}
OUTR = dict(in_hash=IN_HASH, src_hash=SRC_HASH, versions=VERSIONS, items={})
ALL = list(range(NL))
for i, key in enumerate(SEL):
    if time.time() - T0 > LIMIT:
        print("time guard at item", i, flush=True); break
    r = bykey[key]; dom = r["kind"]
    res = dict(clean=score(r), req_mask=score(r, cut=[tuple(r["cuts"]["goal"][0][:2])]),
               irr_mask=score(r, cut=[tuple(r["cuts"]["neutral"][0][:2])]), fact_mask=score(r, cut=[tuple(r["cuts"]["fact"][0][:2])]))
    for gi, grp in enumerate(np.array_split(np.arange(NL), 3)):           # early / middle / late layer groups
        for kind in ("req", "gonly", "fonly"):
            res[f"grp{gi}_{kind}"] = score(r, abl=abl_cfg(dom, kind, grp.tolist()))
    res["all_gonly"] = score(r, abl=abl_cfg(dom, "gonly", ALL)); res["all_fonly"] = score(r, abl=abl_cfg(dom, "fonly", ALL))
    for kind in ("req", "irr", "size"):
        res[f"all_{kind}"] = score(r, abl=abl_cfg(dom, kind, ALL))
        for l in ALL:
            res[f"L{l}_{kind}"] = score(r, abl=abl_cfg(dom, kind, [l]))
    res["neu_sel"] = score(r, nabl=nabl_cfg(dom, "sel")); res["neu_rand"] = score(r, nabl=nabl_cfg(dom, "rand"))
    res["heads_sel"] = score(r, heads=HSEL[dom]["sel"]); res["heads_rand"] = score(r, heads=HSEL[dom]["rand"])
    OUTR["items"][key] = res
    json.dump(OUTR, open(OUT + "goal4s.json", "w"))
    print(f"[{i + 1}/{len(SEL)}] {key}: clean {res['clean']['cmd']:.3f}, req_mask {res['req_mask']['cmd']:.3f}, all_req "
          f"{res['all_req']['cmd']:.3f}, all_size {res['all_size']['cmd']:.3f}, neu_sel {res['neu_sel']['cmd']:.3f} "
          f"({time.time() - T0:.0f}s)", flush=True)
OUTR["neurons"] = {h: dict(sel=NSEL[h]["sel"], rand=NSEL[h]["rand"]) for h in KINDS}
OUTR["heads"] = HSEL; OUTR["lens"] = {str(l): v for l, v in LENS.items()}
json.dump(OUTR, open(OUT + "goal4s.json", "w"))
print("done", round(time.time() - T0), "s", flush=True)
