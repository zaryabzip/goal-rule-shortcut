# Goal v4: IS THE STANDING SIGNAL USED? (user, 14 Nov: "I need to know if the signal is used"). Qwen3-8B HF fp16,
# Kaggle 2x T4, teacher-forced, the same 50 transcripts (one order per task) as goal4s / goal4h.
# Problem with every removal so far: the request stays readable, so later tokens can read it again. Here re-reading is
# blocked and only the standing states can carry the goal:
#   late cut  = the request hidden only from the region (the agent's later work, after the third tool output); every
#               earlier position still saw it, so its states carry whatever the model keeps of the goal;
#   early cut = the request hidden only from the positions between the request and the region (the region can read it).
#   late cut + removal = late cut, and in the positions between the request and the region the component along a
#               5-dim subspace (all 36 layers) is set to the no-sentence level: the other four domains' request subspace,
#               their irrelevant-remark subspace, or the same amount as the request subspace along a random direction.
# Also: clean, the full request cut, and the request-subspace removal in prefix + region without any cut.
# Read: per-token log-probs of the region (scored in analyze_goal4u.py). Output /kaggle/working/goal4u.json. Guard 3 h.
import base64, gzip, hashlib, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM

T0 = time.time(); LIMIT = 3 * 3600
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
SEL = json.loads("__SEL__")
SRC_HASH = "__SRC__"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); H = model.config.hidden_size
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"; KINDS = "CMFSE"
print("versions", torch.__version__, transformers.__version__, "| loaded", round(time.time() - T0), "s", flush=True)
ST = dict(mask=None, mask_dev={}, cap=None, valid=None, abl=None, rng=None)


def pre_attn(mod, args, kwargs):
    d = kwargs["hidden_states"].device
    if d not in ST["mask_dev"]:
        ST["mask_dev"][d] = ST["mask"].to(d)
    kwargs["attention_mask"] = ST["mask_dev"][d]
    return args, kwargs


def post_layer(l):
    def f(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if ST["cap"] is not None:
            lo, T = ST["cap"]["idx"]
            reg = t[0, lo:T].float()
            if ST["valid"].get(l) is None:
                nn = reg.norm(dim=-1); ST["valid"][l] = nn < 10 * nn.median()
            m = ST["valid"][l] & ST["cap"]["cmask"].to(reg.device)
            ST["cap"]["res"][l] = reg[m].mean(0).cpu()
        if ST["abl"] is not None and l in ST["abl"]:
            kind, U, mu, v = ST["abl"][l]; p0, p1 = ST["rng"]
            x = t[0, p0:p1].float()
            pr = ((x - mu) @ U.T) @ U
            if kind == "size":
                pr = pr.norm(dim=-1, keepdim=True) * v
            t = t.clone(); t[0, p0:p1] = (x - pr).to(t.dtype)
            out = (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return out
    return f


for i in range(NL):
    layers[i].self_attn.register_forward_pre_hook(pre_attn, with_kwargs=True)
    layers[i].register_forward_hook(post_layer(i))


def mask(T, cuts):
    """cuts: (a, b, r0, r1) = query rows r0..r1-1 cannot see keys a..b-1."""
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b, r0, r1 in cuts:
        m[r0:r1, a:b] = False
    return m[None, None]


def fwd(ids, cuts):
    ST["mask"] = mask(len(ids), cuts); ST["mask_dev"] = {}
    with torch.no_grad():
        return model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False)


# ---------------------------------------------------------------- footprints (request and irrelevant cuts), all layers
tasks = sorted({(r["kind"], r["family"]) for r in P}); kind_of = np.array([t[0] for t in tasks]); tpos = {t: i for i, t in enumerate(tasks)}
RES = {c: np.zeros((len(tasks), NL, H)) for c in ("clean", "goal", "neutral")}
for k, r in enumerate(P):
    if time.time() - T0 > LIMIT * 0.5:
        raise SystemExit(f"time guard in the footprint pass at {k}")
    lo, T = r["region"]; cl = torch.tensor(r["classes"]); ST["valid"] = {}
    for c in ("clean", "goal", "neutral"):
        ST["cap"] = dict(idx=(lo, T), cmask=(cl == 1) | (cl == 2), res={})
        a, b = r["cuts"][c][0][:2] if c != "clean" else (0, 0)
        fwd(r["ids"], [] if c == "clean" else [(a, b, b, T)])
        RES[c][tpos[(r["kind"], r["family"])]] += np.stack([ST["cap"]["res"][l].numpy() for l in range(NL)]) / 6
    ST["cap"] = None
    if k % 50 == 0:
        print(f"footprints {k}/{len(P)} ({time.time() - T0:.0f}s)", flush=True)
rng = np.random.default_rng(2026); SUB = {}
for l in range(NL):
    rawR = RES["clean"][:, l] - RES["goal"][:, l]; rawN = RES["clean"][:, l] - RES["neutral"][:, l]
    fR = rawR / np.linalg.norm(rawR, axis=1, keepdims=True); fN = rawN / np.linalg.norm(rawN, axis=1, keepdims=True)
    v = rng.normal(size=H); v /= np.linalg.norm(v)
    for h in KINDS:
        tr = kind_of != h; mu = RES["clean"][tr, l].mean(0)
        SUB[(h, l)] = dict(req=np.linalg.svd(fR[tr], full_matrices=False)[2][:5], irr=np.linalg.svd(fN[tr], full_matrices=False)[2][:5],
                           mu_req=mu - rawR[tr].mean(0), mu_irr=mu - rawN[tr].mean(0), v=v)
print("subspaces ready", round(time.time() - T0), "s", flush=True)


def abl(dom, kind):
    out = {}
    for l in range(NL):
        d = next(layers[l].parameters()).device; S = SUB[(dom, l)]
        U = S["irr"] if kind == "irr" else S["req"]; mu = S["mu_irr"] if kind == "irr" else S["mu_req"]
        T_ = lambda a: torch.tensor(a, dtype=torch.float32, device=d)
        out[l] = (kind, T_(U), T_(mu), T_(S["v"]))
    return out


def score(r, cuts=(), ab=None, rng_=None):
    ST["abl"], ST["rng"] = ab, rng_
    o = fwd(r["ids"], list(cuts))
    ST["abl"] = None
    lo, T = r["region"]
    lp = torch.log_softmax(model.lm_head(o.last_hidden_state[0, lo - 1:T - 1].to(DEVH)).float(), -1)
    return [round(float(x), 4) for x in lp.gather(1, torch.tensor(r["ids"][lo:T], device=DEVH)[:, None])[:, 0].cpu().numpy()]


# check: a late cut over zero rows equals clean; a late cut from the request end equals the full cut
r0 = next(r for r in P if r["key"] == SEL[0]); a0, b0 = r0["cuts"]["goal"][0][:2]; T0_ = len(r0["ids"])
c_ = np.array(score(r0)); e_ = np.array(score(r0, [(a0, b0, T0_, T0_)])); f_ = np.array(score(r0, [(a0, b0, b0, T0_)]))
g_ = np.array(score(r0, [(a0, b0, b0, r0["region"][0] - 1), (a0, b0, r0["region"][0] - 1, T0_)]))
CHECK = dict(empty_vs_clean=float(np.abs(c_ - e_).max()), split_vs_full=float(np.abs(f_ - g_).max()))
print("check", CHECK, flush=True)
assert CHECK["empty_vs_clean"] < 1e-6 and CHECK["split_vs_full"] < 1e-6, CHECK
RESU = dict(src_hash=SRC_HASH, check=CHECK, items={})
bykey = {r["key"]: r for r in P}
for i, key in enumerate(SEL):
    if time.time() - T0 > LIMIT:
        print("time guard at", i, flush=True); break
    r = bykey[key]; dom = r["kind"]; a, b = r["cuts"]["goal"][0][:2]; lo, T = r["region"]
    late, early = [(a, b, lo - 1, T)], [(a, b, b, lo - 1)]       # lo - 1 predicts the first region token
    res = dict(clean=score(r), req_mask=score(r, [(a, b, b, T)]), late_cut=score(r, late), early_cut=score(r, early),
               late_abl_req=score(r, late, abl(dom, "req"), (b, lo - 1)), late_abl_irr=score(r, late, abl(dom, "irr"), (b, lo - 1)),
               late_abl_size=score(r, late, abl(dom, "size"), (b, lo - 1)), late_abl_req_all=score(r, late, abl(dom, "req"), (b, T)),
               abl_req_all=score(r, (), abl(dom, "req"), (b, T)))
    RESU["items"][key] = res
    json.dump(RESU, open(OUT + "goal4u.json", "w"))
    print(f"[{i + 1}/{len(SEL)}] {key} ({time.time() - T0:.0f}s)", flush=True)
print("done", round(time.time() - T0), "s", flush=True)
