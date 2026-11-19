# Held-out STATUS SUBSPACE: can the model do without it? (user, 16 Nov: "sure ... just do it"). Qwen3-8B HF fp16,
# Kaggle 2x T4, teacher-forced, no steering. goal4nc showed the single goal-met direction carries about a fifth of the
# met / missed next-move gap on the target-swap pairs, while the full module-23 state carries all of it. Here: the
# met - missed pair differences at module 23 (= saved layer 24), from the last check output to the end, are collected
# for the 78 aligned target-swap pairs; for each held-out domain (M, F, S, E) the top-k directions of the OTHER three
# domains' differences (uncentred SVD) form the status subspace, k = 1, 2, 4, 8, 16, 32. On the held-out domain's
# pairs both prompts are set to their current pair mean along that subspace at module 23 (removes only the met /
# missed difference there). Control: a random subspace holding about the same amount of that pair's difference (k
# random orthonormal directions, k closest in energy). References: the goal-met direction alone; the full state.
# Read: log P(<tool_call>) at the open assistant turn. Output /kaggle/working/goal4ss.json.
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 3 * 3600
PREP = json.loads(gzip.decompress(base64.b64decode("__PREP__")))                 # pairs only
_D = np.frombuffer(gzip.decompress(base64.b64decode("__DIRS__")), dtype=np.float32).reshape(6, -1)
DIRS = {f"{n}_L{L}": _D[i] for i, (n, L) in enumerate([(n, L) for n in ("goalmet", "colmatch") for L in (18, 24, 30)])}
SRC_HASH = "__SRC__"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); H = model.config.hidden_size
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
TC_ID = tok.convert_tokens_to_ids("<tool_call>"); LAY = {17: 18, 23: 24, 29: 30}; KINDS = "CMFSE"
dev = lambda l: next(layers[l].parameters()).device
print("versions", torch.__version__, transformers.__version__, "| loaded", round(time.time() - T0), "s", flush=True)
ST = dict(mask=None, mask_dev={}, keep=None, clamp=None, p0=0, elog=None)


def pre_attn(mod, args, kwargs):
    if ST["mask"] is not None:
        d = kwargs["hidden_states"].device
        if d not in ST["mask_dev"]:
            ST["mask_dev"][d] = ST["mask"].to(d)
        kwargs["attention_mask"] = ST["mask_dev"][d]
    return args, kwargs


def post_layer(l):
    def f(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if ST["keep"] is not None and l in ST["keep"]:
            ST["keep"][l] = t[:, ST["p0"]:].detach().float().clone()       # [B, n, H]
        c = ST["clamp"]
        if c is not None and l in c:
            U, ref = c[l]                     # U [k, H] fp32 (None = every dimension); ref [B, n, H], or None = current pair mean
            t = t.clone(); x = t[:, ST["p0"]:].float()
            if ref is None:
                ref = x.mean(0, keepdim=True).expand_as(x)
            dx = x - ref
            if U is None:
                e = float((dx ** 2).sum()); x = ref.clone()
            else:
                pr_ = dx @ U.T; e = float((pr_ ** 2).sum()); x = x - pr_ @ U
            if ST["elog"] is not None:
                ST["elog"][str(l)] = e
            t[:, ST["p0"]:] = x.to(t.dtype)
            out = (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return out
    return f


for i in range(NL):
    layers[i].self_attn.register_forward_pre_hook(pre_attn, with_kwargs=True)
    layers[i].register_forward_hook(post_layer(i))


def fwd(batch, p0, keep=None, clamp=None, mask=None, elog=None):
    ST.update(mask=mask, mask_dev={}, keep=keep, clamp=clamp, p0=p0, elog=elog)
    with torch.no_grad():
        o = model.model(input_ids=torch.tensor(batch, device=DEV0), use_cache=False)
    ST.update(keep=None, clamp=None, mask=None, mask_dev={}, elog=None)
    return o.last_hidden_state


def lp_tool(hs):
    return torch.log_softmax(model.lm_head(hs[:, -1].to(DEVH)).float(), -1)[:, TC_ID].tolist()


def score(hs, r):
    lo, T = r["region"]
    lp = torch.log_softmax(model.lm_head(hs[0, lo - 1:T - 1].to(DEVH)).float(), -1)
    return [round(float(x), 4) for x in lp.gather(1, torch.tensor(r["ids"][lo:T], device=DEVH)[:, None])[:, 0].cpu().numpy()]


def kmatch(delta, target, Q):
    """k (>= 1) whose first k random directions hold the energy closest to `target`; returns (k, energy held)."""
    cs = torch.cumsum(((delta @ Q.T) ** 2).sum(0), 0)
    k = int(torch.argmin((cs - target).abs())) + 1
    return k, float(cs[k - 1])


gen = torch.Generator().manual_seed(2026)
Q = {l: torch.linalg.qr(torch.randn(H, H, generator=gen).to(dev(l)))[0].T.contiguous() for l in LAY}   # rows orthonormal
G = {l: torch.tensor(DIRS[f"goalmet_L{L}"], device=dev(l))[None] for l, L in LAY.items()}
CM = {l: torch.tensor(DIRS[f"colmatch_L{L}"], device=dev(l))[None] for l, L in LAY.items()}
G = {l: v / v.norm() for l, v in G.items()}; CM = {l: v / v.norm() for l, v in CM.items()}

# ---------------------------------------------------------------- checks: identical prompts in the pair -> nothing changes
LS = 23; KS = [1, 2, 4, 8, 16, 32]; pairs = PREP["pairs"]
pr = pairs[0]; ids2 = [pr["met"], pr["met"]]
c0 = lp_tool(fwd(ids2, pr["p0"])); c1 = lp_tool(fwd(ids2, pr["p0"], clamp={LS: (Q[LS][:32], None)}))
CHECK = dict(same_pair_sub=float(np.abs(np.array(c1) - c0).max())); print("check", CHECK, flush=True)
assert max(CHECK.values()) < 0.05, CHECK
OUT = dict(src_hash=SRC_HASH, check=CHECK, ks=KS, fit={}, A=[])

# ---------------------------------------------------------------- stage 1: clean pair differences at module 23
CLEAN, DEL = [], []
for i, pr in enumerate(pairs):
    keep = {LS: None}; CLEAN.append(lp_tool(fwd([pr["met"], pr["missed"]], pr["p0"], keep=keep)))
    DEL.append(((keep[LS][0] - keep[LS][1]) / 2).cpu())
print("stage 1 done", round(time.time() - T0), "s", flush=True)
dom = np.array([p["dom"] for p in pairs]); SUB = {}
for h in "MFSE":
    X = torch.cat([DEL[i] for i in range(len(pairs)) if dom[i] != h]).to(dev(LS))
    V = torch.linalg.svd(X, full_matrices=False)[2][:max(KS)].contiguous(); SUB[h] = V
    Xh = torch.cat([DEL[i] for i in range(len(pairs)) if dom[i] == h]).to(dev(LS)); tot = float((Xh ** 2).sum())
    OUT["fit"][h] = dict(n_fit_rows=int(X.shape[0]),
                         heldout_share={k: float(((Xh @ V[:k].T) ** 2).sum()) / tot for k in KS},
                         goalmet_in_sub={k: float((V[:k] @ G[LS][0]).norm()) for k in KS})
    print(h, OUT["fit"][h], flush=True)

# ---------------------------------------------------------------- stage 2: clamp the held-out subspace
for i, pr in enumerate(pairs):
    if time.time() - T0 > LIMIT:
        print("time guard at", i, flush=True); break
    h = pr["dom"]; ids2 = [pr["met"], pr["missed"]]; p0 = pr["p0"]; delta = DEL[i].to(dev(LS)); tot = float((delta ** 2).sum())
    res = dict(tid=pr["tid"], dom=h, step=pr["step"], value=pr["value"], last_check=pr["last_check"], clean=CLEAN[i],
               share={}, krand={}, energy={})
    for k in KS:
        U = SUB[h][:k]; e = float(((delta @ U.T) ** 2).sum()); kr, er = kmatch(delta, e, Q[LS])
        res["share"][k] = e / tot; res["krand"][k] = kr
        el = {}; res[f"sub{k}"] = lp_tool(fwd(ids2, p0, clamp={LS: (U, None)}, elog=el)); res["energy"][f"sub{k}"] = el.get(str(LS))
        el = {}; res[f"rand{k}"] = lp_tool(fwd(ids2, p0, clamp={LS: (Q[LS][:kr], None)}, elog=el)); res["energy"][f"rand{k}"] = el.get(str(LS))
    el = {}; res["goal"] = lp_tool(fwd(ids2, p0, clamp={LS: (G[LS], None)}, elog=el)); res["energy"]["goal"] = el.get(str(LS))
    res["full"] = lp_tool(fwd(ids2, p0, clamp={LS: (None, None)}))
    OUT["A"].append(res); json.dump(OUT, open("/kaggle/working/goal4ss.json", "w"))
    if i % 10 == 0:
        print(f"[{i + 1}/{len(pairs)}] {pr['tid']} clean {res['clean']} sub8 {res['sub8']} rand8 {res['rand8']} ({time.time() - T0:.0f}s)", flush=True)
print("done", round(time.time() - T0), "s", flush=True)
