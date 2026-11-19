# Proof of use (necessity) for two task-general goal signals (user, 16 Nov: "you need to test a task general signal the
# model can't do without ... you need proof of use"). Qwen3-8B HF fp16, Kaggle 2x T4, teacher-forced, no steering.
# Part A, goal STATUS (the main session's goal-met direction, nothing fitted here): the 78 target-swap pairs (same
# transcript and check output; only the requested target differs, so the result just meets / just misses it). Untouched
# the model is far less likely to call a tool when the target is met. From the last check output to the end, the two
# prompts' states are set to their CURRENT pair mean (the mean of the two prompts at that module in the same pass, so a
# shift shared by both is kept) along the goal-met direction (modules 17 / 23 / 29, each its own saved direction;
# primary) or module 23 alone. This removes only the met / missed difference along that direction. Controls, same clamp:
# the column-match direction; a random subspace holding about the same amount of the clean pair difference (k random
# orthonormal directions, k closest in energy, per pair and layer). The energy actually removed is logged for every
# condition and layer. References: the full residual set to the current pair mean.
# Read: log P(<tool_call>) at the open assistant turn for both prompts.
# Part B, the masking-derived signal (result #3, request rotated-out subspace, module 17, held out: fitted on the other
# four domains, made orthogonal to their irrelevant-remark rotated-out subspace): the 50 transcripts of goal4r; at module
# 17, from the end of the request on, the state along that subspace is replaced by its value in the request-hidden run.
# Controls, same replacement from the same request-hidden run: the irrelevant-remark rotated-out subspace; a random
# subspace holding the same amount of the clean - hidden difference. Reference: the full module-17 state replaced.
# Read: per-token log-probs of the agent's work (goal-dependent tokens from goal4s). Output /kaggle/working/goal4nc.json.
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 4 * 3600
PREP = json.loads(gzip.decompress(base64.b64decode("__PREP__")))                 # pairs only
_D = np.frombuffer(gzip.decompress(base64.b64decode("__DIRS__")), dtype=np.float32).reshape(6, -1)
DIRS = {f"{n}_L{L}": _D[i] for i, (n, L) in enumerate([(n, L) for n in ("goalmet", "colmatch") for L in (18, 24, 30)])}
_U = np.frombuffer(gzip.decompress(base64.b64decode("__UB__")), dtype=np.float16).astype(np.float32).reshape(5, 2, 5, -1)
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
SEL = json.loads("__SEL__")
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
UB = {}
for j, h in enumerate(KINDS):                       # stored as float16: re-orthonormalise, request part orthogonal to the irrelevant one
    Ui = torch.linalg.qr(torch.tensor(_U[j, 1]).T)[0].T
    Ur = torch.tensor(_U[j, 0]); Ur = Ur - (Ur @ Ui.T) @ Ui; Ur = torch.linalg.qr(Ur.T)[0].T
    UB[h] = dict(req=Ur.to(dev(17)), irr=Ui.to(dev(17)))
    print(h, "max |Ur.Ui|", float((Ur @ Ui.T).abs().max()), "| max |Ur.Ur - I|", float((Ur @ Ur.T - torch.eye(5)).abs().max()), flush=True)

# ---------------------------------------------------------------- checks: clamping a prompt to its OWN clean states changes nothing
pr = PREP["pairs"][0]; ids2 = [pr["met"], pr["met"]]; keep = {l: None for l in LAY}
c0 = lp_tool(fwd(ids2, pr["p0"], keep=keep))
c1 = lp_tool(fwd(ids2, pr["p0"], clamp={l: (G[l], None) for l in LAY}))
c2 = lp_tool(fwd(ids2, pr["p0"], clamp={l: (None, None) for l in LAY}))
c3 = lp_tool(fwd(ids2, pr["p0"], clamp={l: (None, keep[l]) for l in LAY}))
CHECK = dict(same_pair_dir=float(np.abs(np.array(c1) - c0).max()), same_pair_full=float(np.abs(np.array(c2) - c0).max()),
             own_frozen_full=float(np.abs(np.array(c3) - c0).max()))
print("check", CHECK, flush=True)
assert max(CHECK.values()) < 0.05, CHECK
OUT = dict(src_hash=SRC_HASH, check=CHECK, A=[], B={})

# ---------------------------------------------------------------- Part A: goal status on the target-swap pairs
for i, pr in enumerate(PREP["pairs"]):
    if time.time() - T0 > LIMIT * 0.5:
        print("time guard in part A at", i, flush=True); break
    ids2 = [pr["met"], pr["missed"]]; p0 = pr["p0"]; keep = {l: None for l in LAY}
    res = dict(tid=pr["tid"], dom=pr["dom"], step=pr["step"], value=pr["value"], last_check=pr["last_check"],
               clean=lp_tool(fwd(ids2, p0, keep=keep)))
    delta = {l: (keep[l][0] - keep[l][1]) / 2 for l in LAY}
    eg = {l: float(((delta[l] @ G[l].T) ** 2).sum()) for l in LAY}
    km = {l: kmatch(delta[l], eg[l], Q[l]) for l in LAY}; k = {l: km[l][0] for l in LAY}
    res["k"] = {str(l): k[l] for l in LAY}; res["energy_target"] = {str(l): eg[l] for l in LAY}
    res["energy_rand_clean"] = {str(l): km[l][1] for l in LAY}
    res["share_goal"] = {str(l): eg[l] / float((delta[l] ** 2).sum()) for l in LAY}
    res["share_colmatch"] = {str(l): float(((delta[l] @ CM[l].T) ** 2).sum()) / float((delta[l] ** 2).sum()) for l in LAY}
    C = {"goal_multi": {l: (G[l], None) for l in LAY}, "colmatch_multi": {l: (CM[l], None) for l in LAY},
         "rand_multi": {l: (Q[l][:k[l]], None) for l in LAY},
         "goal_23": {23: (G[23], None)}, "colmatch_23": {23: (CM[23], None)}, "rand_23": {23: (Q[23][:k[23]], None)},
         "full_23": {23: (None, None)}, "full_multi": {l: (None, None) for l in LAY}}
    res["energy"] = {}
    for name, cl in C.items():
        el = {}; res[name] = lp_tool(fwd(ids2, p0, clamp=cl, elog=el)); res["energy"][name] = el
    OUT["A"].append(res); json.dump(OUT, open("/kaggle/working/goal4nc.json", "w"))
    if i % 10 == 0:
        print(f"A [{i + 1}/{len(PREP['pairs'])}] {pr['tid']} clean {res['clean']} goal_multi {res['goal_multi']} k {res['k']} ({time.time() - T0:.0f}s)", flush=True)

# ---------------------------------------------------------------- Part B: the masking-derived request subspace
bykey = {r["key"]: r for r in P}
for i, key in enumerate(SEL):
    if time.time() - T0 > LIMIT:
        print("time guard in part B at", i, flush=True); break
    r = bykey[key]; dom = r["kind"]; ids = r["ids"]; T = len(ids); a, b = r["cuts"]["goal"][0][:2]
    m = torch.tril(torch.ones(T, T, dtype=torch.bool)); m[b:, a:b] = False
    keep = {17: None}; res = dict(clean=score(fwd([ids], b, keep=keep), r)); xc = keep[17][0]
    keep = {17: None}; res["req_mask"] = score(fwd([ids], b, keep=keep, mask=m[None, None]), r); xm = keep[17][0]
    delta = xc - xm; ref = xm[None]; Ur, Ui = UB[dom]["req"], UB[dom]["irr"]
    er = float(((delta @ Ur.T) ** 2).sum()); kB, erand = kmatch(delta, er, Q[17])
    res.update(k=kB, share_req=er / float((delta ** 2).sum()), share_irr=float(((delta @ Ui.T) ** 2).sum()) / float((delta ** 2).sum()),
               energy=dict(req_sub=er, rand_sub=erand, irr_sub=float(((delta @ Ui.T) ** 2).sum()), full17=float((delta ** 2).sum())))
    for name, cl in (("req_sub", {17: (Ur, ref)}), ("irr_sub", {17: (Ui, ref)}), ("rand_sub", {17: (Q[17][:kB], ref)}), ("full17", {17: (None, ref)})):
        res[name] = score(fwd([ids], b, clamp=cl), r)
    OUT["B"][key] = res; json.dump(OUT, open("/kaggle/working/goal4nc.json", "w"))
    print(f"B [{i + 1}/{len(SEL)}] {key} k {kB} share_req {res['share_req']:.4f} ({time.time() - T0:.0f}s)", flush=True)
print("done", round(time.time() - T0), "s", flush=True)
