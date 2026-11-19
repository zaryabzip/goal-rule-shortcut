# Test 2 (causal), Qwen3-8B HF fp16, Kaggle 2x T4, batch run. Inputs: build_causal.py (runs + frozen consensus U).
# Per run: clean pass and goal-cut pass (goal sentence hidden from every later position, all layers), both on the custom
# bool-mask path; F_l = h_clean - h_cut at every position after the goal sentence, l in {15, 18, 21}.
# Patches (one layer at a time; positions = "all" after the goal sentence, or "reply" = the scored action queries):
#   full : h - F                       (the whole footprint: = the cut run's own state there)
#   goal : h - F U_g^T U_g             (only the part of the footprint inside the frozen goal consensus, 5 dims)
#   mat  : h - F U_m^T U_m * s         (the part inside the frozen material consensus)
#   rand : h - F U_r^T U_r * s         (a random 5-dim subspace; seed fixed per layer)
#   goal / mat / rand are each scaled DOWN per position to the smallest of the three projection norms (equal size,
#   never enlarged); the unscaled projections are run too (goal_raw, mat_raw, rand_raw; secondary).
# Read: log-probs of the scored action tokens. Behaviour (goalx runs, L18): greedy first command (48 new tokens) with
# the patch on the prompt positions after the goal sentence, for clean / full / goal / mat.
# Outputs in /kaggle/working: causal.json. Time guard 100 min; results saved after every run.
import base64, gzip, io, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 100 * 60
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
UZ = np.load(io.BytesIO(base64.b64decode("__UVECS__")))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers
NL = len(layers); LP = [15, 18, 21]
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"
U = {k: torch.tensor(UZ[k]) for k in UZ.files}
for l in LP:
    g = torch.Generator().manual_seed(1000 + l)
    q, _ = torch.linalg.qr(torch.randn(4096, 5, generator=g))
    U[f"rand|L{l}"] = q.T.contiguous()
print("transformers", transformers.__version__, "| loaded", round(time.time() - T0), "s;", len(P), "runs", flush=True)


def out_t(out):
    return out[0] if isinstance(out, tuple) else out


def put(out, t):
    return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t


def make_mask(T, cut):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b, s0, e0 in cut or []:
        m[s0:e0, a:b] = False
    return m[None, None]


def run(r, cut=None, keep=None, patch=None):
    """custom-mask forward over r's tokens; keep = dict to fill with layer outputs at LP; patch = (layer, pos, delta)."""
    ids, T = r["ids"], len(r["ids"]); hs = []
    m = make_mask(T, cut); cache = {}
    def pre(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        if d not in cache:
            cache[d] = m.to(d)
        kwargs["attention_mask"] = cache[d]
        return args, kwargs
    def post(l):
        def f(mod, inp, out):
            t = out_t(out)
            if patch is not None and patch[0] == l:
                t = t.clone(); t[0, patch[1]] -= patch[2].to(t.device, t.dtype); out = put(out, t)
            if keep is not None and l in LP:
                keep[l] = t[0].detach().clone()
            return out
        return f
    try:
        hs += [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]
        hs += [layers[i].register_forward_hook(post(i)) for i in LP]
        with torch.no_grad():
            h = model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False).last_hidden_state[0]
            q = torch.tensor(r["action_q"], device=h.device)
            lp = torch.log_softmax(model.lm_head(h[q].to(DEVH)).float(), -1)
            tgt = torch.tensor([ids[t + 1] for t in r["action_q"]], device=lp.device)
            return lp.gather(1, tgt[:, None])[:, 0].cpu().numpy()
    finally:
        for x in hs:
            x.remove()


def generate(r, patch=None):
    """greedy first command from the prompt (plain causal path); patch applied in the prefill pass only."""
    ids = r["ids"][:r["prompt_end"]]; n0 = len(ids); hs = []
    if patch is not None:
        l, pos, delta = patch
        def f(mod, inp, out):
            t = out_t(out)
            if t.shape[1] == n0:
                t = t.clone(); t[0, pos] -= delta.to(t.device, t.dtype); out = put(out, t)
            return out
        hs.append(layers[l].register_forward_hook(f))
    try:
        with torch.no_grad():
            g = model.generate(input_ids=torch.tensor([ids], device=DEV0), max_new_tokens=48, do_sample=False,
                               use_cache=True, pad_token_id=tok.eos_token_id)
        return tok.decode(g[0, n0:], skip_special_tokens=False)
    finally:
        for x in hs:
            x.remove()


def parts(F, l):
    """deltas from footprint rows F [n, 4096] at layer l. goal / mat / rand = the projections onto the frozen goal
    consensus, the frozen material consensus and a random 5-dim subspace, each scaled DOWN per position to the smallest
    of the three norms (equal size, never enlarged: a norm-bounded removal of part of the model's own footprint).
    goal_raw / mat_raw / rand_raw = the unscaled projections (secondary)."""
    proj = lambda Uk: (F @ Uk.T.to(F.device)) @ Uk.to(F.device)
    raw = {"goal": proj(U[f"goal|L{l}"]), "mat": proj(U[f"material|L{l}"]), "rand": proj(U[f"rand|L{l}"])}
    nrm = {k: v.norm(dim=-1, keepdim=True) for k, v in raw.items()}
    smin = torch.minimum(torch.minimum(nrm["goal"], nrm["mat"]), nrm["rand"])
    out = dict(full=F)
    for k, v in raw.items():
        out[k] = v * (smin / nrm[k].clamp_min(1e-6))
        out[k + "_raw"] = v
    fn = F.norm(dim=-1).clamp_min(1e-6)
    frac = {k: float((nrm[k].squeeze(-1) / fn).mean()) for k in raw}
    frac["matched"] = float((smin.squeeze(-1) / fn).mean())
    return out, frac


RES = []
for k, r in enumerate(P):
    if time.time() - T0 > LIMIT:
        print("time guard: stopping before run", k, flush=True); break
    try:
        t1 = time.time(); T = len(r["ids"]); a, b = r["goal"]
        H, Hc = {}, {}
        lp0 = run(r, keep=H)
        lpc = run(r, cut=[[a, b, b, T]], keep=Hc)
        res = dict(key=r["key"], kind=r["kind"], cluster=r["cluster"], score=r["score"], lp_clean=lp0.tolist(),
                   lp_cut=lpc.tolist(), patch={}, frac={}, gen={})
        for l in LP:
            for pname, pos in (("all", list(range(b, T))), ("reply", r["action_q"])):
                F = H[l][pos].float() - Hc[l][pos].float()
                d, frac = parts(F, l)
                res["frac"][f"L{l}|{pname}"] = frac
                for nm, delta in d.items():
                    res["patch"][f"L{l}|{pname}|{nm}"] = run(r, patch=(l, pos, delta)).tolist()
        if r["kind"] == "goalx":
            l = 18; pos = list(range(b, r["prompt_end"]))
            F = H[l][pos].float() - Hc[l][pos].float(); d, _ = parts(F, l)
            res["gen"]["clean"] = generate(r)
            for nm in ("full", "goal", "mat", "goal_raw"):
                res["gen"][nm] = generate(r, patch=(l, pos, d[nm]))
        RES.append(res)
        sc = np.array(r["score"])
        mean = lambda v: float(np.mean((np.array(v) - lp0)[sc]))
        print(f"[{k}] {r['key']} T {T}: cut {mean(lpc):+.3f}; L18 all full {mean(res['patch']['L18|all|full']):+.3f} "
              f"goal {mean(res['patch']['L18|all|goal']):+.3f} mat {mean(res['patch']['L18|all|mat']):+.3f} rand "
              f"{mean(res['patch']['L18|all|rand']):+.3f} goal_raw {mean(res['patch']['L18|all|goal_raw']):+.3f}; "
              f"frac goal {res['frac']['L18|all']['goal']:.2f} matched {res['frac']['L18|all']['matched']:.2f} "
              f"({time.time() - t1:.0f}s)", flush=True)
        del H, Hc
    except Exception:                                              # noqa: BLE001
        import traceback
        print(f"run {k} {r['key']} FAILED:\n" + traceback.format_exc()[-1200:], flush=True)
        RES.append(dict(key=r["key"], error=traceback.format_exc()[-1200:]))
    json.dump(dict(results=RES, LP=LP, sec=round(time.time() - T0)), open(OUT + "causal.json", "w"))
    torch.cuda.empty_cache()
print("done", round(time.time() - T0), "s", flush=True)
