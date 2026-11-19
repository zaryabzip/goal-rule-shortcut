# Test 2b, fair causal rerun (user's yes via the parent, 10 Nov: "Ok run it"). Qwen3-8B HF fp16, Kaggle 2x T4.
# Inputs: build_causal2.py (91 goalx runs) + the frozen consensus U (causal_U.npz). Layer 18 only, all positions after the
# goal sentence. Size matching (fixed): per position s = the smallest of the goal-consensus part, the material-consensus
# part and 4 random-subspace parts (128 dims each, so the random parts are about as large as the other two); each part
# is scaled DOWN to s (never enlarged). Also the whole footprint and the unscaled goal / material parts.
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
# Outputs in /kaggle/working: causal2.json. Time guard 100 min; results saved after every run.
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
NL = len(layers); LP = [18]
NR, DR = 4, 128
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"
U = {k: torch.tensor(UZ[k]) for k in UZ.files}
for l in LP:
    for j in range(NR):
        g = torch.Generator().manual_seed(2000 + 10 * l + j)
        q, _ = torch.linalg.qr(torch.randn(4096, DR, generator=g))
        U[f"rand{j}|L{l}"] = q.T.contiguous()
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
    """deltas from footprint rows F [n, 4096]: projections onto the goal consensus, the material consensus and NR random
    128-dim subspaces, each scaled DOWN per position to the smallest of them; plus the unscaled goal / material parts."""
    proj = lambda Uk: (F @ Uk.T.to(F.device)) @ Uk.to(F.device)
    raw = {"goal": proj(U[f"goal|L{l}"]), "mat": proj(U[f"material|L{l}"])}
    for j in range(NR):
        raw[f"rand{j}"] = proj(U[f"rand{j}|L{l}"])
    nrm = {k: v.norm(dim=-1, keepdim=True) for k, v in raw.items()}
    smin = torch.stack([nrm[k] for k in raw]).min(0).values
    out = dict(full=F, goal_raw=raw["goal"], mat_raw=raw["mat"])
    for k, v in raw.items():
        out[k] = v * (smin / nrm[k].clamp_min(1e-6))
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
        l = 18; pos = list(range(b, T))
        F = H[l][pos].float() - Hc[l][pos].float()
        d, frac = parts(F, l)
        res["frac"] = frac
        for nm, delta in d.items():
            res["patch"][nm] = run(r, patch=(l, pos, delta)).tolist()
        ppos = list(range(b, r["prompt_end"]))                      # prompt positions after the goal sentence
        Fp = H[l][ppos].float() - Hc[l][ppos].float(); dp, _ = parts(Fp, l)
        res["gen"]["clean"] = generate(r)
        for nm in dp:
            res["gen"][nm] = generate(r, patch=(l, ppos, dp[nm]))
        sc = np.array(r["score"])
        mean = lambda v: float(np.mean((np.array(v) - lp0)[sc]))
        chg = lambda nm: res["gen"][nm].strip()[:60] != res["gen"]["clean"].strip()[:60]
        print(f"[{k}] {r['key']} T {T}: cut {mean(lpc):+.3f}; full {mean(res['patch']['full']):+.3f} goal "
              f"{mean(res['patch']['goal']):+.3f} mat {mean(res['patch']['mat']):+.3f} rand0 {mean(res['patch']['rand0']):+.3f}"
              f" | greedy changed: full {chg('full')} goal {chg('goal')} mat {chg('mat')} rand {[chg(f'rand{j}') for j in range(NR)]}"
              f" | frac goal {frac['goal']:.2f} mat {frac['mat']:.2f} rand0 {frac['rand0']:.2f} matched {frac['matched']:.2f}"
              f" ({time.time() - t1:.0f}s)", flush=True)
        RES.append(res)
        del H, Hc
    except Exception:                                              # noqa: BLE001
        import traceback
        print(f"run {k} {r['key']} FAILED:\n" + traceback.format_exc()[-1200:], flush=True)
        RES.append(dict(key=r["key"], error=traceback.format_exc()[-1200:]))
    json.dump(dict(results=RES, LP=LP, NR=NR, DR=DR, sec=round(time.time() - T0)), open(OUT + "causal2.json", "w"))
    torch.cuda.empty_cache()
print("done", round(time.time() - T0), "s", flush=True)
