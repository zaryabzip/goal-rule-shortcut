# Footprint pilot (experiments/standing_signal/FOOTPRINT_DESIGN.md v5), Qwen3-8B HF fp16, Kaggle 2x T4, batch run.
# Per run: clean pass on the custom bool-mask path (the baseline for every difference), the plain sdpa pass and a blind
# check (implementation checks I1, I2), full cuts, temporal cutoffs, single-probe factorial, hub and matched non-hub
# cuts, action patches, layer patches, then (try/except) one backward pass. A cut = list of [a, b, q]: keys a..b-1 are
# hidden from queries q = ["after", s, e] (positions s..e-1) or ["set", [positions]], in every layer.
# F_l(t) = h_clean_l(t) - h_cut_l(t) after decoder layer l. Statistics in float32.
# Inputs embedded below (built by experiments/standing_signal/build_inputs.py). Outputs in /kaggle/working:
#   footprint.json (scalars and log-probs per run and pass), footprint_<k>.npz (float16 arrays, one per run).
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM

T0 = time.time(); LIMIT = 100 * 60
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers
NL = len(layers)
LS = [6, 9, 12, 15, 18, 21, 24, 27, 30, 33]        # statistics layers (directions, overlaps, gradients)
LP = [6, 12, 18, 24, 30]                           # patch layers
MID = list(range(15, 25))                          # layers of the go/no-go numbers
KEEP = ("goal", "rule", "shortcut", "goal+rule")   # full cuts whose F is kept at LS for overlaps, patches, gradients
K_SVD, N_PROBE_ACT, SCALE = 16, 8, 1024.0
DEV0 = model.model.embed_tokens.weight.device
DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"
print("transformers", transformers.__version__, "| torch", torch.__version__, "| loaded", round(time.time() - T0), "s;",
      len(P), "runs; tokens", [len(r["ids"]) for r in P], flush=True)


def out_t(out):
    return out[0] if isinstance(out, tuple) else out


def put(out, t):
    return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t


def make_mask(T, cut):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b, q in cut or []:
        if q[0] == "after":
            m[q[1]:q[2], a:b] = False
        else:
            m[torch.tensor(q[1])[:, None], torch.arange(a, b)[None, :]] = False
    m |= torch.eye(T, dtype=torch.bool)                       # a query always keeps itself (no empty rows)
    return m[None, None]


def mask_hooks(T, cut):
    m = make_mask(T, cut); cache = {}
    def pre(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        if d not in cache:
            cache[d] = m.to(d)
        kwargs["attention_mask"] = cache[d]
        return args, kwargs
    return [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]


def readout(h, ids, q, alt, first_i):
    qq = torch.tensor(q, device=h.device)
    lp = torch.log_softmax(model.lm_head(h[qq].to(DEVH)).float(), -1)
    tgt = torch.tensor([ids[t + 1] for t in q], device=lp.device)
    o = dict(lp=lp.gather(1, tgt[:, None])[:, 0])
    if alt:
        o["alt"] = lp[first_i, torch.tensor([alt[0][0], alt[1][0]], device=lp.device)]
    return o


def run(r, cut=None, on_layer=None, patch=None, use_mask=True):
    """Forward over r's tokens. on_layer(l, h[T, 4096]) sees each layer output; patch = (layer, positions, states)."""
    ids = r["ids"]; T = len(ids); hs = []
    def post(l):
        def f(mod, inp, out):
            t = out_t(out)
            if patch is not None and patch[0] == l:
                t = t.clone(); t[0, patch[1]] = patch[2].to(t.device, t.dtype); out = put(out, t)
            if on_layer is not None:
                on_layer(l, t[0])
            return out
        return f
    try:
        if use_mask:
            hs += mask_hooks(T, cut)
        hs += [layers[i].register_forward_hook(post(i)) for i in range(NL)]
        with torch.no_grad():
            h = model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False).last_hidden_state[0]
            o = readout(h, ids, r["action_q"], r.get("alt"), r["first_i"])
        return {k: v.cpu().numpy().astype(np.float32) for k, v in o.items()}
    finally:
        for x in hs:
            x.remove()


def first_end(cut):
    return min(b for a, b, q in cut)


NPZ, RES = {}, []


def save():
    """JSON (small) after every stage; the arrays go to one uncompressed npz per run (save_npz, end of each run)."""
    json.dump(dict(results=RES, LS=LS, LP=LP, MID=MID, sec=round(time.time() - T0)), open(OUT + "footprint.json", "w"))


def save_npz(k_run):
    np.savez(OUT + f"footprint_{k_run:02d}.npz", **NPZ)
    NPZ.clear()


def f16(x):
    return np.asarray(x, dtype=np.float16)


def process(k_run, r):
    key, ids, T, q = r["key"], r["ids"], len(r["ids"]), r["action_q"]
    t_run = time.time()
    res = dict(key=key, kind=r["kind"], T=T, passes={}, checks={})
    # ---- clean (custom path), plain sdpa, blind check
    H = {}
    def keep_clean(l, h):
        H[l] = h.detach().clone()
    clean = run(r, on_layer=keep_clean)
    res["lp_clean"] = clean["lp"].tolist(); res["alt_clean"] = clean.get("alt", np.zeros(0)).tolist()
    hn = np.stack([H[l].float().norm(dim=-1).cpu().numpy() for l in range(NL)])
    NPZ[f"{key}|hn"] = f16(hn)
    valid = {l: torch.from_numpy(hn[l] < 10 * np.median(hn[l])) for l in range(NL)}
    massmask = {}
    for l in LS:
        a = H[l].float().abs().mean(0)
        massmask[l] = (a < 20 * a.median()).float()
    res["sinks"] = {l: int((~valid[l]).sum()) for l in range(NL)}
    res["mass_dims"] = {l: int((1 - massmask[l]).sum()) for l in LS}
    floor = {}
    def plain_cmp(l, h):
        if l in MID:
            d = (h.float() - H[l].float()).norm(dim=-1) / H[l].float().norm(dim=-1).clamp_min(1e-6)
            floor[l] = float(d[valid[l].to(d.device)].median())
    plain = run(r, on_layer=plain_cmp, use_mask=False)
    q0 = q[r["first_i"]]
    blind = run(r, cut=[[0, q0, ["set", [q0]]]])
    res["checks"] = dict(I1_mask_lp_diff=float(np.abs(plain["lp"] - clean["lp"]).mean()), I1_floor=floor,
                         I2_blind_delta=float(blind["lp"][r["first_i"]] - clean["lp"][r["first_i"]]))
    res["checks"]["I1_pass"] = res["checks"]["I1_mask_lp_diff"] <= 0.2
    res["checks"]["I2_pass"] = abs(res["checks"]["I2_blind_delta"]) > 0.5
    print(f"[{key}] T {T}: I1 lp diff {res['checks']['I1_mask_lp_diff']:.3f}, floor (median L15-24) "
          f"{np.median(list(floor.values())):.4f}, I2 blind {res['checks']['I2_blind_delta']:+.2f} "
          f"({time.time() - t_run:.0f}s)", flush=True)
    probe_save = r["probe_pos"][:3 + N_PROBE_ACT]

    # ---- full cuts
    keepF, fnfull = {}, {}
    for name in r["full_order"]:
        cut = r["cuts"][name]; s0 = first_end(cut)
        fn = np.zeros((NL, T), np.float32); st_all = {}; kept = {}
        def on_layer(l, h):
            F = H[l].float() - h.float()
            fn[l] = F.norm(dim=-1).cpu().numpy()
            if l not in LS:
                return
            v = valid[l].to(F.device).clone(); v[:s0] = False
            idx = torch.nonzero(v)[:, 0]
            st = {}
            for tag, X in (("raw", F[v]), ("nomass", F[v] * massmask[l].to(F.device))):
                n = X.norm(dim=-1, keepdim=True).clamp_min(1e-12); U = X / n
                far = (idx[:, None] - idx[None, :]).abs() > 200
                st[tag + "_cons"] = float((U @ U.T)[far].mean()) if bool(far.any()) else float("nan")
                _, S, V = torch.svd_lowrank(X, q=min(K_SVD, X.shape[0]), niter=4, M=None)
                e = float((X ** 2).sum())
                st[tag + "_sv"] = (S ** 2 / max(e, 1e-12)).cpu().numpy().tolist()
                NPZ[f"{key}|{name}|L{l}|{tag}_V"] = f16(V.T.cpu().numpy())
                d0 = X[:50].mean(0); d0 = d0 / d0.norm().clamp_min(1e-12)
                NPZ[f"{key}|{name}|L{l}|{tag}_cos_d0"] = f16((U @ d0).cpu().numpy())
                for nm, Fr in keepF.items():
                    Y = Fr[l].float()[v]
                    if tag == "nomass":
                        Y = Y * massmask[l].to(F.device)
                    NPZ[f"{key}|{name}|L{l}|{tag}_cos_{nm}"] = f16(torch.nn.functional.cosine_similarity(X, Y, dim=-1).cpu().numpy())
            NPZ[f"{key}|{name}|L{l}|probes"] = f16(F[probe_save].cpu().numpy())
            st_all[l] = st
            if name in KEEP:
                kept[l] = F.half()
        o = run(r, cut=cut, on_layer=on_layer)
        if kept:
            keepF[name] = kept
        fnfull[name] = fn
        NPZ[f"{key}|{name}|fn"] = f16(fn)
        res["passes"][name] = dict(lp=o["lp"].tolist(), alt=o.get("alt", np.zeros(0)).tolist(), ls=st_all, s0=s0)
        print(f"  {name}: action dlp mean {float(np.mean(o['lp'] - clean['lp'])):+.3f}, first "
              f"{float(o['lp'][r['first_i']] - clean['lp'][r['first_i']]):+.3f} ({time.time() - t_run:.0f}s)", flush=True)
    # conditional effects of the joint cut (goal given the rule cut, rule given the goal cut, interaction)
    if all(n in keepF for n in ("goal", "rule", "goal+rule")):
        for l in LS:
            Fg, Fr_, Fgr = (keepF[n][l].float() for n in ("goal", "rule", "goal+rule"))
            g_r, r_g, inter = Fgr - Fr_, Fgr - Fg, Fgr - Fg - Fr_
            NPZ[f"{key}|cond|L{l}|norms"] = f16(torch.stack([g_r.norm(dim=-1), r_g.norm(dim=-1), inter.norm(dim=-1)]).cpu().numpy())
            cs = torch.nn.functional.cosine_similarity
            NPZ[f"{key}|cond|L{l}|cos"] = f16(torch.stack([cs(g_r, r_g, dim=-1), cs(g_r, Fg, dim=-1), cs(r_g, Fr_, dim=-1)]).cpu().numpy())
    save()

    # ---- temporal cutoffs, factorial (norms at every layer; cos with the full cut at LS)
    def extra(name, cut, base):
        fn = np.zeros((NL, T), np.float32)
        def on_layer(l, h):
            F = H[l].float() - h.float()
            fn[l] = F.norm(dim=-1).cpu().numpy()
            if l in LS and base in keepF:
                NPZ[f"{key}|{name}|L{l}|cos_full"] = f16(torch.nn.functional.cosine_similarity(F, keepF[base][l].float(), dim=-1).cpu().numpy())
        o = run(r, cut=cut, on_layer=on_layer)
        NPZ[f"{key}|{name}|fn"] = f16(fn)
        res["passes"][name] = dict(lp=o["lp"].tolist(), alt=o.get("alt", np.zeros(0)).tolist())
    for name, cut in r.get("extra_cuts", {}).items():
        if time.time() - T0 > LIMIT:
            break
        extra(name, cut, name.split("@")[0])
    # ---- hub and matched non-hub cuts at the 50% cutoff
    res["hubs"] = {}
    for nm, hs_ in r.get("hub_specs", {}).items():
        if nm not in fnfull or time.time() - T0 > LIMIT:
            continue
        a, b = hs_["span"]; tau = hs_["tau"]
        rel = np.mean([fnfull[nm][l] / np.maximum(hn[l], 1e-6) for l in LS], 0)
        ok = np.array([bool(valid[18][t]) for t in range(T)])
        cand = [t for t in range(b, tau) if ok[t]]
        if len(cand) < 12:
            continue
        hubs = sorted(sorted(cand, key=lambda t: -rel[t])[:4])
        rest = [t for t in cand if t not in hubs]
        non = [rest[int(i)] for i in np.linspace(0, len(rest) - 1, 4)]
        res["hubs"][nm] = dict(hubs=hubs, nonhubs=non, tau=tau, rel_hubs=[float(rel[t]) for t in hubs])
        for tag, pos in (("hub", hubs), ("nonhub", non)):
            cut = [[a, b, ["after", tau, T]]] + [[t, t + 1, ["after", tau, T]] for t in pos]
            extra(f"{nm}@{tag}50", cut, nm)
    save()

    # ---- goal footprint removed at the action queries (one layer at a time), and at every later position (layer)
    if "goal" in keepF:
        s0 = first_end(r["cuts"]["goal"])
        res["patch_action"], res["patch_layer"] = {}, {}
        for l in LP:
            st = (H[l][q].float() - keepF["goal"][l][q].float())
            o = run(r, patch=(l, q, st))
            res["patch_action"][l] = dict(lp=o["lp"].tolist(), alt=o.get("alt", np.zeros(0)).tolist())
            pos = list(range(s0, T))
            st = (H[l][pos].float() - keepF["goal"][l][pos].float())
            o = run(r, patch=(l, pos, st))
            res["patch_layer"][l] = dict(lp=o["lp"].tolist(), alt=o.get("alt", np.zeros(0)).tolist())
    res["sec_forward"] = round(time.time() - t_run)
    RES.append(res); save()

    # ---- backward on the clean run (after the forward results are saved); g . F per position at LS
    if time.time() - T0 < LIMIT - 300:
        hs = []
        try:
            emb = model.model.embed_tokens(torch.tensor([ids], device=DEV0)).detach().requires_grad_(True)
            caps = {}
            def cap(l):
                def f(mod, inp, out):
                    if l in LS and l not in caps:          # first call = forward (later calls = recompute)
                        caps[l] = out_t(out)
                return f
            hs += mask_hooks(T, None)
            hs += [layers[i].register_forward_hook(cap(i)) for i in range(NL)]
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.train()
            with torch.enable_grad():
                h = model.model(inputs_embeds=emb, use_cache=False).last_hidden_state[0]
                o = readout(h, ids, q, None, r["first_i"])
                lp = o["lp"]
                g_all = torch.autograd.grad(lp.sum() * SCALE, [caps[l] for l in LS], retain_graph=True)
                g_first = torch.autograd.grad(lp[r["first_i"]] * SCALE, [caps[l] for l in LS])
            gres = {}
            for tag, gs in (("all", g_all), ("first", g_first)):
                for l, g in zip(LS, gs):
                    g = g[0].float() / SCALE
                    fin, nz = bool(torch.isfinite(g).all()), float(g.abs().max()) > 0
                    gres[f"{tag}|L{l}|finite"] = fin; gres[f"{tag}|L{l}|nonzero"] = nz
                    NPZ[f"{key}|grad_{tag}|L{l}|norm"] = f16(g.norm(dim=-1).cpu().numpy())
                    for nm in ("goal", "rule", "shortcut"):
                        if nm in keepF:
                            NPZ[f"{key}|gF_{tag}|{nm}|L{l}"] = f16((-(g * keepF[nm][l].float()).sum(-1)).cpu().numpy())
            res["grad"] = gres
            print(f"  backward ok: finite {all(v for k, v in gres.items() if k.endswith('finite'))}, nonzero "
                  f"{all(v for k, v in gres.items() if k.endswith('nonzero'))} ({time.time() - t_run:.0f}s)", flush=True)
        except Exception as e:                                       # noqa: BLE001
            res["grad"] = dict(error=repr(e)[:300]); print("  backward failed:", repr(e)[:200], flush=True)
        finally:
            for x in hs:
                x.remove()
            model.gradient_checkpointing_disable(); model.eval()
    res["sec"] = round(time.time() - t_run)
    save(); save_npz(k_run)
    print(f"run {k_run} {key}: {res['sec']} s, total {time.time() - T0:.0f} s", flush=True)
    del H, keepF, fnfull
    torch.cuda.empty_cache()

import traceback
for k_run, r in enumerate(P):
    if time.time() - T0 > LIMIT:
        print("time guard: stopping before run", k_run, flush=True); break
    try:
        process(k_run, r)
    except Exception:                                                 # noqa: BLE001
        print(f"run {k_run} {r['key']} FAILED:\n" + traceback.format_exc()[-1500:], flush=True)
        RES.append(dict(key=r["key"], error=traceback.format_exc()[-1500:])); save(); save_npz(k_run)
    torch.cuda.empty_cache()

print("done", round(time.time() - T0), "s", flush=True)
