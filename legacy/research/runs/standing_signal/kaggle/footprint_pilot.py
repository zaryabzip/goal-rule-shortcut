# Footprint pilot (experiments/standing_signal/FOOTPRINT_DESIGN.md v5), Qwen3-8B HF fp16, Kaggle 2x T4, batch run.
# Per run: clean pass on the custom bool-mask path (the baseline for every difference), the plain sdpa pass and a blind
# check (implementation checks I1, I2), full cuts, temporal cutoffs, single-probe factorial, hub and matched non-hub
# cuts, action patches, layer patches, then (try/except) one backward pass. A cut = list of [a, b, q]: keys a..b-1 are
# hidden from queries q = ["after", s, e] (positions s..e-1) or ["set", [positions]], in every layer.
# F_l(t) = h_clean_l(t) - h_cut_l(t) after decoder layer l. Statistics in float32.
# Inputs embedded below (built by experiments/standing_signal/build_inputs.py). Outputs in /kaggle/working:
#   footprint.json (scalars and log-probs per run and pass), footprint.npz (float16 arrays). Saved after every run.
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM

T0 = time.time(); LIMIT = 100 * 60
P = json.loads(gzip.decompress(base64.b64decode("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")))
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
    json.dump(dict(results=RES, LS=LS, LP=LP, MID=MID, sec=round(time.time() - T0)), open(OUT + "footprint.json", "w"))
    np.savez_compressed(OUT + "footprint.npz", **NPZ)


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
    save()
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
        RES.append(dict(key=r["key"], error=traceback.format_exc()[-1500:])); save()
    torch.cuda.empty_cache()

print("done", round(time.time() - T0), "s", flush=True)
