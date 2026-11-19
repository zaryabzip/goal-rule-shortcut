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
