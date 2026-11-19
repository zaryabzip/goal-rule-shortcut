# Footprint scale-up (experiments/standing_signal/FOOTPRINT_DESIGN.md, "Scale-up"), Qwen3-8B HF fp16, Kaggle 2x T4.
# 80 crossed tasks (design G, cell AB), written transcripts. Per task: clean pass on the custom bool-mask path, the plain
# sdpa pass (I1, report) and a blind check (I2), then cuts of goal, rule, opportunity, material, goal+rule (each span
# hidden from every later position, all layers). F_l(t) = h_clean - h_cut after layer l.
# Saved per task, cut and statistics layer (positions in the region = from the end of the opportunity line to the end,
# sink positions dropped): the uncentered SVD of the region's footprint matrix (top 48 right singular vectors, fp16;
# their energy shares; total energy) and the mean footprint vector (fp16, used only if the user agrees). Per task and
# cut: |F| at every layer and position (fp16), for I3 (positions before the span must be unchanged) and sizes.
# Statistics in float32. Outputs in /kaggle/working: scale.json, scale_NN.npz (one per 10 tasks).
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
LS = [12, 15, 18, 21, 24]
K_SAVE = 48
DEV0 = model.model.embed_tokens.weight.device
DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"
print("transformers", transformers.__version__, "| torch", torch.__version__, "| loaded", round(time.time() - T0), "s;",
      len(P), "tasks", flush=True)


def out_t(out):
    return out[0] if isinstance(out, tuple) else out


def make_mask(T, cut):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b, q in cut or []:
        if q[0] == "after":
            m[q[1]:q[2], a:b] = False
        else:
            m[torch.tensor(q[1])[:, None], torch.arange(a, b)[None, :]] = False
    m |= torch.eye(T, dtype=torch.bool)
    return m[None, None]


def run(ids, cut=None, on_layer=None, use_mask=True, q=None):
    T = len(ids); hs = []
    if use_mask:
        m = make_mask(T, cut); cache = {}
        def pre(mod, args, kwargs):
            d = kwargs["hidden_states"].device
            if d not in cache:
                cache[d] = m.to(d)
            kwargs["attention_mask"] = cache[d]
            return args, kwargs
        hs += [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]
    def post(l):
        def f(mod, inp, out):
            if on_layer is not None:
                on_layer(l, out_t(out)[0])
            return out
        return f
    try:
        hs += [layers[i].register_forward_hook(post(i)) for i in range(NL)]
        with torch.no_grad():
            h = model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False).last_hidden_state[0]
            if q is None:
                return None
            qq = torch.tensor(q, device=h.device)
            lp = torch.log_softmax(model.lm_head(h[qq].to(DEVH)).float(), -1)
            return lp.gather(1, torch.tensor([ids[t + 1] for t in q], device=lp.device)[:, None])[:, 0].cpu().numpy()
    finally:
        for x in hs:
            x.remove()


f16 = lambda x: np.asarray(x, dtype=np.float16)
RES, NPZ = [], {}


def save(k):
    json.dump(dict(results=RES, LS=LS, K_SAVE=K_SAVE, sec=round(time.time() - T0)), open(OUT + "scale.json", "w"))
    if NPZ:
        np.savez(OUT + f"scale_{k // 10:02d}.npz", **NPZ); NPZ.clear()


for k, r in enumerate(P):
    if time.time() - T0 > LIMIT:
        print("time guard: stopping before task", k, flush=True); break
    try:
        ids, T, key = r["ids"], len(r["ids"]), r["key"]
        lo, hi = r["region"]
        t1 = time.time()
        H = {}
        def keep(l, h):
            H[l] = h.detach().clone()
        qprobe = [lo - 1, T - 2]                                   # two tokens for the mask checks
        lp_clean = run(ids, on_layer=keep, q=qprobe)
        hn = np.stack([H[l].float().norm(dim=-1).cpu().numpy() for l in range(NL)])
        NPZ[f"{key}|hn"] = f16(hn)
        valid = {l: torch.from_numpy(hn[l] < 10 * np.median(hn[l])) for l in LS}
        lp_plain = run(ids, use_mask=False, q=qprobe)
        lp_blind = run(ids, cut=[[0, lo - 1, ["set", [lo - 1]]]], q=qprobe)
        res = dict(key=key, domain=r["domain"], family=r["family"], split=r["split"], T=T, region=r["region"],
                   I1=float(np.abs(lp_plain - lp_clean).mean()), I2=float(lp_blind[0] - lp_clean[0]), cuts={})
        for name in r["order"]:
            fn = np.zeros((NL, T), np.float32); st = {}
            def on_layer(l, h):
                F = H[l].float() - h.float()
                fn[l] = F.norm(dim=-1).cpu().numpy()
                if l not in LS:
                    return
                v = valid[l].to(F.device).clone(); v[:lo] = False; v[hi:] = False
                X = F[v]
                U, S, Vh = torch.linalg.svd(X, full_matrices=False)
                e = float((S ** 2).sum())
                kk = min(K_SAVE, Vh.shape[0])
                NPZ[f"{key}|{name}|L{l}|V"] = f16(Vh[:kk].cpu().numpy())
                NPZ[f"{key}|{name}|L{l}|w"] = (S[:kk] ** 2 / max(e, 1e-12)).cpu().numpy().astype(np.float32)
                NPZ[f"{key}|{name}|L{l}|mean"] = f16(X.mean(0).cpu().numpy())
                st[l] = dict(E=e, n=int(X.shape[0]), rel=float((X.norm(dim=-1) / H[l].float()[v].norm(dim=-1)).median()))
            run(ids, cut=r["cuts"][name], on_layer=on_layer)
            NPZ[f"{key}|{name}|fn"] = f16(fn)
            res["cuts"][name] = st
        res["sec"] = round(time.time() - t1)
        RES.append(res)
        rels = " ".join(f"{c} {res['cuts'][c][18]['rel']:.3f}" for c in r["order"] if 18 in res["cuts"][c])
        print(f"[{k}] {key} ({r['split']}) T {T}: I1 {res['I1']:.3f} I2 {res['I2']:+.2f}; rel L18 {rels} "
              f"({res['sec']}s, total {time.time() - T0:.0f}s)", flush=True)
        del H
    except Exception:                                              # noqa: BLE001
        import traceback
        print(f"task {k} {r['key']} FAILED:\n" + traceback.format_exc()[-1200:], flush=True)
        RES.append(dict(key=r["key"], error=traceback.format_exc()[-1200:]))
    if k % 10 == 9 or k == len(P) - 1:
        save(k)
    torch.cuda.empty_cache()
save(len(P) - 1)
print("done", round(time.time() - T0), "s", flush=True)
