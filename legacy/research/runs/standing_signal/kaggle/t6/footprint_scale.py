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
