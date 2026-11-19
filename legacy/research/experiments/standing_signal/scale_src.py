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
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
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
