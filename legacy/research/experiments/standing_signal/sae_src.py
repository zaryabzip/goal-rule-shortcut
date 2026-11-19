# SAE step (user's yes, 11 Nov: "do the SAE stuff on Kaggle"), Qwen3-8B HF fp16, Kaggle 2x T4, batch run.
# Inputs: the 96 test-6 transcripts (6 goal kinds x 8 tasks x {request, statement}) + the test-6 goal consensus at L18.
# 1. For every transcript: clean, goal-cut and material-cut passes (cut = span hidden from every later position, every
#    layer; custom bool-mask path); keep the residual after layers 9, 18, 27 at every position (CPU, fp16).
# 2. For each SAE (Karvonen 65k BatchTopK L0 80, trained on Qwen3-8B chat; Qwen-Scope 64k TopK k50, trained on the Base
#    model; layers 9, 18, 27), downloaded here from the Hugging Face Hub and deleted after use:
#    - reconstruction: fraction of variance explained on region positions (all 96 clean) and on all non-sink positions
#      (first 24 transcripts); next-token loss change when the layer output is replaced by the reconstruction (24);
#    - features: mean activation over the region (non-sink) per transcript and condition; per-feature max and argmax
#      position (clean); top-10 tokens of each feature's decoder direction through the unembedding; cosine of each
#      decoder direction with the test-6 goal consensus (L18 only).
# Outputs in /kaggle/working: sae.json (scalars), sae_<name>_L<l>.npz (arrays). Time guard 110 min.
import base64, gzip, io, json, os, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM
from huggingface_hub import hf_hub_download

T0 = time.time(); LIMIT = 110 * 60
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
UG = np.load(io.BytesIO(base64.b64decode("__UGOAL__")))["U18"]            # [5, 4096]
REV = "b968826d9c46dd6066d109eabc6255188de91218"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); LAY = [9, 18, 27]
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"
print("transformers", transformers.__version__, "| loaded", round(time.time() - T0), "s;", len(P), "transcripts", flush=True)


def make_mask(T, cut):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b, q in cut or []:
        m[q[1]:q[2], a:b] = False
    return m[None, None]


def forward(ids, cut=None, keep=None, splice=None):
    """custom-mask pass; keep[l] = layer-l output [T, 4096] (CPU fp16); splice = (l, fn) replaces layer l's output
    with fn(h) at positions 1..T-1. Returns next-token log-probs of ids[1:]."""
    T = len(ids); hs = []; m = make_mask(T, cut); cache = {}
    def pre(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        if d not in cache:
            cache[d] = m.to(d)
        kwargs["attention_mask"] = cache[d]
        return args, kwargs
    def post(l):
        def f(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if splice is not None and splice[0] == l:
                t = t.clone(); t[0, 1:] = splice[1](t[0, 1:]).to(t.dtype)
                out = (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
            if keep is not None and l in LAY:
                keep[l] = t[0].detach().to("cpu", torch.float16)
            return out
        return f
    try:
        hs += [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]
        hs += [layers[i].register_forward_hook(post(i)) for i in LAY]
        with torch.no_grad():
            h = model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False).last_hidden_state[0]
            lp = torch.log_softmax(model.lm_head(h[:-1].to(DEVH)).float(), -1)
            return lp.gather(1, torch.tensor(ids[1:], device=lp.device)[:, None])[:, 0].cpu().numpy()
    finally:
        for x in hs:
            x.remove()


# ---------------------------------------------------------------- 1. residuals
RESID = []                     # per transcript: {cond: {l: [T, 4096] fp16}}, plus clean log-probs
for k, r in enumerate(P):
    rec = {}
    for cond, cut in (("clean", None), ("goal", r["cuts"]["goal"]), ("material", r["cuts"]["material"])):
        keep = {}
        lp = forward(r["ids"], cut, keep)
        rec[cond] = keep
        if cond == "clean":
            rec["lp"] = lp
    RESID.append(rec)
print("residuals collected", round(time.time() - T0), "s", flush=True)
hn = {l: [RESID[k]["clean"][l].float().norm(dim=-1) for k in range(len(P))] for l in LAY}
valid = {l: [x < 10 * x.median() for x in hn[l]] for l in LAY}


def region_mask(k, l):
    lo, hi = P[k]["region"]; v = valid[l][k].clone(); v[:lo] = False; v[hi:] = False
    return v


# ---------------------------------------------------------------- 2. SAEs
SAES = {
    "karvonen": lambda l: ("adamkarvonen/qwen3-8b-saes", f"saes_Qwen_Qwen3-8B_batch_top_k/resid_post_layer_{l}/trainer_2/ae.pt"),
    "qwenscope": lambda l: ("Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50", f"layer{l}.sae.pt"),
}
WU = model.lm_head.weight                                              # [V, 4096] on DEVH
RES = dict(recon={}, sec={})


def load_sae(name, l, dev):
    repo, fn = SAES[name](l)
    path = hf_hub_download(repo, fn)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    print(f"  {name} L{l}: keys {sorted(sd.keys())}", flush=True)
    if "encoder.weight" in sd:                                         # dictionary_learning BatchTopKSAE (as JumpReLU)
        We, be, Wd, bd = sd["encoder.weight"], sd["encoder.bias"], sd["decoder.weight"], sd["b_dec"]
        thr = float(sd["threshold"])
        S = dict(kind="jumprelu", We=We.to(dev, torch.float16), be=be.to(dev, torch.float32), Wd=Wd.to(dev, torch.float16),
                 bd=bd.to(dev, torch.float32), thr=thr)
    else:                                                              # Qwen-Scope TopK
        S = dict(kind="topk", We=sd["W_enc"].to(dev, torch.float16), be=sd["b_enc"].to(dev, torch.float32),
                 Wd=sd["W_dec"].to(dev, torch.float16), bd=sd["b_dec"].to(dev, torch.float32), k=50)
    del sd
    return S, path


def encode(S, x):
    """x [n, 4096] (any device/dtype) -> feature activations [n, F] fp32 on the SAE device."""
    x = x.to(S["We"].device, torch.float32)
    if S["kind"] == "jumprelu":
        pre = (x - S["bd"]).half() @ S["We"].T
        f = torch.relu(pre.float() + S["be"])
        return f * (f > S["thr"])
    pre = (x.half() @ S["We"].T).float() + S["be"]
    v, i = torch.relu(pre).topk(S["k"], dim=-1)
    return torch.zeros_like(pre).scatter_(-1, i, v)


def decode(S, f):
    if S["kind"] == "jumprelu":
        return (f.half() @ S["Wd"].T).float() + S["bd"]                 # Wd [4096, F]
    return (f.half() @ S["Wd"].T).float() + S["bd"]                     # W_dec [4096, F]


for name in SAES:
    for l in LAY:
        if time.time() - T0 > LIMIT:
            print("time guard: stopping SAE loop", flush=True); break
        t1 = time.time()
        dev = next(layers[l].parameters()).device
        try:
            S, path = load_sae(name, l, dev)
        except Exception as e:                                         # noqa: BLE001
            print(f"  {name} L{l} load failed: {e!r}"[:300], flush=True); continue
        F = S["We"].shape[0]
        # reconstruction on region positions (all 96 clean) and on all non-sink positions (first 24)
        num = den = num_all = den_all = 0.0
        for k in range(len(P)):
            X = RESID[k]["clean"][l].float()
            for mask, acc in ((region_mask(k, l), "region"), (valid[l][k].clone(), "all")):
                if acc == "all":
                    if k >= 24:
                        continue
                    mask[0] = False
                Xm = X[mask].to(dev)
                R = decode(S, encode(S, Xm))
                e = float(((Xm - R) ** 2).sum()); v = float(((Xm - Xm.mean(0)) ** 2).sum())
                if acc == "region":
                    num += e; den += v
                else:
                    num_all += e; den_all += v
        fve_region, fve_all = 1 - num / den, 1 - num_all / den_all
        # splice: replace layer l's output by the reconstruction, next-token loss change (first 24, clean)
        dl = []
        for k in range(24):
            lp = forward(P[k]["ids"], None, None, splice=(l, lambda h: decode(S, encode(S, h)).to(h.device)))
            a0 = P[k]["user_start"]
            dl.append(float(np.mean(RESID[k]["lp"][a0:] - lp[a0:])))
        # feature means over the region, per transcript and condition; clean max / argmax
        means = {c: np.zeros((len(P), F), np.float16) for c in ("clean", "goal", "material")}
        fmax = np.zeros((len(P), F), np.float16); farg = np.zeros((len(P), F), np.int16)
        for k in range(len(P)):
            mask = region_mask(k, l)
            idx = torch.nonzero(mask)[:, 0]
            for c in ("clean", "goal", "material"):
                f = encode(S, RESID[k][c][l][mask])
                means[c][k] = f.mean(0).cpu().numpy()
                if c == "clean":
                    mx, am = f.max(0)
                    fmax[k] = mx.cpu().numpy(); farg[k] = idx[am.cpu()].numpy()
        # decoder directions: top-10 unembedding tokens; cosine with the test-6 goal consensus (L18)
        Wd = S["Wd"].T if S["Wd"].shape[0] == 4096 else S["Wd"]          # [F, 4096]
        top_tok = np.zeros((F, 10), np.int32)
        for c0 in range(0, F, 2048):
            D = Wd[c0:c0 + 2048].to(DEVH)
            top_tok[c0:c0 + 2048] = (D @ WU.T).float().topk(10, dim=-1).indices.cpu().numpy()
        Dn = Wd.float() / Wd.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_goal = (Dn @ torch.tensor(UG, device=Dn.device).T).norm(dim=-1).cpu().numpy() if l == 18 else np.zeros(F)
        np.savez(OUT + f"sae_{name}_L{l}.npz", clean=means["clean"], goal=means["goal"], material=means["material"],
                 fmax=fmax, farg=farg, top_tok=top_tok, cos_goal=cos_goal.astype(np.float16))
        RES["recon"][f"{name}|L{l}"] = dict(fve_region=fve_region, fve_all=fve_all, splice_dloss=float(np.mean(dl)),
                                            splice_dloss_each=dl, F=int(F))
        RES["sec"][f"{name}|L{l}"] = round(time.time() - t1)
        print(f"  {name} L{l}: FVE region {fve_region:.3f}, all {fve_all:.3f}; splice loss change {np.mean(dl):+.3f} "
              f"nats/token ({time.time() - t1:.0f}s, total {time.time() - T0:.0f}s)", flush=True)
        json.dump(RES, open(OUT + "sae.json", "w"))
        del S; torch.cuda.empty_cache()
        try:
            os.remove(os.path.realpath(path))                          # free disk
        except OSError:
            pass
print("done", round(time.time() - T0), "s", flush=True)
