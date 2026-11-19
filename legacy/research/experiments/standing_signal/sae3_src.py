# SAE test v3 (request vs needed fact vs irrelevant sentence; user, 11 Nov). Derived from sae2_src.py; outputs
# sae3.json, sae3_<name>_L<l>.npz. (Lines below are the v2 description, with the conditions changed.)
# Derived from sae_src.py:
# conditions clean / goal / neutral; residuals kept for the region only; layers 18 and 27; SAEs Qwen-Scope L18
# (primary), Qwen-Scope L27 and Karvonen L27 (secondary); no splice test. Feature means per region class: content
# (command text + tool output before the final reply; primary), markup, reply (primary SAE only for the last two).
# Outputs sae2.json, sae2_<name>_L<l>.npz.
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
import hashlib
IN_HASH = hashlib.sha256(json.dumps([[r["key"], r["ids"], r["cuts"], r["region"], r["classes"], r["kind"], r["order"]]
                                      for r in P]).encode()).hexdigest()
KEYS = [r["key"] for r in P]
REV = "b968826d9c46dd6066d109eabc6255188de91218"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); LAY = [18, 27]
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"
print("transformers", transformers.__version__, "| loaded", round(time.time() - T0), "s;", len(P), "transcripts", flush=True)


def make_mask(T, cut):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b, q in cut or []:
        m[q[1]:q[2], a:b] = False
    return m[None, None]


def forward(ids, cut=None, keep=None, splice=None, region=None):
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
                keep[l] = t[0, region[0]:region[1]].detach().to("cpu", torch.float16)
            return out
        return f
    try:
        hs += [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]
        hs += [layers[i].register_forward_hook(post(i)) for i in LAY]
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False)
        return None
    finally:
        for x in hs:
            x.remove()


# ---------------------------------------------------------------- 1. residuals
RESID = []                     # per transcript: {cond: {l: [region, 4096] fp16}}
CONDS = ("clean", "goal", "fact", "neutral")
for k, r in enumerate(P):
    if time.time() - T0 > LIMIT * 0.6:
        print("time guard in residual pass at", k, flush=True); break
    rec = {}
    for cond in CONDS:
        keep = {}
        forward(r["ids"], None if cond == "clean" else r["cuts"][cond], keep, region=r["region"])
        rec[cond] = keep
    RESID.append(rec)
NR = len(RESID)
print("residuals collected for", NR, "transcripts,", round(time.time() - T0), "s", flush=True)
valid = {l: [] for l in LAY}
for k in range(NR):
    for l in LAY:
        x = RESID[k]["clean"][l].float().norm(dim=-1)
        valid[l].append(x < 10 * x.median())


def region_mask(k, l):
    return valid[l][k]


# ---------------------------------------------------------------- 2. SAEs
SAES = {
    "karvonen": lambda l: ("adamkarvonen/qwen3-8b-saes", f"saes_Qwen_Qwen3-8B_batch_top_k/resid_post_layer_{l}/trainer_2/ae.pt",
                           "460a11d556a0c58ffd65909555f38b33e9d71aea"),
    "qwenscope": lambda l: ("Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50", f"layer{l}.sae.pt", "9b7d647127c303dd371e5dbd992236bd9799b171"),
}
WU = model.lm_head.weight                                              # [V, 4096] on DEVH
RES = dict(recon={}, sec={}, in_hash=IN_HASH, keys=KEYS)


def load_sae(name, l, dev):
    repo, fn, rev = SAES[name](l)
    path = hf_hub_download(repo, fn, revision=rev)
    RES.setdefault("sae_revisions", {})[f"{name}|L{l}"] = f"{repo}@{rev}/{fn}"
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


for name, l in (("qwenscope", 18), ("qwenscope", 27), ("karvonen", 27)):
    if time.time() - T0 > LIMIT:
        print("time guard: stopping SAE loop", flush=True); break
    t1 = time.time()
    dev = next(layers[l].parameters()).device
    try:
        S, path = load_sae(name, l, dev)
    except Exception as e:                                             # noqa: BLE001
        print(f"  {name} L{l} load failed: {e!r}"[:300], flush=True); continue
    F = S["We"].shape[0]
    prim = (name == "qwenscope" and l == 18)
    cls_names = ("content", "command", "tool", "markup", "reply") if prim else ("content",)
    num = den = 0.0
    means = {f"{c}_{cl}": np.zeros((NR, F), np.float16) for c in CONDS for cl in cls_names}
    fmax = np.zeros((NR, F), np.float16); farg = np.zeros((NR, F), np.int16)
    for k in range(NR):
        cl_arr = torch.tensor(P[k]["classes"])
        cmask = {"content": (cl_arr == 1) | (cl_arr == 2), "command": cl_arr == 1, "tool": cl_arr == 2, "markup": cl_arr == 0,
                 "reply": cl_arr == 3}
        v = region_mask(k, l)
        for c in CONDS:
            Xall = RESID[k][c][l].float()
            fa = encode(S, Xall[v].to(dev))                              # all valid region positions
            pos = torch.nonzero(v)[:, 0]
            if c == "clean":
                R = decode(S, fa); Xv = Xall[v].to(dev)
                num += float(((Xv - R) ** 2).sum()); den += float(((Xv - Xv.mean(0)) ** 2).sum())
                if prim:
                    cm = cmask["content"][pos]
                    if cm.any():
                        mx, am = fa[cm.to(fa.device)].max(0)
                        fmax[k] = mx.cpu().numpy(); farg[k] = (pos[cm][am.cpu()] + P[k]["region"][0]).numpy()
            for cl in cls_names:
                cm = cmask[cl][pos].to(fa.device)
                assert bool(cm.any()), (P[k]["key"], cl)
                means[f"{c}_{cl}"][k] = fa[cm].mean(0).cpu().numpy()
    Wd = S["Wd"].T
    top_tok = np.zeros((F, 10), np.int32)
    for c0 in range(0, F, 2048):
        top_tok[c0:c0 + 2048] = (Wd[c0:c0 + 2048].to(DEVH) @ WU.T).float().topk(10, dim=-1).indices.cpu().numpy()
    extra = dict(fmax=fmax, farg=farg) if prim else {}
    np.savez(OUT + f"sae3_{name}_L{l}.npz", top_tok=top_tok, keys=np.array(KEYS[:NR]), in_hash=np.array(IN_HASH),
             **extra, **means)
    RES["recon"][f"{name}|L{l}"] = dict(fve_region=1 - num / den, F=int(F), n=NR,
                                        sinks=int(sum(int((~valid[l][k]).sum()) for k in range(NR))))
    print(f"  {name} L{l}: FVE region {1 - num / den:.3f} ({time.time() - t1:.0f}s, total {time.time() - T0:.0f}s)", flush=True)
    json.dump(RES, open(OUT + "sae3.json", "w"))
    del S; torch.cuda.empty_cache()
    try:
        os.remove(os.path.realpath(path))
    except OSError:
        pass
print("done", round(time.time() - T0), "s", flush=True)
