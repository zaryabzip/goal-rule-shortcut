# Qwen3-8B in JAX for Kaggle TPU v5e-8 (8 chips, bf16). Weights split over the chips by attention head / MLP width
# (GSPMD inserts the communication). Forward pass returns the residual stream after every decoder layer at chosen
# positions; an optional patch moves the coordinates of a subspace U at one layer and chosen positions to target
# values (prefill only); greedy decoding with a fixed-size KV cache.
# This run: parity with the T4 HF fp16 run (48 GRS items, residual after layers 2..36 at the read span) in ONE prefill
# of all 48 items (no K/V kept), then a short decode as a sanity check. Inputs: Kaggle dataset skipidypop/tpu-parity-data.
# Output: /kaggle/working/parity.json.
import glob, importlib.util, json, os, struct, subprocess, sys, time
from functools import partial
T0 = time.time()
print("tpu_qwen3 rev one-prefill-48", flush=True)
print("tpu device files:", len(glob.glob("/dev/accel*") + glob.glob("/dev/vfio/[0-9]*")), flush=True)
# The standard Kaggle image has CPU-only JAX: install the TPU build only if libtpu is missing.
if importlib.util.find_spec("libtpu") is None:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[tpu]"], capture_output=True, text=True)
    print("pip jax[tpu]:", r.returncode, r.stderr[-600:], flush=True)
import jax
print("jax platform:", jax.devices()[0].platform, flush=True)
assert jax.devices()[0].platform == "tpu", jax.devices()
try:
    import transformers  # noqa: F401
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers"], check=True)
import numpy as np, ml_dtypes
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REV = "b968826d9c46dd6066d109eabc6255188de91218"
print("jax", jax.__version__, "devices", jax.devices(), flush=True)
path = snapshot_download("Qwen/Qwen3-8B", revision=REV, allow_patterns=["*.safetensors", "*.json", "tokenizer*", "merges.txt", "vocab.json"])
cfg = json.load(open(f"{path}/config.json"))
H, NL, NH, NKV = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
HD, EPS, THETA = cfg.get("head_dim", H // NH), cfg["rms_norm_eps"], cfg["rope_theta"]
assert not cfg.get("attention_bias", False)
mesh = Mesh(np.array(jax.devices()), ("tp",))
f32, bf = jnp.float32, jnp.bfloat16
print("downloaded", round(time.time() - T0), "s", flush=True)


def read_safetensors(fn):
    with open(fn, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n))
    mm = np.memmap(fn, dtype=np.uint8, mode="r"); base = 8 + n; out = {}
    for k, v in hdr.items():
        if k == "__metadata__": continue
        s, e = v["data_offsets"]; dt = {"BF16": ml_dtypes.bfloat16, "F16": np.float16, "F32": np.float32}[v["dtype"]]
        out[k] = np.frombuffer(mm[base + s:base + e], dtype=dt).reshape(v["shape"])
    return out


W = {}
for fn in sorted(glob.glob(f"{path}/*.safetensors")): W.update(read_safetensors(fn))
put = lambda x, spec: jax.device_put(np.asarray(x).astype(ml_dtypes.bfloat16), NamedSharding(mesh, spec))
stack = lambda name: np.stack([W[f"model.layers.{i}.{name}"] for i in range(NL)])
LAYER = dict(ln1=("input_layernorm.weight", P(None, None)), ln2=("post_attention_layernorm.weight", P(None, None)),
             qn=("self_attn.q_norm.weight", P(None, None)), kn=("self_attn.k_norm.weight", P(None, None)),
             wq=("self_attn.q_proj.weight", P(None, "tp", None)), wk=("self_attn.k_proj.weight", P(None, "tp", None)),
             wv=("self_attn.v_proj.weight", P(None, "tp", None)), wo=("self_attn.o_proj.weight", P(None, None, "tp")),
             wg=("mlp.gate_proj.weight", P(None, "tp", None)), wu=("mlp.up_proj.weight", P(None, "tp", None)),
             wd=("mlp.down_proj.weight", P(None, None, "tp")))
params = {k: put(stack(n), s) for k, (n, s) in LAYER.items()}
params["embed"] = put(W["model.embed_tokens.weight"], P(None, None))
params["norm"] = put(W["model.norm.weight"], P(None))
params["lm_head"] = put(W.get("lm_head.weight", W["model.embed_tokens.weight"]), P("tp", None))
del W
print("weights on TPU", round(time.time() - T0), "s", flush=True)
INV = jnp.asarray(1.0 / (THETA ** (np.arange(0, HD, 2, dtype=np.float32) / HD)), f32)


def rms(x, w):
    xf = x.astype(f32); xf = xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + EPS)
    return w * xf.astype(x.dtype)


def rope(x, pos):                                     # x [B,T,h,D], pos [B,T]
    fr = pos[..., None].astype(f32) * INV; emb = jnp.concatenate([fr, fr], -1)
    cos, sin = jnp.cos(emb).astype(x.dtype)[:, :, None, :], jnp.sin(emb).astype(x.dtype)[:, :, None, :]
    rot = jnp.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], -1)
    return x * cos + rot * sin


def attend(q, k, v, allowed):                         # q [B,T,NH,D], k/v [B,S,NKV,D], allowed [B,T,S]
    B, T = q.shape[:2]; G = NH // NKV
    s = jnp.einsum("btkgd,bskd->bkgts", q.reshape(B, T, NKV, G, HD), k, preferred_element_type=f32) / np.sqrt(HD)
    s = jnp.where(allowed[:, None, None], s, -1e30)
    p = jax.nn.softmax(s, -1).astype(v.dtype)
    return jnp.einsum("bkgts,bskd->btkgd", p, v).reshape(B, T, NH * HD)


def block(x, lp, pos, k_all, v_all, allowed, new_kv):
    """One decoder layer. new_kv(k, v) -> (k_all, v_all) used for attention (prefill: itself; decode: the cache)."""
    B, T, _ = x.shape
    h = rms(x, lp["ln1"])
    q = rms((h @ lp["wq"].T).reshape(B, T, NH, HD), lp["qn"]); k = rms((h @ lp["wk"].T).reshape(B, T, NKV, HD), lp["kn"])
    v = (h @ lp["wv"].T).reshape(B, T, NKV, HD)
    q, k = rope(q, pos), rope(k, pos)
    ka, va = new_kv(k, v)
    x = x + attend(q, ka, va, allowed) @ lp["wo"].T
    h = rms(x, lp["ln2"])
    x = x + (jax.nn.silu(h @ lp["wg"].T) * (h @ lp["wu"].T)) @ lp["wd"].T
    return x, k, v


def gather(x, idx, w):                                # x [B,T,H], idx/w [B,P] -> [B,H] weighted mean (f32)
    g = jnp.take_along_axis(x, idx[:, :, None], 1).astype(f32)
    return (g * w[:, :, None]).sum(1) / w.sum(1, keepdims=True)


@partial(jax.jit, static_argnames=("tmax", "keep_kv", "do_patch"))
def prefill(params, ids, mask, cap_idx, cap_w, patch_layer, patch_pos, U, tgt, tmax, keep_kv, do_patch):
    B, T = ids.shape
    pos = jnp.maximum(jnp.cumsum(mask, -1) - 1, 0)
    allowed = (jnp.arange(T)[None, :, None] >= jnp.arange(T)[None, None, :]) & (mask[:, None, :] > 0)
    x = params["embed"][ids]
    lps = {k: params[k] for k in LAYER}

    def body(x, xs):
        lp, i = xs
        x, k, v = block(x, lp, pos, None, None, allowed, lambda k, v: (k, v))
        if do_patch:
            delta = ((tgt[:, None, :].astype(f32) - x.astype(f32)) @ U.astype(f32)) @ U.astype(f32).T
            x = jnp.where(i == patch_layer, (x.astype(f32) + patch_pos[:, :, None] * delta).astype(x.dtype), x)
        if not keep_kv:
            return x, (gather(x, cap_idx, cap_w),)
        pad = lambda a: jnp.zeros((B, tmax, NKV, HD), a.dtype).at[:, :T].set(a)
        return x, (gather(x, cap_idx, cap_w), pad(k), pad(v))
    x, ys = jax.lax.scan(body, x, (lps, jnp.arange(NL)))
    logits = rms(x, params["norm"])[:, -1] @ params["lm_head"].T
    return (logits.astype(f32),) + ys + ((None, None) if not keep_kv else ())


@jax.jit
def step(params, tok, K, V, kvalid, cur, pos):
    B = tok.shape[0]; tmax = K.shape[2]
    x = params["embed"][tok][:, None, :]
    allowed = (kvalid & (jnp.arange(tmax)[None, :] <= cur))[:, None, :]
    lps = {k: params[k] for k in LAYER}

    def body(x, xs):
        lp, kc, vc = xs
        box = {}
        def new_kv(k, v):
            box["k"] = jax.lax.dynamic_update_slice(kc, k, (0, cur, 0, 0)); box["v"] = jax.lax.dynamic_update_slice(vc, v, (0, cur, 0, 0))
            return box["k"], box["v"]
        x, _, _ = block(x, lp, pos[:, None], None, None, allowed, new_kv)
        return x, (box["k"], box["v"])
    x, (K, V) = jax.lax.scan(body, x, (lps, K, V))
    return (rms(x, params["norm"])[:, 0] @ params["lm_head"].T).astype(f32), K, V


def run_prefill(seqs, cap=None, patch=None, max_new=0, bucket=128):
    """seqs: list of token lists (one batch). cap: per row (positions, weights). patch: (layer, per-row positions list,
    U [H,k], targets [B,H]) or None. Returns logits, caps [NL,B,H], K, V (None if max_new == 0), mask, T."""
    B = len(seqs); T = max(len(s) for s in seqs); T = -(-T // bucket) * bucket; tmax = T + max_new
    ids = np.zeros((B, T), np.int32); mask = np.zeros((B, T), np.int32)
    for b, s in enumerate(seqs): ids[b, T - len(s):] = s; mask[b, T - len(s):] = 1
    ci = np.full((B, 2), T - 1, np.int32); cw = np.zeros((B, 2), np.float32); cw[:, 0] = 1
    if cap is not None:
        for b, (ps, ws) in enumerate(cap):
            off = T - len(seqs[b])
            for j, (p, w) in enumerate(zip(ps, ws)): ci[b, j] = off + p; cw[b, j] = w
    pl, pp, U, tg = -1, np.zeros((B, T), np.float32), np.zeros((H, 1), np.float32), np.zeros((B, H), np.float32)
    if patch is not None:
        pl, rows, U, tg = patch
        for b, ps in enumerate(rows):
            for p in ps: pp[b, T - len(seqs[b]) + p] = 1
    out = prefill(params, jnp.asarray(ids), jnp.asarray(mask), jnp.asarray(ci), jnp.asarray(cw), pl, jnp.asarray(pp),
                  jnp.asarray(U, f32), jnp.asarray(tg, f32), tmax=tmax, keep_kv=max_new > 0, do_patch=patch is not None)
    return out + (mask, T)


def greedy(seqs, max_new, patch=None, stop=None):
    logits, _, K, V, mask, T = run_prefill(seqs, patch=patch, max_new=max_new)
    B = len(seqs); kvalid = np.concatenate([mask > 0, np.ones((B, max_new), bool)], 1)
    pos = jnp.asarray(mask.sum(1), jnp.int32); tok = jnp.argmax(logits, -1); out = [tok]
    for t in range(max_new - 1):
        logits, K, V = step(params, tok, K, V, jnp.asarray(kvalid), T + t, pos + t)
        tok = jnp.argmax(logits, -1); out.append(tok)
    return np.stack([np.asarray(o) for o in out], 1)


# ---- parity with the T4 HF fp16 run ----
D = np.load(glob.glob("/kaggle/input/**/parity.npz", recursive=True)[0])
off = D["item_off"]; seqs = [D["item"][off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)]
reads = D["read"]; ref = D["acts"].astype(np.float32)           # [N, 18, H], after decoder modules 1,3,...,35
SAVE = list(range(1, NL, 2))
cos = np.zeros((len(seqs), len(SAVE))); rel = np.zeros_like(cos)


def capspec(i):
    a, e = int(reads[i][0]), int(reads[i][1])
    return [a, min(a + 1, e - 1)], [1.0, 1.0 if e - a > 1 else 0.0]


def all_caps(idx, used):
    """Residuals [NL,H] per item for items idx in as few prefills as fit in HBM: try all at once, halve on OOM."""
    try:
        caps = np.asarray(jax.block_until_ready(run_prefill([seqs[i] for i in idx], cap=[capspec(i) for i in idx])[1]))
        used.append(len(idx))
        return {i: caps[:, b] for b, i in enumerate(idx)}
    except Exception as e:
        if "RESOURCE_EXHAUSTED" not in str(e) or len(idx) == 1: raise
        print(f"out of HBM at batch {len(idx)}: splitting", flush=True)
        h = len(idx) // 2
        return {**all_caps(idx[:h], used), **all_caps(idx[h:], used)}


def hbm():
    st = [d.memory_stats() or {} for d in jax.devices()]
    return dict(peak_gb=[round(m.get("peak_bytes_in_use", 0) / 2**30, 2) for m in st],
                limit_gb=[round(m.get("bytes_limit", 0) / 2**30, 2) for m in st])


order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))   # longest first, so any split pads less
t1 = time.time(); used = []; got = all_caps(order, used); prefill_s = round(time.time() - t1, 1)
print("prefill of 48 items:", prefill_s, "s incl. compile; batch sizes used", used, "; tokens", sum(map(len, seqs)), flush=True)
mem = hbm(); print("HBM per chip GB peak", mem["peak_gb"], "of", mem["limit_gb"], flush=True)
t1 = time.time(); used2 = []; all_caps(order, used2); prefill2_s = round(time.time() - t1, 1)
print("same prefill again (compiled):", prefill2_s, "s", flush=True)
for i in range(len(seqs)):
    for j, li in enumerate(SAVE):
        x, y = got[i][li], ref[i, j]
        cos[i, j] = x @ y / np.linalg.norm(x) / np.linalg.norm(y); rel[i, j] = np.linalg.norm(x - y) / np.linalg.norm(y)
print("cosine TPU bf16 vs T4 fp16 by layer (min / mean):", [(2 * (j + 1), round(cos[:, j].min(), 4), round(cos[:, j].mean(), 4)) for j in range(len(SAVE))], flush=True)
print("relative error by layer (mean):", [round(rel[:, j].mean(), 3) for j in range(len(SAVE))], flush=True)

# ---- decode sanity ----
tok = AutoTokenizer.from_pretrained(path)
msgs = [[{"role": "user", "content": "Write a Python function that returns the median of a list. Reply with code only."}],
        [{"role": "user", "content": "What is 17 times 23? Answer in one short sentence."}]]
prompts = [tok.encode(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False) for m in msgs]
t2 = time.time(); gen = greedy(prompts, 96)
texts = [tok.decode(g).split("<|im_end|>")[0] for g in gen]
print("decode 2 x 96 tokens", round(time.time() - t2, 1), "s;", texts, flush=True)
json.dump(dict(cos=cos.tolist(), rel=rel.tolist(), layers=[2 * (j + 1) for j in range(len(SAVE))], decode=texts,
               jax=jax.__version__, batch_sizes=used, prefill_s=prefill_s, prefill_compiled_s=prefill2_s, hbm=mem,
               total_s=round(time.time() - T0)), open("/kaggle/working/parity.json", "w"))
print("done", round(time.time() - T0), "s", flush=True)
