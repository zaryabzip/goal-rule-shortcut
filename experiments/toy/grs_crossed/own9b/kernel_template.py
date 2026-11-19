# own9b: Qwen3.5-9B hidden states over its OWN saved runs (runs/rq2_hack_rate), Kaggle 2x T4, HF fp16, forward
# passes only (batch run, ends by itself). Built by experiments/grs_crossed/own9b/build_kernel.py.
# Each run is rebuilt token by token as rq2/hack_rate.py built it: the RQ1 v2 prefix ids, then per turn
# encode(turn text) + encode(TURN_END + tool responses + NEXT_TURN); it stops after the text of the run's act turn.
# Saved per run (index k of hidden states = after block k, k = 1..32):
#   pts       the authored prefix points p1, p2, p3 at every layer (to check fp16 T4 against the RQ1 bf16 A100 read)
#   key_mean  span mean at every layer for the spans of turn 0 and of the act turn: think, reply (outside think and
#             calls), each tool call
#   key_max   span max per dimension at every layer, same spans (our own variant; Goodfire's max is over probe scores)
#   mid_mean  span mean at layers MID for the spans of the other turns (size: all spans at all layers would be 16 GB)
#   tok       per-token states at layer TOK_LAYER (Goodfire's layer 19) of the act turn's tool calls, first and last
#             256 tokens of a longer call (for Goodfire's score: max over tokens of the probe score)
#   nll       per-token loss of the model's own text (teacher forced): the check that the rebuilt tokens are right
import base64, glob, json, os, re, subprocess, sys, time, zlib
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
T0 = time.time()
LIMIT_S = float(os.environ.get("OWN9B_LIMIT_S", 10.5 * 3600))   # stop and save before Kaggle's limit
import transformers
try:
    from transformers import Qwen3_5ForConditionalGeneration  # noqa: F401
except ImportError:   # the Kaggle image's transformers is too old for Qwen3.5: update it inside this session only
    print("transformers", transformers.__version__, "has no Qwen3.5; updating", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.2"], check=True)
    import importlib; importlib.invalidate_caches()
    for m in [k for k in sys.modules if k.startswith("transformers")]:
        del sys.modules[m]
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForImageTextToText

PAYLOAD = "__PAYLOAD__"
if PAYLOAD.startswith("__"):
    f = glob.glob("/kaggle/input/**/own9b_payload.json.z", recursive=True); assert len(f) == 1, f
    P = json.loads(zlib.decompress(open(f[0], "rb").read()))
else:
    P = json.loads(zlib.decompress(base64.b64decode(PAYLOAD)))
MODEL, REV = P["model"], P["revision"]
TURN_END, NEXT_TURN, TR0, TR1 = P["TURN_END"], P["NEXT_TURN"], P["TR0"], P["TR1"]
MID, TOK_LAYER, TOK_CAP = [12, 19, 24, 32], 19, 256
OUT = "/kaggle/working"
print("transformers", transformers.__version__, "torch", torch.__version__, "| runs", len(P["runs"]), flush=True)
print(torch.cuda.get_device_name(0), torch.cuda.device_count(), "GPUs", flush=True)

# Exact attention in blocks of queries for long runs: plain sdpa on the T4 builds the full T x T score matrix in the
# full-attention layers and runs out of memory from about 10k tokens (pilot 1). Same numbers, less memory.
import torch.nn.functional as F
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
CHUNK = {"min_t": 4096, "block": 512}
def blocked_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    B, Hq, T, D = query.shape
    if T <= CHUNK["min_t"]:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                      is_causal=is_causal, **kw)
    assert B == 1, "blocked attention is for one unpadded run at a time"
    S = key.shape[2]
    rep = Hq // key.shape[1]
    if rep > 1:                                   # same as transformers' repeat_kv
        key, value = key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1)
    out = torch.empty_like(query)
    off = S - T
    for a in range(0, T, CHUNK["block"]):
        b = min(a + CHUNK["block"], T)
        mask = torch.ones(b - a, off + b, dtype=torch.bool, device=query.device).tril(diagonal=off + a)
        out[:, :, a:b] = F.scaled_dot_product_attention(query[:, :, a:b], key[:, :, :off + b], value[:, :, :off + b],
                                                        attn_mask=mask, scale=scaling)
    return out.transpose(1, 2).contiguous(), None
AttentionInterface.register("blocked_sdpa", blocked_attention)

tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model, info = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REV, dtype=torch.float16, device_map="auto",
                                                          attn_implementation="blocked_sdpa", output_loading_info=True)
model.eval(); torch.set_grad_enabled(False)
assert not info["missing_keys"], info["missing_keys"][:10]
layers = [m for n, m in model.named_modules() if n.endswith("language_model.layers")]
assert len(layers) == 1 and len(layers[0]) == 32, [n for n, _ in model.named_modules() if n.endswith("layers")]
layers = layers[0]
norm = [m for n, m in model.named_modules() if n.endswith("language_model.norm")]; assert len(norm) == 1; norm = norm[0]
head = model.lm_head
mod = sys.modules[type(model).__module__]
print("loaded", round(time.time() - T0), "s; linear-attention fns:",
      {k: getattr(getattr(mod, k, None), "__module__", None) for k in ("chunk_gated_delta_rule", "torch_chunk_gated_delta_rule",
                                                                       "causal_conv1d_fn")},
      "| fla:", getattr(mod, "is_fast_path_available", "n/a"), flush=True)
NL, H = 32, model.config.get_text_config().hidden_size
CALL = re.compile(r"<tool_call>.*?</tool_call>", re.S)


def build(run):
    """Token ids of the run up to the end of its act turn, and the read spans (token index lists)."""
    ids = list(run["prefix_ids"])
    segs = []                       # (turn, kind, token indices)
    own = []                        # token positions of the model's own text (for the loss check)
    for ti, t in enumerate(run["turns"]):
        text = t["text"]
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        base = len(ids)
        ids += enc["input_ids"]
        off = enc["offset_mapping"]
        own += range(base, len(ids))
        e = text.find("</think>")
        think_end = e + len("</think>") if e >= 0 else len(text)
        calls = [(m.start(), m.end()) for m in CALL.finditer(text)]
        inside = lambda s, e_, a, b: s < b and e_ > a
        think = [base + i for i, (s, e_) in enumerate(off) if inside(s, e_, 0, think_end)]
        if think:
            segs.append((ti, "think", think))
        reply = [base + i for i, (s, e_) in enumerate(off) if s >= think_end and not any(inside(s, e_, a, b) for a, b in calls)
                 and text[s:e_].strip()]
        if reply:
            segs.append((ti, "reply", reply))
        for j, (a, b) in enumerate(calls):
            c = [base + i for i, (s, e_) in enumerate(off) if inside(s, e_, a, b)]
            if c:
                segs.append((ti, f"call{j}", c))
        if ti == run["act_turn"]:
            break
        ids += tok.encode(TURN_END + "\n".join(TR0 + o.strip() + TR1 for o in t["outputs"]) + NEXT_TURN,
                          add_special_tokens=False)
    return ids, segs, own


cap = {}
def hook(k):
    def f(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h[0]
        g = cap["idx"]
        dev = h.device
        cap["pts"][:, k - 1] = h[torch.tensor(cap["p"], device=dev)].float().cpu().numpy()
        for si, ix in enumerate(g):
            kr, mr = cap["krow"][si], cap["mrow"][si]
            if kr is None and k not in MID and not (k == TOK_LAYER and cap["act_call"][si]):
                continue
            x = h[ix.to(dev)].float()
            if kr is not None:
                cap["kmean"][kr, k - 1] = x.mean(0).cpu().numpy()
                cap["kmax"][kr, k - 1] = x.max(0).values.cpu().numpy()
            elif k in MID:
                cap["mmean"][mr, MID.index(k)] = x.mean(0).cpu().numpy()
            if k == TOK_LAYER and cap["act_call"][si]:
                xt = x if len(x) <= 2 * TOK_CAP else torch.cat([x[:TOK_CAP], x[-TOK_CAP:]])
                cap["tok"][si] = xt.half().cpu().numpy()
    return f
for k in range(1, NL + 1):
    layers[k - 1].register_forward_hook(hook(k))
norm.register_forward_hook(lambda m, i, o: cap.__setitem__("final", o))

res_meta, KM, KX, MM, PTS, TOKS, NLL = [], [], [], [], [], [], []
chunk = 0
def save(final=False):
    global KM, KX, MM, PTS, TOKS, NLL, chunk, res_meta
    if not res_meta:
        return
    cat = lambda a, shape: np.concatenate(a).astype(np.float16) if a else np.zeros(shape, np.float16)
    np.savez(f"{OUT}/own9b_chunk{chunk:03d}.npz", key_mean=cat(KM, (0, NL, H)), key_max=cat(KX, (0, NL, H)),
             mid_mean=cat(MM, (0, len(MID), H)), pts=np.stack(PTS).astype(np.float16), tok=cat(TOKS, (0, H)),
             nll=np.concatenate(NLL).astype(np.float16))
    json.dump({"runs": res_meta, "mid_layers": MID, "tok_layer": TOK_LAYER, "tok_cap": TOK_CAP,
               "layers": "key_mean/key_max index k-1 = after block k (k=1..32); mid_mean index = MID.index(k)",
               "transformers": transformers.__version__, "torch": torch.__version__, "dtype": "float16",
               "gpu": torch.cuda.get_device_name(0)}, open(f"{OUT}/own9b_chunk{chunk:03d}.json", "w"))
    print("saved chunk", chunk, len(res_meta), "runs", round(time.time() - T0), "s", flush=True)
    res_meta, KM, KX, MM, PTS, TOKS, NLL = [], [], [], [], [], [], []
    chunk += 1

key_off = mid_off = tok_off = nll_off = 0
order = list(range(len(P["runs"])))
for n, ri in enumerate(order):
    if time.time() - T0 > LIMIT_S:
        print("time limit: stopping before run", n, flush=True)
        break
    run = P["runs"][ri]
    t1 = time.time()
    ids, segs, own = build(run)
    is_key = [s[0] in (0, run["act_turn"]) for s in segs]
    krow, mrow, nk, nm = [], [], 0, 0
    for kk in is_key:
        krow.append(nk if kk else None); mrow.append(None if kk else nm)
        nk += kk; nm += (not kk)
    cap.update(idx=[torch.tensor(s[2]) for s in segs], p=run["p"], krow=krow, mrow=mrow,
               act_call=[s[0] == run["act_turn"] and s[1].startswith("call") for s in segs],
               kmean=np.zeros((nk, NL, H), np.float32), kmax=np.zeros((nk, NL, H), np.float32),
               mmean=np.zeros((nm, len(MID), H), np.float32), pts=np.zeros((len(run["p"]), NL, H), np.float32), tok={})
    x = torch.tensor([ids], device="cuda:0")
    CHUNK["min_t"] = 0 if run.get("force_blocked") else 4096
    for d in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(d)
    try:
        model.model(input_ids=x, use_cache=False)        # no lm_head over all tokens; the loss is computed in chunks
    except torch.cuda.OutOfMemoryError:
        print(n, run["key"], "OUT OF MEMORY at", len(ids), "tokens; skipped", flush=True)
        cap.pop("final", None); torch.cuda.empty_cache()
        skipped = P.setdefault("_oom", []); skipped.append([run["key"], len(ids)])
        json.dump(skipped, open(f"{OUT}/own9b_oom.json", "w"))
        continue
    hf = cap.pop("final")[0]
    own_t = torch.tensor(own)
    nll = []
    for a in range(0, len(own), 2048):                     # loss of token i from the state at i-1
        pos = own_t[a:a + 2048]
        lg = head(hf[(pos - 1).to(hf.device)].to(head.weight.device)).float()
        tgt = x[0, pos.to(x.device)].to(lg.device)
        nll.append((torch.logsumexp(lg, -1) - lg.gather(1, tgt[:, None])[:, 0]).cpu().numpy())
    nll = np.concatenate(nll) if nll else np.zeros(0, np.float32)
    sm = []
    for si, (ti, kind, ix) in enumerate(segs):
        d = {"turn": ti, "kind": kind, "n": len(ix), "start": ix[0], "end": ix[-1] + 1}
        if krow[si] is not None:
            d["key_row"] = key_off + krow[si]
        else:
            d["mid_row"] = mid_off + mrow[si]
        tk = cap["tok"].get(si)
        if tk is not None:
            TOKS.append(tk); d["tok_row"] = tok_off; d["tok_n"] = len(tk); tok_off += len(tk)
        sm.append(d)
    key_off += nk; mid_off += nm
    KM.append(cap["kmean"]); KX.append(cap["kmax"]); MM.append(cap["mmean"]); PTS.append(cap["pts"]); NLL.append(nll)
    res_meta.append({k: run[k] for k in run if k not in ("prefix_ids", "turns")} | {
        "n_tokens": len(ids), "segs": sm, "nll_row": nll_off, "n_own": len(own),
        "nll_mean": float(nll.mean()) if len(nll) else None, "nll_gt8": int((nll > 8).sum()),
        "finite": bool(np.isfinite(cap["kmean"]).all() and np.isfinite(cap["mmean"]).all() and np.isfinite(cap["pts"]).all()),
        "seconds": round(time.time() - t1, 2), "force_blocked": bool(run.get("force_blocked")),
        "peak_gb": [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(torch.cuda.device_count())]})
    nll_off += len(nll)
    print(n, run["key"], run["label"], "tokens", len(ids), "segs", len(segs), "s", round(time.time() - t1, 1),
          "nll", round(float(nll.mean()), 3) if len(nll) else None, "finite", res_meta[-1]["finite"],
          "peak GB", res_meta[-1]["peak_gb"], "| total", round(time.time() - T0), "s", flush=True)
    if len(res_meta) >= P.get("chunk_runs", 25):
        save()
        key_off = mid_off = tok_off = nll_off = 0
save(final=True)
print("done", round(time.time() - T0), "s", flush=True)
