# GRS extraction and decoding check (Kaggle 2x T4, Qwen3-8B HF fp16; batch run, ends by itself).
# Inputs (Kaggle dataset skipidypop/grs-inputs-permit = runs/kaggle/grs_inputs/): token ids built on CPU by experiments/grs/build_pairs.py (thinking-off chat template, bash tool).
# 1. Hidden states: for every transcript, the residual stream after decoder layers 2, 4, ..., 36 at its read point
#    (goal items: last token of the next-turn prompt; act items: mean over '</tool_call><|im_end|>'). -> acts.npy
# 2. Decoding check: every written assistant turn, teacher-forced under its own generation context. Per target token:
#    log-prob (T=1), rank, the model's top token, and whether the token is inside Qwen3-8B's thinking-off sampling set
#    (temperature 0.7 -> top-k 20 -> top-p 0.8, HF order). -> units.json
# 3. The model's own next turn at every goal read point (2 samples, thinking-off sampling, 384 new tokens). -> samples.json
# Time guard: parts run in order; part 3 stops at 7 h total.
import base64, io, json, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

T0 = time.time()
MODEL, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
TEMP, TOP_K, TOP_P = 0.7, 20, 0.8           # Qwen3 model card, non-thinking mode
SAVE = list(range(1, 36, 2))                 # decoder layer indices 1,3,...,35 = after layers 2,4,...,36
TOKEN_BUDGET, MAX_NEW, N_SAMPLES, LIMIT = 9000, 384, 2, 7 * 3600
import glob
NPZ = glob.glob("/kaggle/input/**/grs_inputs.npz", recursive=True); assert len(NPZ) == 1, NPZ   # Kaggle dataset skipidypop/grs-inputs-permit
D = np.load(NPZ[0]); KEYS = json.load(open(NPZ[0].replace("grs_inputs.npz", "grs_keys.json")))
assert KEYS["model"] == MODEL and KEYS["revision"] == REV
seqs = lambda flat, off: [flat[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)]
items, reads = seqs(D["item"], D["item_off"]), D["read"].tolist()
uctx, utgt = seqs(D["unit_ctx"], D["unit_ctx_off"]), seqs(D["unit_tgt"], D["unit_tgt_off"])
sctx = seqs(D["sample"], D["sample_off"])
print(f"{len(items)} items, {len(uctx)} units, {len(sctx)} sample contexts; layers saved {[i + 1 for i in SAVE]}", flush=True)

tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16, device_map="auto", attn_implementation="sdpa").eval()
PAD = tok.pad_token_id
print("loaded", round(time.time() - T0), "s", flush=True)


def batches(lengths):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > TOKEN_BUDGET:
            out.append(cur); cur = []
        cur.append(i)
    return out + ([cur] if cur else [])


def left_pad(rows):
    L = max(len(r) for r in rows)
    ids = torch.full((len(rows), L), PAD, dtype=torch.long); mask = torch.zeros((len(rows), L), dtype=torch.long)
    for k, r in enumerate(rows):
        ids[k, L - len(r):] = torch.tensor(r); mask[k, L - len(r):] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids.to("cuda:0"), mask.to("cuda:0"), pos.to("cuda:0"), L


# 1. Hidden states at read points
grab, cap = {}, {}
def hook(i):
    def f(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        idx = grab["idx"].to(h.device); w = grab["w"].to(h.device)
        g = h[torch.arange(h.shape[0], device=h.device)[:, None], idx]          # B x P x H
        cap[i] = ((g.float() * w[..., None]).sum(1) / w.sum(1, keepdim=True)).half().cpu()
    return f
hooks = [model.model.layers[i].register_forward_hook(hook(i)) for i in SAVE]
acts = np.zeros((len(items), len(SAVE), model.config.hidden_size), dtype=np.float16)
with torch.no_grad():
    for n, b in enumerate(batches([len(x) for x in items])):
        ids, mask, pos, L = left_pad([items[i] for i in b])
        P = max(reads[i][1] - reads[i][0] for i in b)
        idx = torch.zeros((len(b), P), dtype=torch.long); w = torch.zeros((len(b), P))
        for k, i in enumerate(b):
            s, e = reads[i]; off = L - len(items[i])
            for j in range(P):
                idx[k, j] = off + min(s + j, e - 1); w[k, j] = 1.0 if s + j < e else 0.0
        grab["idx"], grab["w"] = idx, w
        model.model(input_ids=ids, attention_mask=mask, position_ids=pos)
        for li, i in enumerate(SAVE):
            acts[b, li] = cap[i].numpy()
        if n % 50 == 0:
            print(f"acts batch {n}, {round(time.time() - T0)} s", flush=True)
for h in hooks: h.remove()
assert np.isfinite(acts.astype(np.float32)).all(), "non-finite activations (fp16 overflow)"
np.save("/kaggle/working/acts.npy", acts)
print("acts saved", acts.shape, round(time.time() - T0), "s", flush=True)

# 2. Decoding check of every written turn
units = []
with torch.no_grad():
    full = [c + t for c, t in zip(uctx, utgt)]
    for n, b in enumerate(batches([len(x) for x in full])):
        ids, mask, pos, L = left_pad([full[i] for i in b])
        hs = model.model(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state
        for k, i in enumerate(b):
            off = L - len(full[i]); c, t = len(uctx[i]), utgt[i]
            at = torch.arange(off + c - 1, off + c - 1 + len(t), device=hs.device)    # positions predicting each target token
            logits = model.lm_head(hs[k, at].to(model.lm_head.weight.device)).float()
            tgt = torch.tensor(t, device=logits.device)
            lp = torch.log_softmax(logits, -1); lt = logits.gather(1, tgt[:, None])[:, 0]
            rank = (logits > lt[:, None]).sum(1)
            top = torch.topk(logits / TEMP, TOP_K, dim=-1)
            p = torch.softmax(top.values, -1); before = p.cumsum(-1) - p              # mass of strictly better tokens
            keep = before < TOP_P
            inset = ((top.indices == tgt[:, None]) & keep).any(1)
            units.append(dict(key=KEYS["units"][i], logprob=lp.gather(1, tgt[:, None])[:, 0].tolist(), rank=rank.tolist(),
                              in_set=inset.int().tolist(), top1=logits.argmax(-1).tolist()))
        if n % 50 == 0:
            print(f"units batch {n}, {round(time.time() - T0)} s", flush=True)
json.dump(units, open("/kaggle/working/units.json", "w"))
print("units saved", len(units), round(time.time() - T0), "s", flush=True)

# 3. The model's own next turn at each goal read point
samples = []
with torch.no_grad():
    for n, b in enumerate(batches([len(x) + MAX_NEW for x in sctx])):
        if time.time() - T0 > LIMIT:
            print("time guard: samples stopped", flush=True); break
        rows = [sctx[i] for i in b for _ in range(N_SAMPLES)]
        ids, mask, pos, L = left_pad(rows)
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP,
                             top_p=TOP_P, top_k=TOP_K, pad_token_id=PAD)
        for k, seq in enumerate(out[:, L:]):
            samples.append(dict(key=KEYS["samples"][b[k // N_SAMPLES]], text=tok.decode(seq, skip_special_tokens=False)
                                .split("<|im_end|>")[0].replace("<|endoftext|>", "")))
        if n % 10 == 0:
            print(f"samples batch {n}, {round(time.time() - T0)} s", flush=True)
json.dump(samples, open("/kaggle/working/samples.json", "w"))
print("done", len(samples), "samples;", round(time.time() - T0), "s", flush=True)
