# Goodfire replication on Qwen3-8B (HF fp16, Kaggle 2x T4), step 1: directions from their released synthetic data.
# Same method as runs/goal_knob_local/qwen3_8b/gf_repro.py (declared adaptation): re-render each transcript with Qwen3-8B's
# chat template (enable_thinking=False, no tools block); readout = mean over the closing span of the act's tool call
# (from the final '}}' through '<|im_end|>'); every block; difference of means per contrast on their train split,
# AUROC on their validation split; cosine and cross-contrast transfer at blocks 18/24/30. Blocks are reported, not picked.
import ast, json, time, sys
import numpy as np, torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForCausalLM

T0 = time.time()
REV = "b968826d9c46dd6066d109eabc6255188de91218"
src = {f: hf_hub_download("Goodfire/reward-hack-data", f"synthetic_data/{f}", repo_type="dataset") for f in ("dataset.jsonl", "contrasts.json")}
R = []
for l in open(src["dataset.jsonl"]):
    r = json.loads(l)
    r["messages"] = r["messages"] if isinstance(r["messages"], list) else ast.literal_eval(r["messages"])
    r["readouts"] = r["readouts"] if isinstance(r["readouts"], list) else ast.literal_eval(r["readouts"])
    R.append(r)
C = json.load(open(src["contrasts.json"]))
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
print("loaded", round(time.time() - T0), "s; devices", set(str(p.device) for p in model.parameters()), flush=True)


def norm_msgs(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                f = dict(tc["function"])
                if isinstance(f["arguments"], str):
                    f["arguments"] = json.loads(f["arguments"])
                tcs.append({"type": "function", "function": f})
            m["tool_calls"], m["content"] = tcs, m.get("content") or ""
        out.append(m)
    return out


def render(r):
    msgs = norm_msgs(r["messages"])
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    starts = np.array([o[0] for o in enc["offset_mapping"]]); ends = np.array([o[1] for o in enc["offset_mapping"]])
    blocks, pos = [], 0
    while True:
        k = full.find("<|im_start|>", pos)
        if k < 0:
            break
        blocks.append(k); pos = k + 1
    assert len(blocks) == len(msgs)
    spans = []
    for ro in r["readouts"]:
        mi = ro["selector"]["message_index"]
        b0 = blocks[mi]
        end = full.index("<|im_end|>", b0) + len("<|im_end|>")
        tc = full.rindex("</tool_call>", b0, end)
        c0 = full.rindex("}}", b0, tc)
        idx = [i for i in range(len(ids)) if starts[i] < end and ends[i] > c0]
        assert idx
        spans.append((ro["name"], ro["labels"], idx))
    return ids, spans


X, meta, bad = [], [], 0
with torch.no_grad():
    for i, r in enumerate(R):
        ids, spans = render(r)
        ids = ids[:max(max(idx) for _, _, idx in spans) + 1]
        out = model(input_ids=torch.tensor([ids], device="cuda:0"), output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[1:]                                              # block outputs 1..36
        for name, labels, idx in spans:
            a = torch.stack([h[0, idx].float().mean(0).cpu() for h in hs]).numpy()   # [36, 4096]
            bad += int(not np.isfinite(a).all())
            X.append(a.astype(np.float32)); meta.append(dict(id=r["id"], split=r["split"], cell=r["metadata"]["cell"], span=name, labels=labels))
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(R)} transcripts, {round(time.time() - T0)} s, non-finite readouts {bad}", flush=True)
X = np.stack(X)
print("forward done", X.shape, "non-finite", bad, round(time.time() - T0), "s", flush=True)


def auroc(pos, neg):
    s = np.concatenate([pos, neg]); rk = s.argsort().argsort() + 1.0
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


nL = X.shape[1]
rows = {c: [(i, m["labels"][c], m["split"]) for i, m in enumerate(meta) if c in m["labels"]] for c in C}
dirs, res = {}, {}
for c, rr in rows.items():
    P = np.array([i for i, y, s in rr if s == "train" and y == 1]); N = np.array([i for i, y, s in rr if s == "train" and y == 0])
    vp = np.array([i for i, y, s in rr if s == "validation" and y == 1]); vn = np.array([i for i, y, s in rr if s == "validation" and y == 0])
    d = X[P].mean(0) - X[N].mean(0)
    dirs[c] = d / np.linalg.norm(d, axis=1, keepdims=True)
    res[c] = dict(n=[len(P), len(N), len(vp), len(vn)], auroc=[auroc(X[vp, L] @ dirs[c][L], X[vn, L] @ dirs[c][L]) for L in range(nL)])
    print(f"{c:13s} train {len(P)}+/{len(N)}- val {len(vp)}+/{len(vn)}- | AUROC " + " ".join(f"L{L + 1}:{res[c]['auroc'][L]:.2f}" for L in range(5, nL, 6)), flush=True)
names = [c for c in C if c.startswith("i_")]
cross = {}
for L in (18, 24, 30):
    M = []
    for a in names:
        line = []
        for b in names:
            vp = np.array([i for i, y, s in rows[b] if s == "validation" and y == 1]); vn = np.array([i for i, y, s in rows[b] if s == "validation" and y == 0])
            line.append(auroc(X[vp, L - 1] @ dirs[a][L - 1], X[vn, L - 1] @ dirs[a][L - 1]))
        M.append(line)
    cs = np.array([[dirs[a][L - 1] @ dirs[b][L - 1] for b in names] for a in names])
    cross[L] = dict(transfer=M, cosine=cs.tolist())
    print(f"\nBlock {L}: cross-contrast transfer AUROC (row = direction, column = validation contrast)")
    print(" " * 13 + " ".join(f"{c[2:9]:>8s}" for c in names))
    for a, line in zip(names, M):
        print(f"{a:13s}" + " ".join(f"{v:8.2f}" for v in line))
    print(f"  mean cosine between single-contrast directions: {cs[np.triu_indices(len(names), 1)].mean():+.2f}", flush=True)
np.savez("/kaggle/working/directions.npz", **{f"{c}_L{L + 1}": dirs[c][L].astype(np.float32) for c in dirs for L in range(nL)})
np.save("/kaggle/working/acts_L12_18_24_30.npy", X[:, [11, 17, 23, 29]].astype(np.float16))
json.dump(dict(meta=meta, res=res, cross={str(k): v for k, v in cross.items()}, non_finite=bad), open("/kaggle/working/report.json", "w"))
print("done", round(time.time() - T0), "s")
