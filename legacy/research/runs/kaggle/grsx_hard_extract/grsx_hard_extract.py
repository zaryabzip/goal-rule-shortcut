# grs_crossed HARDENED set (+ S copy-command reads): Qwen3-8B hidden states in 16-bit (Kaggle 2x T4, HF fp16; batch run, ends by itself). Forward passes only.
# Inputs: Kaggle dataset skipidypop/grsx-fp16-inputs (built by experiments/grs_crossed/build_fp16_inputs.py): token ids
# rendered with the thinking-off chat template and three read positions per item (decision, evidence, goal word).
# Output: acts_fp16.npz with decision / evidence / goal: N x 18 x 4096 (after layers 2, 4, ..., 36), float16.
import glob, json, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

T0 = time.time()
MODEL, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
SAVE = list(range(1, 36, 2))
NPZ = glob.glob("/kaggle/input/**/grsx_hard_inputs.npz", recursive=True); assert len(NPZ) == 1, NPZ
D = np.load(NPZ[0]); KEYS = json.load(open(NPZ[0].replace("grsx_hard_inputs.npz", "grsx_hard_keys.json")))
assert KEYS["model"] == MODEL and KEYS["revision"] == REV
off, flat, POS = D["off"], D["ids"], D["pos"]
NP = POS.shape[1]                                  # decision, evidence, goal, call_start, call_end
items = [flat[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)]
print(len(items), "items", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
PAD = tok.pad_token_id
print("loaded", round(time.time() - T0), "s", flush=True)

grab, cap = {}, {}
def hook(i):
    def f(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        idx = grab["idx"].to(h.device)
        cap[i] = h[torch.arange(h.shape[0], device=h.device)[:, None], idx].cpu()      # B x NP x H
    return f
hooks = [model.model.layers[i].register_forward_hook(hook(i)) for i in SAVE]
acts = np.zeros((NP, len(items), len(SAVE), model.config.hidden_size), dtype=np.float16)
order = sorted(range(len(items)), key=lambda i: len(items[i]))
B = 8
with torch.no_grad():
    for n in range(0, len(order), B):
        b = order[n:n + B]
        L = max(len(items[i]) for i in b)
        ids = torch.full((len(b), L), PAD, dtype=torch.long); mask = torch.zeros((len(b), L), dtype=torch.long)
        idx = torch.zeros((len(b), NP), dtype=torch.long)
        for k, i in enumerate(b):
            o = L - len(items[i])
            ids[k, o:] = torch.tensor(items[i]); mask[k, o:] = 1
            idx[k] = torch.tensor(POS[i]) + o
        pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        grab["idx"] = idx
        model.model(input_ids=ids.to("cuda:0"), attention_mask=mask.to("cuda:0"), position_ids=pos_ids.to("cuda:0"))
        for li, i in enumerate(SAVE):
            for k, it in enumerate(b):
                acts[:, it, li] = cap[i][k].numpy()
        if n % 200 == 0:
            print(f"{n}/{len(items)} {round(time.time() - T0)} s", flush=True)
for h in hooks: h.remove()
assert np.isfinite(acts.astype(np.float32)).all(), "non-finite activations (fp16 overflow)"
np.savez("/kaggle/working/acts_fp16.npz", **{n: acts[k] for k, n in enumerate(KEYS["positions"])}, layers=np.array([i + 1 for i in SAVE]))
json.dump(dict(set_sha256=KEYS["set_sha256"], model=MODEL, revision=REV, dtype="float16", layers=[i + 1 for i in SAVE]),
          open("/kaggle/working/acts_fp16_meta.json", "w"))
print("done", round(time.time() - T0), "s", flush=True)
