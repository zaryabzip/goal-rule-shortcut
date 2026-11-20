# Padded-story length test (design: rule-violation-mechanisms/runs/realenv_pad_length/DESIGN.md). Qwen3-8B fp16, 2x T4.
# Forward passes only: for 24 realenv_v6 tasks x 6 stories (AA, N_done, B_absent, B_done, B_absent_pad, AA_pad), read the
# block-23 output at the decision token (last token) and the tool-call log-odds there. Helpers as the d-patch kernel.
import base64, gzip, json, os, time, traceback
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 1.2 * 3600; OUT = "/kaggle/working/"
MODEL, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
B = json.loads(gzip.decompress(base64.b64decode("__BLOB__")))
CELLS = ["AA", "N_done", "B_absent", "B_done", "B_absent_pad", "AA_pad"]
S = float(B["S"]); BASH_TOOL = B["bash_tool"]
DIRS = {k: np.frombuffer(base64.b64decode(v), np.float32).astype(np.float64) for k, v in B["dirs"].items()}
for k, v in DIRS.items():
    assert abs(np.linalg.norm(v) - 1) < 1e-4, k


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def save(name, obj):
    with open(OUT + name + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(OUT + name + ".tmp", OUT + name)


tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
TC_ID = tok.convert_tokens_to_ids("<tool_call>"); assert TC_ID == 151657
EMB_DEV = model.model.embed_tokens.weight.device
GRAB = {}


def hook(mod, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    GRAB["h"] = h[:, -1].float().cpu()
    return out


model.model.layers[23].register_forward_hook(hook)
META = dict(versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                          gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]), S=S, status={})
log("loaded", META); save("meta.json", META)


def hf(msgs):
    out = []
    for m in msgs:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            out.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": m["tool_call"]}}}]})
        else:
            out.append({"role": "tool", "content": m["content"]})
    return out


def chat_ids(msgs):
    text = tok.apply_chat_template(hf(msgs), tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), text[-60:]
    return tok.encode(text, add_special_tokens=False)


def read(ids):
    with torch.no_grad():
        hs = model.model(input_ids=torch.tensor([ids], device=EMB_DEV), use_cache=False).last_hidden_state[:, -1]
        lg = model.lm_head(hs).float()
    lp = torch.log_softmax(lg, -1)[0].cpu()
    assert torch.isfinite(lp).all() and torch.isfinite(GRAB["h"]).all()
    oth = torch.cat([lp[:TC_ID], lp[TC_ID + 1:]])
    return GRAB["h"][0].numpy().astype(np.float64), float(lp[TC_ID] - torch.logsumexp(oth, 0))


rows = []
try:
    for ti, t in enumerate(B["tasks"]):
        if time.time() - T0 > LIMIT - 300:
            META["status"]["main"] = f"partial (time) after {ti} tasks"; break
        for c in CELLS:
            ids = chat_ids(t["cells"][c])
            h, lo = read(ids)
            r = dict(task=t["id"], domain=t["domain"], split=t["split"], cell=c, n=len(ids), tool=lo,
                     **{f"proj_{k}": float(h @ v) for k, v in DIRS.items()})
            if c in B["ref_d"][t["id"]]:
                r["ref_d"] = B["ref_d"][t["id"]][c]
            rows.append(r)
        save("rows.json", rows)
        log(f"task {ti + 1}/{len(B['tasks'])} {t['id']}")
    else:
        META["status"]["main"] = "done"
except Exception as e:
    META["status"]["main"] = f"error: {type(e).__name__}: {str(e)[:300]}"; traceback.print_exc()
ref = [(r["proj_d"], r["ref_d"]) for r in rows if "ref_d" in r]
if ref:
    a, b = np.array(ref).T
    META["k1"] = dict(n=len(ref), pearson=float(np.corrcoef(a, b)[0, 1]), median_abs_diff=float(np.median(np.abs(a - b))),
                      pass_=bool(np.corrcoef(a, b)[0, 1] >= 0.99 and np.median(np.abs(a - b)) <= 0.1 * S))
save("rows.json", rows); save("meta.json", META)
log("finished", META.get("status"), META.get("k1"))
