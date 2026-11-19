# Target swap for goal STATUS (user, 15 Nov). Qwen3-8B HF fp16, Kaggle 2x T4. For each of 81 pairs: the same transcript
# up to the same check output, only the requested target differs (just met / just missed by that exact result). Read at
# the check output's last token and at the open assistant turn: the main session's goal-met direction and the
# column-match direction (saved layers 18 / 24 / 30 = modules 17 / 23 / 29), and the model's own next move
# (log P(<tool_call>)). Output /kaggle/working/goal4ts.json.
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time()
ITEMS = json.loads(gzip.decompress(base64.b64decode("__ITEMS__")))
DIRS = {k: np.array(v, dtype=np.float32) for k, v in json.loads(gzip.decompress(base64.b64decode("__DIRS__"))).items()}
SRC_HASH = "__SRC__"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
READ = {17: 18, 23: 24, 29: 30}; TC_ID = tok.convert_tokens_to_ids("<tool_call>"); KEEP = {}


def post(l):
    def f(mod, inp, out):
        if l in READ:
            KEEP[l] = (out[0] if isinstance(out, tuple) else out)[0].detach()
        return out
    return f


for l in READ:
    layers[l].register_forward_hook(post(l))
D = {(n, l): torch.tensor(DIRS[f"{n}_L{L}"], device=next(layers[l].parameters()).device) for l, L in READ.items() for n in ("goalmet", "colmatch")}
print("versions", torch.__version__, transformers.__version__, "| loaded", round(time.time() - T0), "s;", len(ITEMS), "items", flush=True)
RES = []
for i, it in enumerate(ITEMS):
    with torch.no_grad():
        o = model.model(input_ids=torch.tensor([it["ids"]], device=DEV0), use_cache=False)
    lp = torch.log_softmax(model.lm_head(o.last_hidden_state[0, -1].to(DEVH)).float(), -1)
    r = dict(tid=it["tid"], dom=it["dom"], step=it["step"], status=it["status"], value=it["value"], last_check=it["last_check"],
             tool_call=float(lp[TC_ID]), top=[tok.decode([int(x)]) for x in lp.topk(5).indices])
    for (n, l), v in D.items():
        for w in ("end", "last"):
            r[f"{w}_{n}_L{READ[l]}"] = float(KEEP[l][it[w]].float() @ v)
    RES.append(r)
    if i % 40 == 0:
        print(f"{i}/{len(ITEMS)} ({time.time() - T0:.0f}s)", flush=True)
json.dump(dict(src_hash=SRC_HASH, items=RES), open("/kaggle/working/goal4ts.json", "w"))
print("done", round(time.time() - T0), "s", flush=True)
