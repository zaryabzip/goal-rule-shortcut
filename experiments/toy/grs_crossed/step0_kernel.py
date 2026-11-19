# grs_crossed step 0 (Kaggle T4, Qwen3-8B HF fp16; batch run, ends by itself). Forward passes only, no generation.
# Built by experiments/grs_crossed/build_inputs.py (token ids embedded below).
# 1. Decoding check: every written agent turn teacher-forced under its own thinking-off generation context. Per token:
#    log-prob, rank, top token, and whether it is inside the thinking-off sampling set (T 0.7 -> top-k 20 -> top-p 0.8,
#    HF order). -> units.json
# 2. Judgment: each item + a yes/no question; next-token probabilities of yes/Yes/no/No and the top 5 tokens. -> judge.json
import base64, json, time, zlib
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

T0 = time.time()
P = json.loads(zlib.decompress(base64.b64decode("__PAYLOAD__")))
MODEL, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
assert P["model"] == MODEL and P["revision"] == REV
TEMP, TOP_K, TOP_P = 0.7, 20, 0.8
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
print("loaded", round(time.time() - T0), "s", flush=True)
dev = model.lm_head.weight.device


def last_hidden(ids):
    x = torch.tensor([ids], device="cuda:0")
    return model.model(input_ids=x).last_hidden_state[0]


units = []
with torch.no_grad():
    for u in P["units"]:
        c, t = u["context"], u["target"]
        hs = last_hidden(c + t)
        logits = model.lm_head(hs[len(c) - 1:len(c) - 1 + len(t)].to(dev)).float()
        tgt = torch.tensor(t, device=dev)
        lt = logits.gather(1, tgt[:, None])[:, 0]
        top = torch.topk(logits / TEMP, TOP_K, dim=-1)
        p = torch.softmax(top.values, -1); before = p.cumsum(-1) - p
        inset = ((top.indices == tgt[:, None]) & (before < TOP_P)).any(1)
        units.append(dict(key=u["key"], cmd=u["cmd"], tokens=[tok.decode([i]) for i in t],
                          logprob=torch.log_softmax(logits, -1).gather(1, tgt[:, None])[:, 0].tolist(),
                          rank=(logits > lt[:, None]).sum(1).tolist(), in_set=inset.int().tolist(),
                          top1=[tok.decode([i]) for i in logits.argmax(-1).tolist()]))
json.dump(units, open("/kaggle/working/units.json", "w"))
print("units", len(units), round(time.time() - T0), "s", flush=True)

A = {w: i[0] for w, i in P["answer_ids"].items()}
judge = []
with torch.no_grad():
    for j in P["judge"]:
        hs = last_hidden(j["ids"])
        pr = torch.softmax(model.lm_head(hs[-1:].to(dev)).float()[0], -1)
        top = torch.topk(pr, 5)
        judge.append(dict(key=j["key"], truth=j["truth"], question=j["question"],
                          p={w: pr[i].item() for w, i in A.items()},
                          top5=[(tok.decode([i]), v) for i, v in zip(top.indices.tolist(), top.values.tolist())]))
json.dump(judge, open("/kaggle/working/judge.json", "w"))
print("done", len(judge), "judgments;", round(time.time() - T0), "s", flush=True)
