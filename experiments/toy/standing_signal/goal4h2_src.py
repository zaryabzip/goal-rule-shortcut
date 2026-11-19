# Goal v4 heads DOUBLE DISSOCIATION (14 Nov; follows goal4h, where hiding the request from its top heads removed
# 27-89% of the request-cut damage). Same machinery as goal4h_src.py. Conditions: request hidden from the request-reading
# heads, fact hidden from the fact-reading heads (k = 128, 512), each vs as many random heads; fact hidden from all heads;
# head specificity: goal-only heads (request readers outside the fact's top 256) and fact-only heads (64 each), with the
# request or the fact hidden from each set (2 x 2).
# (goal4h header follows.) Goal v4 heads dose-response (14 Nov, lead from goal4s: removing the standing signal did not hurt, and 772 heads
# consistently re-read the request). Qwen3-8B HF fp16, Kaggle 2x T4. Teacher-forced, the same 50 transcripts (one order
# per task) as goal4s. For each held-out domain, heads are ranked on the OTHER four domains by how much more they attend
# to the request than to the length-matched irrelevant remark (goal4s attention pass; positive in all four training
# domains, ranked by the mean of the per-domain medians). Conditions: clean; request hidden from all heads (request
# cut); the request hidden from only the top k heads, k = 8, 32, 128, 512; the same number of random heads with the
# same count per layer (drawn from the heads not picked); and, as a control, the irrelevant remark hidden from its own
# top 128 heads (ranked by the mean irrelevant-minus-request mass; few heads favour it in all four domains). Read: per-token log-probs of the agent's own commands and final reply (scored in analyze_goal4h.py).
# Output: /kaggle/working/goal4h.json. Time guard 3 h.
import base64, gzip, hashlib, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 3 * 3600
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))           # the 50 transcripts
HEADS = json.loads(gzip.decompress(base64.b64decode("__HEADS__")))        # {domain: {cond: [[layer, head], ...]}}
SRC_HASH = "__SRC__"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); NH = model.config.num_attention_heads
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"
print("versions", torch.__version__, transformers.__version__, "| loaded", round(time.time() - T0), "s;", len(P), "transcripts", flush=True)
ST = dict(mask=None, mask_dev={}, head_cut=None)


def pre_attn(l):
    def f(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        hc = ST["head_cut"]
        if hc is not None and l in hc:
            heads, (a, b) = hc[l]
            m = ST["mask"].expand(1, NH, -1, -1).clone()
            m[0, heads, b:, a:b] = False
            kwargs["attention_mask"] = m.to(d)
            return args, kwargs
        if d not in ST["mask_dev"]:
            ST["mask_dev"][d] = ST["mask"].to(d)
        kwargs["attention_mask"] = ST["mask_dev"][d]
        return args, kwargs
    return f


HOOKS = [layers[i].self_attn.register_forward_pre_hook(pre_attn(i), with_kwargs=True) for i in range(NL)]


def rows(T, cut):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b in cut or []:
        m[b:, a:b] = False
    return m[None, None]


def score(r, cut=None, heads=None, span="goal"):
    ST["mask"] = rows(len(r["ids"]), cut); ST["mask_dev"] = {}; ST["head_cut"] = None
    if heads is not None:
        a, b = r["cuts"][span][0][:2]; hc = {}
        for l, hh in heads:
            hc.setdefault(l, ([], (a, b)))[0].append(hh)
        ST["head_cut"] = hc
    with torch.no_grad():
        o = model.model(input_ids=torch.tensor([r["ids"]], device=DEV0), use_cache=False)
    ST["head_cut"] = None
    lo, T = r["region"]
    lp = torch.log_softmax(model.lm_head(o.last_hidden_state[0, lo - 1:T - 1].to(DEVH)).float(), -1)
    tl = lp.gather(1, torch.tensor(r["ids"][lo:T], device=DEVH)[:, None])[:, 0].cpu().numpy()
    return [round(float(x), 4) for x in tl]


# check: an empty head set equals the clean pass; all heads equal the request cut
r0 = P[0]
c0 = np.array(score(r0)); e0 = np.array(score(r0, heads=[])); q0 = np.array(score(r0, cut=[tuple(r0["cuts"]["goal"][0][:2])]))
a0 = np.array(score(r0, heads=[[l, h] for l in range(NL) for h in range(NH)]))
CHECK = dict(empty_vs_clean=float(np.abs(c0 - e0).max()), all_heads_vs_cut=float(np.abs(a0 - q0).max()))
print("check", CHECK, flush=True)
assert CHECK["empty_vs_clean"] < 1e-6 and CHECK["all_heads_vs_cut"] < 0.05, CHECK
RES = dict(src_hash=SRC_HASH, check=CHECK, items={})
for i, r in enumerate(P):
    if time.time() - T0 > LIMIT:
        print("time guard at", i, flush=True); break
    dom = r["kind"]; H = HEADS[dom]
    res = dict(clean=score(r), req_mask=score(r, cut=[tuple(r["cuts"]["goal"][0][:2])]),
               fact_mask=score(r, cut=[tuple(r["cuts"]["fact"][0][:2])]))
    for name, hs in H.items():                                          # name: <span>_<set>_top<k>
        res[name] = score(r, heads=hs, span=name.split("_")[0])
    RES["items"][r["key"]] = res
    json.dump(RES, open(OUT + "goal4h2.json", "w"))
    print(f"[{i + 1}/{len(P)}] {r['key']} ({time.time() - T0:.0f}s)", flush=True)
print("done", round(time.time() - T0), "s", flush=True)
