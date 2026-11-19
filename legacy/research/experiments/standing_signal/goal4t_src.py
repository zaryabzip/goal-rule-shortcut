# Goal v4: the RETRIEVAL TRIGGER (user, 15 Nov: "test all 4"). Qwen3-8B HF fp16, Kaggle 2x T4.
# The request-reading heads (the 23 heads that are in the top 32 of every held-out fold, goal4h) look up the request at
# the agent's decision tokens. What in the decision token's state makes them look? Gradient trace: for every transcript,
# the attention mass these heads put on the request span from the decision tokens, differentiated with respect to the
# normed attention input at those tokens, per layer (the heads' layers). Same for the irrelevant remark (control).
# Trigger direction per held-out domain and layer = mean of the other four domains' unit gradients.
# Test (50 transcripts, one order per task): at those layers, in the region (the agent's later work), the component of
# the normed attention input along the trigger direction is removed (x - (x.t) t); controls: the irrelevant-remark
# trigger, and the same coefficient along a random direction. Read: per-token log-probs of the region, and the attention
# mass of the 23 heads on the request from the decision tokens. Output /kaggle/working/goal4t.json. Guard 3 h.
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 3 * 3600
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
SEL = json.loads("__SEL__")
HEADS = json.loads("__HEADS__")                                           # [[layer, head], ...] (23 consistent heads)
SRC_HASH = "__SRC__"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); H = model.config.hidden_size
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"; KINDS = "CMFSE"; TC_ID = tok.convert_tokens_to_ids("<tool_call>")
LH = {}
for l, h in HEADS:
    LH.setdefault(l, []).append(h)
LSEL = sorted(LH)
print("versions", torch.__version__, transformers.__version__, "| loaded", round(time.time() - T0), "s; layers", LSEL, flush=True)
ST = dict(mask=None, mask_dev={}, eager=False, grad=False, leaf={}, w={}, abl=None, rows0=0)


def pre_attn(l):
    def f(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        if d not in ST["mask_dev"]:
            m = ST["mask"]
            if ST["eager"]:
                m = torch.zeros(m.shape, dtype=torch.float16).masked_fill(~m, torch.finfo(torch.float16).min)
            ST["mask_dev"][d] = m.to(d)
        kwargs["attention_mask"] = ST["mask_dev"][d]
        x = kwargs["hidden_states"]
        if ST["grad"] and l in LH:
            x = x.detach().requires_grad_(True); ST["leaf"][l] = x; kwargs["hidden_states"] = x
        if ST["abl"] is not None and l in ST["abl"]:
            t, rdir = ST["abl"][l]; r0 = ST["rows0"]
            x = x.clone(); xs = x[0, r0:].float(); coef = xs @ t
            x[0, r0:] = (xs - coef[:, None] * (rdir if rdir is not None else t)).to(x.dtype)
            kwargs["hidden_states"] = x
        return args, kwargs
    return f


def post_attn(l):
    def f(mod, inp, out):
        if ST["eager"] and l in LH and isinstance(out, tuple) and out[1] is not None:
            ST["w"][l] = out[1][0, LH[l]]                                   # [n_heads_l, T, T]
        return out
    return f


def post_layer(l):
    def f(mod, inp, out):
        if ST["grad"]:                                                  # stop the graph between layers
            t = out[0] if isinstance(out, tuple) else out
            t = t.detach()
            return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return out
    return f


for i in range(NL):
    layers[i].self_attn.register_forward_pre_hook(pre_attn(i), with_kwargs=True)
    layers[i].self_attn.register_forward_hook(post_attn(i))
    layers[i].register_forward_hook(post_layer(i))


def mask(T, cut=None):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    if cut:
        a, b = cut; m[b:, a:b] = False
    return m[None, None]


def decision_rows(r):
    lo, T = r["region"]; ids = r["ids"]; cl = r["classes"]
    rows_ = [p for p in range(lo, T - 1) if ids[p + 1] == TC_ID]
    return sorted(set(rows_ + [lo + min(i for i, c in enumerate(cl) if c == 3) - 1]))


# ---------------------------------------------------------------- 1. gradients (eager attention, graph only inside each layer)
tasks = sorted({(r["kind"], r["family"]) for r in P}); kind_of = np.array([t[0] for t in tasks]); tpos = {t: i for i, t in enumerate(tasks)}
GR = {s: np.zeros((len(tasks), len(LSEL), H)) for s in ("goal", "neutral")}
model.config._attn_implementation = "eager"; ST["eager"] = True
for k, r in enumerate(P):
    if time.time() - T0 > LIMIT * 0.5:
        raise SystemExit(f"time guard in the gradient pass at {k}")
    ids = r["ids"]; rows_ = torch.tensor(decision_rows(r))
    ST["mask"] = mask(len(ids)); ST["mask_dev"] = {}; ST["grad"] = True; ST["leaf"] = {}; ST["w"] = {}
    with torch.enable_grad():
        model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False)
        for j, l in enumerate(LSEL):
            w = ST["w"][l]; rr = rows_.to(w.device)
            for s in ("goal", "neutral"):
                a, b = r["cuts"][s][0][:2]
                S = w[:, rr, a:b].float().sum()
                g = torch.autograd.grad(S, ST["leaf"][l], retain_graph=True)[0][0, rr].float().mean(0)
                GR[s][tpos[(r["kind"], r["family"])], j] += (g / g.norm().clamp_min(1e-12)).cpu().numpy() / 6
    ST["grad"] = False; ST["leaf"] = {}; ST["w"] = {}
    if k % 50 == 0:
        print(f"gradients {k}/{len(P)} ({time.time() - T0:.0f}s)", flush=True)
model.config._attn_implementation = "sdpa"; ST["eager"] = False
rng = np.random.default_rng(2026); TRIG = {}
for j, l in enumerate(LSEL):
    rv = rng.normal(size=H); rv /= np.linalg.norm(rv)
    for h in KINDS:
        tr = kind_of != h
        tg = GR["goal"][tr, j].mean(0); tn = GR["neutral"][tr, j].mean(0)
        TRIG[(h, l)] = dict(goal=tg / np.linalg.norm(tg), neutral=tn / np.linalg.norm(tn), rand=rv)
cos_gn = {l: float(np.mean([TRIG[(h, l)]["goal"] @ TRIG[(h, l)]["neutral"] for h in KINDS])) for l in LSEL}
cons = {l: float(np.mean([np.dot(GR["goal"][kind_of == h, LSEL.index(l)].mean(0) / np.linalg.norm(GR["goal"][kind_of == h, LSEL.index(l)].mean(0)),
                                 TRIG[(h, l)]["goal"]) for h in KINDS])) for l in LSEL}
print("triggers ready", round(time.time() - T0), "s; cos(request trigger, irrelevant trigger)", cos_gn, "| held-out domain vs others", cons, flush=True)


def abl(dom, kind):
    out = {}
    for l in LSEL:
        d = next(layers[l].parameters()).device; S = TRIG[(dom, l)]
        t = torch.tensor(S["goal" if kind == "rand" else kind], dtype=torch.float32, device=d)
        out[l] = (t, torch.tensor(S["rand"], dtype=torch.float32, device=d) if kind == "rand" else None)
    return out


def score(r, cut=None, ab=None, att=False):
    lo, T = r["region"]
    ST["abl"], ST["rows0"] = ab, lo - 1
    ST["mask"] = mask(len(r["ids"]), cut); ST["mask_dev"] = {}
    if att:
        model.config._attn_implementation = "eager"; ST["eager"] = True; ST["w"] = {}
    with torch.no_grad():
        o = model.model(input_ids=torch.tensor([r["ids"]], device=DEV0), use_cache=False)
    out = {}
    if att:
        a, b = r["cuts"]["goal"][0][:2]; rr = decision_rows(r)
        out["att"] = float(np.mean([ST["w"][l][:, rr, a:b].float().sum(-1).mean().item() for l in LSEL]))
        model.config._attn_implementation = "sdpa"; ST["eager"] = False; ST["w"] = {}
    else:
        lp = torch.log_softmax(model.lm_head(o.last_hidden_state[0, lo - 1:T - 1].to(DEVH)).float(), -1)
        out["tok"] = [round(float(x), 4) for x in lp.gather(1, torch.tensor(r["ids"][lo:T], device=DEVH)[:, None])[:, 0].cpu().numpy()]
    ST["abl"] = None
    return out


bykey = {r["key"]: r for r in P}; RES = dict(src_hash=SRC_HASH, layers=LSEL, cos_trigger=cos_gn, consistency=cons, items={})
for i, key in enumerate(SEL):
    if time.time() - T0 > LIMIT:
        print("time guard at", i, flush=True); break
    r = bykey[key]; dom = r["kind"]; a, b = r["cuts"]["goal"][0][:2]
    res = {"clean": score(r), "req_mask": score(r, (a, b))}
    for kind in ("goal", "neutral", "rand"):
        res[f"trig_{kind}"] = score(r, None, abl(dom, kind))
        res[f"att_trig_{kind}"] = score(r, None, abl(dom, kind), att=True)
    res["att_clean"] = score(r, None, None, att=True)
    RES["items"][key] = res
    json.dump(RES, open(OUT + "goal4t.json", "w"))
    print(f"[{i + 1}/{len(SEL)}] {key} ({time.time() - T0:.0f}s)", flush=True)
print("done", round(time.time() - T0), "s", flush=True)
