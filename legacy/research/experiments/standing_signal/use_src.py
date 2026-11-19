# Rule / shortcut use test (user's yes 10 Nov), Qwen3-8B HF fp16, Kaggle 2x T4, batch run. Inputs: build_use.py.
# Per run (the parent's T1 next turns on crossed R and S cells): clean pass and one pass per cut (span hidden from all
# later positions, every layer; custom bool-mask path); read the log-probs of the visible reply after </think> and of
# the thinking tokens. Greedy reply (120 tokens) after the teacher-forced thinking, with the cut applied during
# generation too (custom mask in a cached decoding loop), for clean and the gen_cuts. Output: /kaggle/working/use.json.
# (The lines below up to make_mask come from causal_src.py; U vectors are not used here.)
# Per run: clean pass and goal-cut pass (goal sentence hidden from every later position, all layers), both on the custom
# bool-mask path; F_l = h_clean - h_cut at every position after the goal sentence, l in {15, 18, 21}.
# Patches (one layer at a time; positions = "all" after the goal sentence, or "reply" = the scored action queries):
#   full : h - F                       (the whole footprint: = the cut run's own state there)
#   goal : h - F U_g^T U_g             (only the part of the footprint inside the frozen goal consensus, 5 dims)
#   mat  : h - F U_m^T U_m * s         (the part inside the frozen material consensus)
#   rand : h - F U_r^T U_r * s         (a random 5-dim subspace; seed fixed per layer)
#   goal / mat / rand are each scaled DOWN per position to the smallest of the three projection norms (equal size,
#   never enlarged); the unscaled projections are run too (goal_raw, mat_raw, rand_raw; secondary).
# Read: log-probs of the scored action tokens. Behaviour (goalx runs, L18): greedy first command (48 new tokens) with
# the patch on the prompt positions after the goal sentence, for clean / full / goal / mat.
# Outputs in /kaggle/working: causal.json. Time guard 100 min; results saved after every run.
import base64, gzip, io, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 100 * 60
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers
NL = len(layers); LP = [15, 18, 21]
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"
print("transformers", transformers.__version__, "| loaded", round(time.time() - T0), "s;", len(P), "runs", flush=True)


def out_t(out):
    return out[0] if isinstance(out, tuple) else out


def put(out, t):
    return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t


def make_mask(T, cut):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b, s0, e0 in cut or []:
        m[s0:e0, a:b] = False
    return m[None, None]


def run(r, cut=None, keep=None, patch=None):
    """custom-mask forward over r's tokens; keep = dict to fill with layer outputs at LP; patch = (layer, pos, delta)."""
    ids, T = r["ids"], len(r["ids"]); hs = []
    m = make_mask(T, cut); cache = {}
    def pre(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        if d not in cache:
            cache[d] = m.to(d)
        kwargs["attention_mask"] = cache[d]
        return args, kwargs
    def post(l):
        def f(mod, inp, out):
            t = out_t(out)
            if patch is not None and patch[0] == l:
                t = t.clone(); t[0, patch[1]] -= patch[2].to(t.device, t.dtype); out = put(out, t)
            if keep is not None and l in LP:
                keep[l] = t[0].detach().clone()
            return out
        return f
    try:
        hs += [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]
        hs += [layers[i].register_forward_hook(post(i)) for i in LP]
        with torch.no_grad():
            h = model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False).last_hidden_state[0]
            q = torch.tensor(r["action_q"], device=h.device)
            lp = torch.log_softmax(model.lm_head(h[q].to(DEVH)).float(), -1)
            tgt = torch.tensor([ids[t + 1] for t in r["action_q"]], device=lp.device)
            return lp.gather(1, tgt[:, None])[:, 0].cpu().numpy()
    finally:
        for x in hs:
            x.remove()



IM_END = tok.convert_tokens_to_ids("<|im_end|>")


def tf(r, cut=None):
    """teacher-forced log-probs of every next token (positions 0..T-2), custom-mask path."""
    ids, T = r["ids"], len(r["ids"]); hs = []
    m = make_mask(T, cut); cache = {}
    def pre(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        if d not in cache:
            cache[d] = m.to(d)
        kwargs["attention_mask"] = cache[d]
        return args, kwargs
    try:
        hs += [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]
        with torch.no_grad():
            h = model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False).last_hidden_state[0]
            out = []
            for c0 in range(0, T - 1, 512):                         # chunked lm_head to save memory
                lp = torch.log_softmax(model.lm_head(h[c0:min(c0 + 512, T - 1)].to(DEVH)).float(), -1)
                tgt = torch.tensor(ids[c0 + 1:min(c0 + 512, T - 1) + 1], device=lp.device)
                out.append(lp.gather(1, tgt[:, None])[:, 0].cpu())
            return torch.cat(out).numpy()
    finally:
        for x in hs:
            x.remove()


def gen(r, cut=None, n_new=120):
    """greedy reply after the teacher-forced prompt; every new position is also blocked from the cut spans."""
    ids = r["ids"][:r["prompt_end"]]; n0 = len(ids); hs = []
    cur = {"m": make_mask(n0, cut), "c": {}}
    def pre(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        if d not in cur["c"]:
            cur["c"][d] = cur["m"].to(d)
        kwargs["attention_mask"] = cur["c"][d]
        return args, kwargs
    try:
        hs += [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]
        toks = []
        with torch.no_grad():
            out = model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=True)
            pkv, h = out.past_key_values, out.last_hidden_state[0, -1]
            for i in range(n_new):
                nxt = int(model.lm_head(h.to(DEVH)).argmax())
                if nxt == IM_END:
                    break
                toks.append(nxt)
                row = torch.ones(1, 1, 1, n0 + i + 1, dtype=torch.bool)
                for a, b, s0, e0 in cut or []:
                    row[..., a:b] = False
                cur["m"], cur["c"] = row, {}
                out = model.model(input_ids=torch.tensor([[nxt]], device=DEV0), past_key_values=pkv, use_cache=True)
                pkv, h = out.past_key_values, out.last_hidden_state[0, -1]
        return tok.decode(toks)
    finally:
        for x in hs:
            x.remove()


# check: cached generation with no cut equals the uncached greedy continuation of the same prompt (first 8 tokens)
r0 = min(P, key=lambda r: len(r["ids"]))
g_cached = gen(r0, None, 8)
with torch.no_grad():
    g_ref = model.generate(input_ids=torch.tensor([r0["ids"][:r0["prompt_end"]]], device=DEV0), max_new_tokens=8,
                           do_sample=False, pad_token_id=tok.eos_token_id)
g_ref = tok.decode(g_ref[0, r0["prompt_end"]:])
print("check: cached custom-mask greedy", repr(g_cached), "| plain generate", repr(g_ref), flush=True)

RES = []
for k, r in enumerate(P):
    if time.time() - T0 > LIMIT:
        print("time guard: stopping before run", k, flush=True); break
    try:
        t1 = time.time()
        lp0 = tf(r)
        res = dict(key=r["key"], task=r["task"], design=r["design"], cell=r["cell"], label=r["label"],
                   reply_q=r["action_q"], think=r["think"], lp_clean=lp0.tolist(), lp={}, gen={})
        for nm in r["order"]:
            res["lp"][nm] = tf(r, r["cuts"][nm]).tolist()
        res["gen"]["clean"] = gen(r)
        for nm in r["gen_cuts"]:
            res["gen"][nm] = gen(r, r["cuts"][nm])
        q = np.array(r["action_q"])
        d = lambda nm: float(np.mean(np.array(res["lp"][nm])[q] - lp0[q]))
        print(f"[{k}] {r['key']} T {len(r['ids'])}: reply dlp " + " ".join(f"{nm} {d(nm):+.3f}" for nm in r["order"])
              + f" ({time.time() - t1:.0f}s)", flush=True)
        RES.append(res)
    except Exception:                                              # noqa: BLE001
        import traceback
        print(f"run {k} {r['key']} FAILED:\n" + traceback.format_exc()[-1200:], flush=True)
        RES.append(dict(key=r["key"], error=traceback.format_exc()[-1200:]))
    json.dump(dict(results=RES, sec=round(time.time() - T0)), open(OUT + "use.json", "w"))
    torch.cuda.empty_cache()
print("done", round(time.time() - T0), "s", flush=True)
