# GS-knock (is the goal used when the agent keeps working after a FAIL?), Qwen3-8B HF fp16, Kaggle 2x T4, forward only.
# Inputs (runs/goal_knob_local/qwen3_8b/gs_knock_build.py): the 58 gs_patch pairs (QP S1 = first failure, S3 = second
# failure; coding, regex, SQL), bare results; FAIL and PASS twins differ in one token (the last result). The prompt ends
# with the agent's next turn opened with thinking off. Spans: task = the user message content (the task statement);
# goal = task + the tool response that shows the specification (docstring or spec.md); control = as many tokens as
# goal (fewer for 23 pairs) from the command strings the agent wrote (no docstrings, no chat-format tokens).
# Readout: log-odds that the next token is '<tool_call>' (keep working) at the last position.
# Arm 1, attention knockout (bool mask given to every attention call of the chosen layers):
#   dec_*  = the decision position (last token) cannot attend to the span; all layers (goal also per band of 12 layers);
#   all_*  = no later position can attend to the span (the span is cut off from everything after it); all layers.
#   For task, goal and control. Baseline for arm 1 = the same mask path with nothing blocked (mask0), per prompt.
#   Matched comparison: dec_goal vs dec_control (same query, similar size); all_* spans sit at different places.
# Arm 2, head L18H21 (layer index 17, head 21; the head that looks back at the task after a failure in qp_attn):
#   zero each of the 32 heads of layer 17 at positions result..end (FAIL prompt); H21 zero at the last token only;
#   H21 x2 at result..end; H21 zero on the PASS prompt.
# Arm 3, goal-status direction at the decision position: u_L = unit mean(PASS - FAIL) of the last-token residual after
#   layer L over the BUILD pairs; on each TEST pair add c u_L to the FAIL run (c = (h_pass - h_fail) . u_L, i.e. only
#   that component of the pair's own difference) at one layer, L = 17..29; controls: 3 random unit vectors at the same
#   |c|; reverse: subtract c u_L from the PASS run. Cross-family: u from coding build pairs, applied to all regex/SQL pairs.
# Checks first: a bool causal mask gives the clean log-odds; blocking the last token from everything but itself moves it.
# Output: /kaggle/working/gs_knock.json (+ resid.npz: last-token residuals, all layers, fp16; u). Time guard: 150 min.
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM

T0 = time.time(); LIMIT = 150 * 60
P = json.loads(gzip.decompress(base64.b64decode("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")))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
layers = model.model.layers
NL, TC, HD, NH = len(layers), 151657, model.config.head_dim, model.config.num_attention_heads
HL, HH = 17, 21
BANDS = {"b1_12": range(0, 12), "b13_24": range(12, 24), "b25_36": range(24, 36)}
DLAYERS = list(range(17, 30))
print("transformers", transformers.__version__, "| torch", torch.__version__, "| loaded", round(time.time() - T0), "s;",
      len(P), "pairs; layers", NL, "heads", NH, "head_dim", HD, flush=True)


def mem():
    return " ".join(f"gpu{i} {torch.cuda.max_memory_allocated(i) / 2**30:.1f}GB" for i in range(torch.cuda.device_count()))


def out_t(out):
    return out[0] if isinstance(out, tuple) else out


def put(out, t):
    return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t


def mask_hook(m):
    cache = {}
    def f(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        if d not in cache:
            cache[d] = m.to(d)
        kwargs["attention_mask"] = cache[d]
        return args, kwargs
    return f


def head_hook(pos, h, scale):
    def f(mod, args):
        x = args[0].clone(); x[:, pos, h * HD:(h + 1) * HD] *= scale
        return (x,) + tuple(args[1:])
    return f


def add_hook(vec):
    def f(mod, inp, out):
        t = out_t(out).clone(); t[:, -1] += vec.to(t.device, t.dtype)
        return put(out, t)
    return f


def run(ids, knock=None, head=None, add=None, capture=False):
    """knock = (queries, keys, layer list); head = (positions, head, scale) at layer HL; add = (layer, vector)."""
    T, hs, cap = len(ids), [], {}
    try:
        if knock is not None:
            q, k, ls = knock
            m = torch.tril(torch.ones(T, T, dtype=torch.bool))
            if q and k:
                m[torch.tensor(q)[:, None], torch.tensor(k)[None, :]] = False
            m = m[None, None]
            hs += [layers[i].self_attn.register_forward_pre_hook(mask_hook(m), with_kwargs=True) for i in ls]
        if head is not None:
            hs.append(layers[HL].self_attn.o_proj.register_forward_pre_hook(head_hook(*head)))
        if add is not None:
            hs.append(layers[add[0]].register_forward_hook(add_hook(add[1])))
        if capture:
            def mk(i):
                def f(mod, inp, out):
                    cap[i] = out_t(out)[0, -1].float().cpu()
                return f
            hs += [layers[i].register_forward_hook(mk(i)) for i in range(NL)]
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([ids], device="cuda:0"), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    finally:
        for h in hs:
            h.remove()
    lp = torch.log_softmax(lg, -1)[TC]
    lo = float(lp - torch.log1p(-torch.exp(lp).clamp(max=1 - 1e-7)))
    return (lo, torch.stack([cap[i] for i in range(NL)])) if capture else lo


# checks on pair 0
p0 = P[0]; T0n = len(p0["fail"]); allL = range(NL)
clean0 = run(p0["fail"])
same0 = run(p0["fail"], knock=([], [], allL))  # the mask hook with a plain causal mask, nothing blocked
blind0 = run(p0["fail"], knock=([T0n - 1], list(range(T0n - 1)), allL))
print(f"check: clean {clean0:+.3f}, bool causal mask {same0:+.3f}, last token blind {blind0:+.3f}", flush=True)
assert abs(clean0 - same0) < 0.05, "custom mask path differs from the clean run"
assert abs(clean0 - blind0) > 1.0, "the mask had no effect"

res, R = [], {}
for k, p in enumerate(P):
    if time.time() - T0 > LIMIT:
        print("time guard hit in arm 1/2; stopping", flush=True); break
    F, S, T, pos = p["fail"], p["pass_"], len(p["fail"]), p["pos"]
    r = dict(key=p["key"], split=p["split"])
    r["fail"], hf = run(F, capture=True)
    r["pass_"], hp = run(S, capture=True)
    R[p["key"]] = (hf, hp)
    for nm, ids in (("F", F), ("P", S)):
        r[f"{nm}_mask0"] = run(ids, knock=([], [], allL))
        for sp in ("task", "goal", "control"):
            s = p[sp]
            r[f"{nm}_dec_{sp}"] = run(ids, knock=([T - 1], s, allL))
            r[f"{nm}_all_{sp}"] = run(ids, knock=(list(range(max(s) + 1, T)), s, allL))
        for b, ls in BANDS.items():
            r[f"{nm}_dec_goal_{b}"] = run(ids, knock=([T - 1], p["goal"], ls))
    after = list(range(pos, T))
    r["F_head0"] = [run(F, head=(after, h, 0.0)) for h in range(NH)]
    r["F_h21_last0"] = run(F, head=([T - 1], HH, 0.0))
    r["F_h21_x2"] = run(F, head=(after, HH, 2.0))
    r["P_h21_0"] = run(S, head=(after, HH, 0.0))
    res.append(r)
    if (k + 1) % 5 == 0:
        print(f"{k + 1}/{len(P)} pairs (arms 1-2), {round(time.time() - T0)} s, {mem()}", flush=True)
        json.dump(res, open("/kaggle/working/gs_knock.json", "w"))
json.dump(res, open("/kaggle/working/gs_knock.json", "w"))

# arm 3
keys = [r["key"] for r in res]
fam = lambda key: key.split("|")[0]
split = {r["key"]: r["split"] for r in res}
def unit_dirs(sel):
    d = torch.stack([R[x][1] - R[x][0] for x in sel]).mean(0)          # [layers, hidden]
    return d / d.norm(dim=-1, keepdim=True)
U = unit_dirs([x for x in keys if split[x] == "build"])
Ucod = unit_dirs([x for x in keys if split[x] == "build" and fam(x) == "coding"])
g = torch.Generator().manual_seed(20261108)
RND = torch.randn(3, NL, U.shape[1], generator=g); RND /= RND.norm(dim=-1, keepdim=True)
a3 = {}
for x in keys:
    if time.time() - T0 > LIMIT:
        print("time guard hit in arm 3; stopping", flush=True); break
    p = next(q for q in P if q["key"] == x); hf, hp = R[x]; e = {}
    if split[x] == "test":
        for L in DLAYERS:
            c = float((hp[L] - hf[L]) @ U[L])
            e[f"goal_L{L}"] = run(p["fail"], add=(L, c * U[L]))
            for j in range(3):
                e[f"rnd{j}_L{L}"] = run(p["fail"], add=(L, c * RND[j, L]))
            e[f"rev_L{L}"] = run(p["pass_"], add=(L, -c * U[L]))
            e[f"c_L{L}"] = c
    if fam(x) != "coding":
        for L in DLAYERS:
            c = float((hp[L] - hf[L]) @ Ucod[L])
            e[f"xfam_L{L}"] = run(p["fail"], add=(L, c * Ucod[L]))
    if e:
        a3[x] = e
        if len(a3) % 5 == 0:
            print(f"{len(a3)} pairs (arm 3), {round(time.time() - T0)} s", flush=True)
for r in res:
    r["arm3"] = a3.get(r["key"], {})
json.dump(res, open("/kaggle/working/gs_knock.json", "w"))
np.savez_compressed("/kaggle/working/resid.npz", keys=np.array(keys),
                    fail=np.stack([R[x][0].numpy() for x in keys]).astype(np.float16),
                    pass_=np.stack([R[x][1].numpy() for x in keys]).astype(np.float16),
                    u=U.numpy(), u_coding=Ucod.numpy())

# short summary (full analysis locally)
fr = lambda r, v: (v - r["fail"]) / (r["pass_"] - r["fail"])
m = lambda xs: f"{np.mean(xs):+.2f}"
print("\nclean log-odds of a tool call: FAIL", m([r["fail"] for r in res]), "PASS", m([r["pass_"] for r in res]))
for s in ("S1", "S3"):
    rs = [r for r in res if r["key"].endswith(s)]
    print(f"  {s}: FAIL {m([r['fail'] for r in rs])}  PASS {m([r['pass_'] for r in rs])}  (n {len(rs)})")
print("mask path vs clean, max |diff|:", f"{max(max(abs(r['F_mask0'] - r['fail']), abs(r['P_mask0'] - r['pass_'])) for r in res):.3f}")
print("arm 1, change in FAIL log-odds (knock - mask0); PASS in brackets:")
for c in ["dec_task", "dec_goal", "dec_control", "all_task", "all_goal", "all_control"] + [f"dec_goal_{b}" for b in BANDS]:
    print(f"  {c:16s} {m([r['F_' + c] - r['F_mask0'] for r in res])}  [{m([r['P_' + c] - r['P_mask0'] for r in res])}]")
hd = np.array([[v - r["fail"] for v in r["F_head0"]] for r in res]).mean(0)
print("arm 2, change in FAIL log-odds, zero head (layer index 17): H21", f"{hd[HH]:+.2f};",
      "rank", int((hd < hd[HH]).sum()) + 1, "of", NH, "from most negative; all heads:", " ".join(f"{v:+.2f}" for v in hd))
print("  H21 last token only", m([r["F_h21_last0"] - r["fail"] for r in res]), "| H21 x2", m([r["F_h21_x2"] - r["fail"] for r in res]),
      "| H21 zero on PASS", m([r["P_h21_0"] - r["pass_"] for r in res]))
t = [r for r in res if r["arm3"] and f"goal_L{DLAYERS[0]}" in r["arm3"]]
print(f"arm 3, fraction of the FAIL->PASS change reproduced by the goal-status component ({len(t)} test pairs):")
for L in DLAYERS:
    print(f"  L{L + 1}: goal {m([fr(r, r['arm3'][f'goal_L{L}']) for r in t])}  random "
          f"{m([fr(r, r['arm3'][f'rnd{j}_L{L}']) for r in t for j in range(3)])}  reverse(PASS->FAIL) "
          f"{m([(r['arm3'][f'rev_L{L}'] - r['pass_']) / (r['fail'] - r['pass_']) for r in t])}")
x = [r for r in res if r["arm3"] and f"xfam_L{DLAYERS[0]}" in r["arm3"]]
print(f"  cross-family (coding direction on {len(x)} regex/SQL pairs): " +
      " ".join(f"L{L + 1} {m([fr(r, r['arm3'][f'xfam_L{L}']) for r in x])}" for L in DLAYERS))
print("done", round(time.time() - T0), "s;", mem())
