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
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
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
