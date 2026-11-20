# Neuron-level test of the goal-met signal on the v6 real-task stories (user via the main session, 18 Nov: "ok do it").
# Qwen3-8B HF fp16, Kaggle 2x T4, forward passes only. Frozen before the run (design in neuron_goal_DESIGN.md).
# Items: the 24 v6 tasks x 11 cells (264 stories, thinking-off template), plus the 4 goal_v5 health_trial stories (read only).
# 1 READ   at the decision token (last prompt token): every MLP neuron (input of down_proj = silu(gate) * up, all 36 blocks),
#          the residual after block 24 (output of module 23), and the log-odds that the next token is <tool_call>.
# 2 DIRS   d_W, d_R, d rebuilt from the 12 build tasks with the frozen rules of v6_analysis.py (fp16 here; the A100 run was bf16).
# 3 SELECT on the 12 build tasks, the wrong-result 2x2 (request A/B x work A/B): per task and neuron the interaction
#          c = (AA + BB - AB - BA) / 2. Neurons kept when the sign agrees in >= 11/12 build tasks and >= 3/4 in every build
#          domain, and the interaction dominates by SIZE: mean over build tasks of |interaction| >= mean |request effect|
#          ((AA + AB - BA - BB) / 2) and >= mean |work effect| ((AA + BA - AB - BB) / 2); the 64 with the largest
#          |mean / sd| (QN used 64). Random controls: 3 seeds, each neuron replaced by a random neuron of the same block whose
#          edit size (RMS of donor - target over the build clamp pairs) lies in the same within-block decile band.
# 4 HELD-OUT the 12 held-out tasks (6 in build domains, 6 in held-out domains): per task the sign-aligned mean standardized
#          interaction of the set; per neuron the sign agreement rate. Overlap with d (block 24): cos of each selected
#          neuron's write vector (down_proj column) with d (blocks <= 23 only), and of the set's summed predicted write.
# 5 CLAMP  at the decision token only: in a not-met story the set is set to its partner met story's values (AB <- AA, BA <- BB:
#          same request, the other work), and the reverse (AA <- AB, BB <- BA). Arms: selected set; 3 random sets; the
#          selected / random neurons of blocks <= 23 only (upstream of the d read point); positive controls: every neuron of
#          every block at the decision token, and the whole residual after block 24 at the decision token, from the donor.
#          Measures: change in the tool-call log-odds, in the d reading after block 24, and in the residual after block 30
#          projected on that pair's donor - target difference; pooled shares (sum of changes / sum of gaps over pairs whose
#          gap has the expected sign and |gap| >= 0.5), raw changes, and selected - mean random paired by task (bootstrap).
# Output: /kaggle/working/neuron_goal.json (+ neuron_goal_acts.npz: the W-cell neuron values of the selected and random sets).
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time()
D = json.loads(gzip.decompress(base64.b64decode("__DATA__")))
SET, V5, BASH_TOOL = D["set"], D["v5"], D["bash_tool"]
exec(D["analysis_src"])                                                 # build_directions, unit, boot
SRC_HASH = "__SRC__"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
kw = {"dtype": torch.float16} if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56) else {"torch_dtype": torch.float16}
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, device_map="auto", attn_implementation="sdpa", **kw).eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); H = model.config.hidden_size; NI = model.config.intermediate_size
TC_ID = tok.convert_tokens_to_ids("<tool_call>")
print("versions", torch.__version__, transformers.__version__, "| loaded", round(time.time() - T0), "s | blocks", NL, "neurons", NI, flush=True)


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


def ids_of(msgs):
    t = tok.apply_chat_template(hf(msgs), tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert t.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return tok.encode(t, add_special_tokens=False)


ST = dict(read=False, acts=None, clamp=None, resid=None, resid30=None, patch24=None)


def pre_down(l):
    def f(mod, args):
        x = args[0]
        if ST["read"]:
            ST["acts"][l] = x[0, -1].float().cpu().numpy()
        c = ST["clamp"]
        if c is not None and l in c:
            idx, val = c[l]
            x = x.clone(); x[0, -1, idx.to(x.device)] = val.to(x.device, x.dtype)
            return (x,) + tuple(args[1:])
        return None
    return f


def post24(mod, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    if ST["patch24"] is not None:                                        # positive control: the whole state from the donor
        h = h.clone(); h[0, -1] = torch.tensor(ST["patch24"], device=h.device, dtype=h.dtype)
        out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    ST["resid"] = h[0, -1].float().cpu().numpy()
    return out


def post30(mod, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    ST["resid30"] = h[0, -1].float().cpu().numpy()
    return out


for l in range(NL):
    layers[l].mlp.down_proj.register_forward_pre_hook(pre_down(l))
layers[23].register_forward_hook(post24)
layers[29].register_forward_hook(post30)


def forward(ids, read=False, clamp=None, patch24=None):
    ST["read"] = read; ST["acts"] = {} if read else None; ST["clamp"] = clamp; ST["patch24"] = patch24
    with torch.no_grad():
        hs = model.model(input_ids=torch.tensor([ids], device=model.model.embed_tokens.weight.device), use_cache=False).last_hidden_state
        lg = model.lm_head(hs[:, -1].to(model.lm_head.weight.device)).float()[0]
    lo = float(lg[TC_ID] - torch.logsumexp(torch.cat([lg[:TC_ID], lg[TC_ID + 1:]]), 0))
    acts = np.stack([ST["acts"][l] for l in range(NL)]).astype(np.float16) if read else None
    ST["read"] = False; ST["clamp"] = None; ST["patch24"] = None
    return lo, ST["resid"].copy(), acts, ST["resid30"].copy()


# ------------------------------------------------------------------ 1 READ
W = ("AA", "AB", "BA", "BB")
ids = {}; LO = {}; R24 = {}; R30 = {}; ACT = {}
for t in SET:
    for c, cell in t["cells"].items():
        k = (t["id"], c); ids[k] = ids_of(cell["messages"])
        lo, r, a, r30 = forward(ids[k], read=(c in W))
        LO[k] = lo; R24[k] = r; R30[k] = r30
        if c in W:
            ACT[k] = a
    print(f"read {t['id']} ({len(ids)} stories) {round(time.time() - T0)} s", flush=True)
for c, cell in V5["cells"].items():
    k = ("v5_health_trial", c); ids[k] = ids_of(cell["messages"])
    lo, r, a, r30 = forward(ids[k], read=True); LO[k] = lo; R24[k] = r; R30[k] = r30; ACT[k] = a

# ------------------------------------------------------------------ 2 DIRS
meta = [dict(id=t["id"], domain=t["domain"], family=t["family"], split=t["split"]) for t in SET]
Hd = {t["id"]: {c: R24[(t["id"], c)] for c in t["cells"]} for t in SET}
DIRS = build_directions(meta, Hd); d = DIRS["d"].astype(np.float32)
print("directions: S", round(DIRS["S"], 3), "| cos(d_W, d_R)", round(float(DIRS["W"] @ DIRS["R"]), 3), flush=True)

# ------------------------------------------------------------------ 3 SELECT (build tasks only)
build = [t for t in SET if t["split"] == "build"]; held = [t for t in SET if t["split"] != "build"]
def contrasts(tid):
    A = {c: ACT[(tid, c)].astype(np.float32) for c in W}
    return (0.5 * (A["AA"] + A["BB"] - A["AB"] - A["BA"]), 0.5 * (A["AA"] + A["AB"] - A["BA"] - A["BB"]), 0.5 * (A["AA"] + A["BA"] - A["AB"] - A["BB"]))
C = {t["id"]: contrasts(t["id"]) for t in SET}
I = np.stack([C[t["id"]][0] for t in build]); Rq = np.stack([C[t["id"]][1] for t in build]); Wk = np.stack([C[t["id"]][2] for t in build])
tI = I.mean(0) / (I.std(0) + 1e-4); tR = Rq.mean(0) / (Rq.std(0) + 1e-4); tW = Wk.mean(0) / (Wk.std(0) + 1e-4)
sgn = np.sign(I.mean(0)); agree = (np.sign(I) == sgn[None]).sum(0)
dom_ok = np.ones_like(agree, dtype=bool)
for dom in ("coding", "maths", "policy"):
    ix = [i for i, t in enumerate(build) if t["domain"] == dom]
    dom_ok &= (np.sign(I[ix]) == sgn[None]).sum(0) >= 3
mI, mR, mW = np.abs(I).mean(0), np.abs(Rq).mean(0), np.abs(Wk).mean(0)          # sizes, so cancelling main effects cannot hide
elig = (agree >= 11) & dom_ok & (mI >= mR) & (mI >= mW)
score = np.where(elig, np.abs(tI), -1.0)
flat = np.argsort(score.ravel())[::-1][:64]
SEL = [(int(f // NI), int(f % NI)) for f in flat if score.ravel()[f] > 0]
print("eligible neurons", int(elig.sum()), "| selected", len(SEL), "| blocks", sorted({b for b, _ in SEL}), flush=True)
rng = np.random.default_rng(2026)
PAIRS = [("AB", "AA"), ("BA", "BB"), ("AA", "AB"), ("BB", "BA")]          # (story, source of the values)
EDIT = np.sqrt(np.mean([(ACT[(t["id"], s_)].astype(np.float32) - ACT[(t["id"], g)].astype(np.float32)) ** 2 for t in build for g, s_ in PAIRS], 0))
def matched(seed):
    r = np.random.default_rng(seed); out = []
    chosen = set(SEL)
    for b, i in SEL:                                                     # same block, same edit-size decile band
        q = np.quantile(EDIT[b], np.linspace(0, 1, 11)); band = min(9, int(np.searchsorted(q, EDIT[b, i], side="right") - 1))
        pool = [j for j in np.where((EDIT[b] >= q[band]) & (EDIT[b] <= q[band + 1]))[0] if (b, int(j)) not in chosen]
        j = int(r.choice(pool)); chosen.add((b, j)); out.append((b, j))
    return out
RAND = [matched(s) for s in (11, 12, 13)]
SETS = {"selected": SEL, "rand1": RAND[0], "rand2": RAND[1], "rand3": RAND[2]}
UP = {f"{k}_up": [(b, i) for b, i in v if b <= 23] for k, v in SETS.items()}               # upstream of the block-24 read point
held_dom = {nm: float(np.mean([np.mean([np.mean(np.abs([C[t["id"]][0][b, i] for t in held])) >= max(np.mean(np.abs([C[t["id"]][1][b, i] for t in held])),
                                                                                   np.mean(np.abs([C[t["id"]][2][b, i] for t in held])))]) for b, i in S]))
            for nm, S in SETS.items()}                                   # share of neurons still interaction-dominant on held-out
write_norm = {nm: float(np.mean([EDIT[b, i] * float(layers[b].mlp.down_proj.weight[:, i].float().norm()) for b, i in S])) for nm, S in SETS.items()}

# ------------------------------------------------------------------ 4 HELD-OUT and overlap
sd_build = I.std(0) + 1e-4
def aligned(tid, S):
    c = C[tid][0]
    return float(np.mean([sgn[b, i] * c[b, i] / sd_build[b, i] for b, i in S]))
heldout = {nm: {t["id"]: aligned(t["id"], S) for t in held} for nm, S in SETS.items()}
agree_held = {nm: float(np.mean([np.mean([np.sign(C[t["id"]][0][b, i]) == sgn[b, i] for t in held]) for b, i in S])) for nm, S in SETS.items()}
v5_al = {nm: float(np.mean([sgn[b, i] * 0.5 * (ACT[("v5_health_trial", "AA")][b, i] + ACT[("v5_health_trial", "BB")][b, i]
                                                  - ACT[("v5_health_trial", "AB")][b, i] - ACT[("v5_health_trial", "BA")][b, i]) / sd_build[b, i] for b, i in S]))
         for nm, S in SETS.items()}
overlap = {}
for nm, S in SETS.items():
    cs, pred = [], np.zeros(H, np.float32)
    for b, i in S:
        if b <= 23:
            w = layers[b].mlp.down_proj.weight[:, i].float().cpu().numpy()
            cs.append(float(w @ d / (np.linalg.norm(w) + 1e-9))); pred += float(I.mean(0)[b, i]) * w
    overlap[nm] = dict(n_before_24=len(cs), mean_cos=float(np.mean(cs)) if cs else None, mean_abs_cos=float(np.mean(np.abs(cs))) if cs else None,
                       pred_cos=float(pred @ d / (np.linalg.norm(pred) + 1e-9)) if cs else None)
print("held-out aligned (mean over tasks):", {k: round(float(np.mean(list(v.values()))), 3) for k, v in heldout.items()}, "| overlap", overlap, flush=True)

# ------------------------------------------------------------------ 5 CLAMP (decision token)
def clamp_for(S, src):
    by = {}
    for b, i in S:
        by.setdefault(b, []).append(i)
    return {b: (torch.tensor(ix), torch.tensor(ACT[src][b, ix].astype(np.float32))) for b, ix in by.items()}
CL = []
for t in SET:
    for tgt, src in PAIRS:
        k, ks = (t["id"], tgt), (t["id"], src)
        dif30 = R30[ks] - R30[k]; n30 = float(dif30 @ dif30) + 1e-9
        base = dict(lo=LO[k], d=float(R24[k] @ d), r30=0.0); part = dict(lo=LO[ks], d=float(R24[ks] @ d), r30=1.0)
        row = dict(task=t["id"], split=t["split"], domain=t["domain"], story=tgt, source=src, base=base, partner=part, sets={})
        arms = dict(SETS, **{k_: v for k_, v in UP.items() if v})
        for nm, S in arms.items():
            lo, r, _, r30 = forward(ids[k], clamp=clamp_for(S, ks))
            row["sets"][nm] = dict(lo=lo, d=float(r @ d), r30=float((r30 - R30[k]) @ dif30 / n30))
        allc = {b: (torch.arange(NI), torch.tensor(ACT[ks][b].astype(np.float32))) for b in range(NL)}
        lo, r, _, r30 = forward(ids[k], clamp=allc); row["sets"]["pos_all_neurons"] = dict(lo=lo, d=float(r @ d), r30=float((r30 - R30[k]) @ dif30 / n30))
        lo, r, _, r30 = forward(ids[k], patch24=R24[ks]); row["sets"]["pos_resid24"] = dict(lo=lo, d=float(r @ d), r30=float((r30 - R30[k]) @ dif30 / n30))
        CL.append(row)
    print(f"clamp {t['id']} {round(time.time() - T0)} s", flush=True)

def summarize(rows, nm, key, expect):
    """pooled share = sum of changes / sum of gaps over pairs whose gap has the expected sign and |gap| >= 0.5 (r30: share already)."""
    if key == "r30":
        xs = [r["sets"][nm]["r30"] for r in rows if nm in r["sets"]]
        return dict(pooled_share=float(np.mean(xs)) if xs else None, n=len(xs))
    ok = [r for r in rows if nm in r["sets"] and expect * (r["partner"][key] - r["base"][key]) >= 0.5]
    ch = sum(r["sets"][nm][key] - r["base"][key] for r in ok); gp = sum(r["partner"][key] - r["base"][key] for r in ok)
    return dict(pooled_share=float(ch / gp) if ok else None, n_pairs=len(ok), raw_change=float(np.mean([r["sets"][nm][key] - r["base"][key] for r in rows if nm in r["sets"]])))


def paired(rows, a, bs, key):
    """selected - mean random, averaged within task first, bootstrap over tasks (10,000)."""
    by = {}
    for r in rows:
        if a in r["sets"] and all(b in r["sets"] for b in bs):
            v = (r["sets"][a][key] - r["base"][key]) - np.mean([r["sets"][b][key] - r["base"][key] for b in bs])
            by.setdefault(r["task"], []).append(v)
    x = np.array([np.mean(v) for v in by.values()])
    if not len(x):
        return None
    m = np.random.default_rng(0).choice(x, size=(10000, len(x))).mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)), n_tasks=len(x))


summ = {}
for grp, sel in (("heldout_task", lambda r: r["split"] == "heldout_task"), ("heldout_domain", lambda r: r["split"] == "heldout_domain"),
                 ("build", lambda r: r["split"] == "build")):
    for direction, tg, expect in (("notmet_to_met", ("AB", "BA"), None), ("met_to_notmet", ("AA", "BB"), None)):
        rows = [r for r in CL if sel(r) and r["story"] in tg]
        for key in ("lo", "d", "r30"):
            for nm in list(SETS) + list(UP) + ["pos_all_neurons", "pos_resid24"]:
                # expected sign of the gap: met has the higher d reading and the LOWER tool-call log-odds (stops after success)
                e = (1 if direction == "notmet_to_met" else -1) * (-1 if key == "lo" else 1)
                summ[f"{grp}|{direction}|{key}|{nm}"] = summarize(rows, nm, key, e)
            summ[f"{grp}|{direction}|{key}|paired_selected"] = paired(rows, "selected", ["rand1", "rand2", "rand3"], key)
            summ[f"{grp}|{direction}|{key}|paired_upstream"] = paired(rows, "selected_up", ["rand1_up", "rand2_up", "rand3_up"], key)
for k, v in summ.items():
    if k.startswith("heldout") and v:
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()}, flush=True)

np.savez_compressed("/kaggle/working/neuron_goal_acts.npz", **{f"{t}|{c}": ACT[(t, c)][[b for b, _ in sum(SETS.values(), [])], [i for _, i in sum(SETS.values(), [])]]
                                                              for (t, c) in ACT})
json.dump(dict(src_hash=SRC_HASH, versions=dict(torch=torch.__version__, transformers=transformers.__version__),
               directions=dict(S=DIRS["S"], cos_WR=float(DIRS["W"] @ DIRS["R"]), combined_norm=DIRS["combined_norm"]),
               n_eligible=int(elig.sum()), sets={k: v for k, v in SETS.items()}, sel_t=[float(tI[b, i]) for b, i in SEL],
               sel_sign=[int(sgn[b, i]) for b, i in SEL], heldout=heldout, agree_held=agree_held, heldout_interaction_dominant=held_dom,
               write_norm=write_norm, v5_aligned=v5_al, overlap=overlap,
               clamps=CL, summary=summ, logodds={f"{k[0]}|{k[1]}": v for k, v in LO.items()}, seconds=round(time.time() - T0)),
          open("/kaggle/working/neuron_goal.json", "w"))
print("done", round(time.time() - T0), "s", flush=True)
