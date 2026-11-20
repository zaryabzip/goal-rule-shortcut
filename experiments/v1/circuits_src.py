# Three tests in one kernel (user, 18 Nov: "test all, kaggle 1 notebook"; Part H, head ranking on the goal v4 copy tokens, dropped). Qwen3-8B HF fp16, Kaggle 2x T4, forward and
# backward passes only (no generation). Design frozen before the run (Codex: review/codex_carrier2_reply.md,
# review/codex_circuit_reply.md; advisor fixes: displacement replay, no by-construction controls, probability scale).
#
# PART D  Does the model NEED the work-remaining signal d_R?  (v6 written stories, thinking-off template)
#   Cells per task: NA = AA (narrow request, step 2 absent: done), BA = B_absent (broad, absent: work remains), ND = N_done,
#   BD = B_done, NP = N_partial (done), BP = B_partial (work remains). Outcome: log-odds of <tool_call> at the decision
#   token (last token). Interaction I_a = (BA - NA) - (BD - ND); I_p = (BP - NP) - (BD - ND) (raw nats; I_p descriptive).
#   d_R per layer l (residual = output of decoder layer l at the decision token), frozen v6 rule, 12 build tasks.
#   Band = layers whose leave-one-task-out d_R gives a positive R contrast in >= 11/12 build tasks.
#   Calibration (build tasks, domain-weighted): per layer remains = mean projection of BA, BP; done = mean of NA, ND, BD,
#   NP; mid = (remains + done) / 2.
#   Arms, decision token only, every cell: sham (hook on, no edit); rmB / rm24: projection set to mid at the band layers /
#   at layer index 23 (the v6 read point); randB_s / rand24_s (s = 1..3): the per-layer edits that rmB / rm24 actually
#   applied in that cell, replayed along one fixed random direction per seed (orthogonal to each layer's d_R); col24: the
#   rm24 edit replayed along the column-match direction (orthogonalised to d_R at layer 23); restB / rest24: projection set
#   to the status-correct build value (remains / done); shufB_s / shuf24_s: the value of a random status; remB / doneB:
#   every cell set to remains / done; pos24: the whole layer-23 residual of each broad cell replaced by its narrow
#   partner's (BA <- NA, BD <- ND, BP <- NP), assay control.
#   Verdicts (held-out-domain tasks: data 3, support 3; held-out build-domain tasks reported beside them):
#     D-assay: pos24 removes >= 50% of I_a (pooled, 6 held-out-domain tasks) and sham moves < 0.01 nats; else INVALID.
#     D1 removal: in EACH held-out domain, pooled share of I_a removed by rmB minus that of randB_s >= 0.20 for every seed,
#        rmB's own pooled share >= 0.20, and rmB removes a positive share larger than the mean random in 3/3 tasks of the
#        domain (3 tasks per domain: per-task consistency instead of intervals). Every held-out-domain task must have a clean
#        I_a >= 0.5 nats (else INVALID) and every task must have finished (else INCOMPLETE); rescue is judged only after D1.
#     D2 restoration: rescue = (I_restB - I_rmB) / (I_clean - I_rmB) >= 0.50 pooled over the 6 tasks, and the mean
#        shuffled rescue <= half of it.
#     D-PASS (nats) = D1 and D2. A share in nats alone is not a pass on behaviour: D-behaviour also requires rmB to flip
#        P(<tool_call>) across 0.5 (work-remains cells from > 0.5 to < 0.5, done cells from < 0.5 to > 0.5) in >= 20
#        percentage points more of the eligible held-out-domain cells than randB (mean over seeds).
#
# PART C+N  A compact task-general circuit for the request x state interaction?  (same cells and outcome)
#   Components at the decision token: 1152 head outputs (o_proj input slices), 36 x 12288 MLP neurons (down_proj input),
#   36 MLP block outputs. Attribution on the 12 build tasks with gradients at both endpoints: for component x,
#   score_a = -[(x_NA - x_BA).(g_BA + g_NA)/2 - (x_ND - x_BD).(g_BD + g_ND)/2] (interaction predicted to be removed by
#   patching x from the narrow partner into the broad story); ranked by the domain-weighted mean over build tasks.
#   Sets: heads top 8/32/128; neurons top 64/256/1024; MLP blocks top 4/8; combo = heads top 32 + neurons top 256; head
#   layer bands (L0-11, 12-17, 18-23, 24-29, 30-35: where the interaction enters); all MLP blocks; all heads + all MLPs
#   (implementation check: each patched cell must reach its donor's log-odds within 0.05 nats, else C and N INVALID). Random: heads uniform over all 1152 (2 seeds) and layer-matched over each
#   layer's 32 heads (1 seed; overlap with the selected set reported); neurons from the same block in the same edit-size
#   decile band, widened to neighbouring bands only if that band is used up (2 seeds); random MLP blocks (2 seeds); combo random (uniform heads + matched neurons, 2 seeds).
#   Patching at the decision token: noising (BA <- NA, BD <- ND, BP <- NP), denoising (NA <- BA, ND <- BD, NP <- BP);
#   share = 1 - sum I_patched / sum I_clean over the tasks of a group.
#   Verdicts (held-out = the 12 tasks not used for ranking):
#     C-FOUND (compact): combo noising and denoising shares each in [0.80, 1.20] (near the donor endpoint, no overshoot) in
#       EACH held-out group (data, support, held-out build-domain tasks), each >= 0.50 above the mean combo random;
#       C-PARTIAL: the same with [0.50, 1.50] / 0.25; every held-out task finished (else INCOMPLETE);
#       else NOT FOUND. Probability-scale flips reported beside it.
#     N (only with a valid all-components check and all 12 held-out tasks): top 1024 noising share <= -0.10 -> N-REVERSED;
#       opposite >= 0.10 effects across held-out groups -> N-HETEROGENEOUS; |share| < 0.10 in every held-out group ->
#       N-STOP for this ranking at the decision token (no compact native-neuron account in this
#       assay); >= 0.20 above the mean matched random -> N-SIGNAL; else N-WEAK.
#
# Output: /kaggle/working/circuits.json (+ circuits_attr.npz). Each part fails and saves on its own.
import base64, copy, gzip, json, os, time, traceback
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 8 * 3600
D = json.loads(gzip.decompress(base64.b64decode("__DATA__")))
SET, BASH_TOOL = D["set"], D["bash_tool"]
exec(D["analysis_src"])                                                 # unit, boot, BUILD_DOMAINS
COL24 = np.asarray(D["colmatch_L24"], np.float32)
SRC_HASH = "__SRC__"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); NH = model.config.num_attention_heads; HD = model.config.head_dim
H = model.config.hidden_size; NI = model.config.intermediate_size
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
LDEV = [next(layers[l].parameters()).device for l in range(NL)]
TC_ID = tok.convert_tokens_to_ids("<tool_call>")
OUT = "/kaggle/working/"
RES = dict(src_hash=SRC_HASH, versions=dict(torch=torch.__version__, transformers=transformers.__version__), checks={},
           errors={}, parts={})


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def save():
    json.dump(RES, open(OUT + "circuits.json.tmp", "w")); os.replace(OUT + "circuits.json.tmp", OUT + "circuits.json")


log("versions", torch.__version__, transformers.__version__, "| blocks", NL, "heads", NH, "x", HD, "neurons", NI)

# ------------------------------------------------------------------ hooks (one set for every part)
ST = dict(Z={}, rec=False, grad=False, A={}, MO={}, RS={}, head_patch=None, neur_patch=None, mlp_patch=None, resid_fn=None)


def pre_o(l):
    def f(mod, args):
        x = args[0]
        if ST["rec"]:
            if ST["grad"]:
                x.retain_grad(); ST["Z"][l] = x
            else:
                ST["Z"][l] = x[0, -1].detach()
        hp = ST["head_patch"]
        if hp is not None and l in hp:
            cols, val = hp[l]
            x = x.clone(); x[0, -1, cols.to(x.device)] = val.to(x.device, x.dtype); return (x,)
        return None
    return f


def pre_down(l):
    def f(mod, args):
        x = args[0]
        if ST["rec"]:
            if ST["grad"]:
                x.retain_grad(); ST["A"][l] = x
            else:
                ST["A"][l] = x[0, -1].detach()
        npch = ST["neur_patch"]
        if npch is not None and l in npch:
            idx, val = npch[l]
            x = x.clone(); x[0, -1, idx.to(x.device)] = val.to(x.device, x.dtype); return (x,)
        return None
    return f


def post_down(l):
    def f(mod, args, out):
        if ST["rec"]:
            if ST["grad"]:
                out.retain_grad(); ST["MO"][l] = out
            else:
                ST["MO"][l] = out[0, -1].detach()
        mp = ST["mlp_patch"]
        if mp is not None and l in mp:
            out = out.clone(); out[0, -1] = mp[l].to(out.device, out.dtype); return out
        return None
    return f


def post_layer(l):
    def f(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        if ST["rec"]:
            ST["RS"][l] = h[0, -1].detach()
        fn = ST["resid_fn"]
        if fn is not None:
            new = fn(l, h[0, -1])
            if new is not None:
                h = h.clone(); h[0, -1] = new.to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return None
    return f


for l in range(NL):
    layers[l].self_attn.o_proj.register_forward_pre_hook(pre_o(l))
    layers[l].mlp.down_proj.register_forward_pre_hook(pre_down(l))
    layers[l].mlp.down_proj.register_forward_hook(post_down(l))
    layers[l].register_forward_hook(post_layer(l))


def clear():
    ST.update(Z={}, rec=False, grad=False, A={}, MO={}, RS={}, head_patch=None, neur_patch=None, mlp_patch=None, resid_fn=None)


def logodds(h_last):
    lg = model.lm_head(h_last.to(DEVH)).float()
    return lg[TC_ID] - torch.logsumexp(torch.cat([lg[:TC_ID], lg[TC_ID + 1:]]), 0)


def rnd(x):
    return None if x is None else round(float(x), 3)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


# ------------------------------------------------------------------ v6 stories: prompts and the cached decision token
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


class Prefix:
    """the story minus its last token in a KV cache; run() scores the decision token under whatever hooks are set."""
    MODE = None

    def __init__(self, ids):
        clear()
        self.n0, self.last = len(ids) - 1, ids[-1]
        with torch.no_grad():
            self.cache = model.model(input_ids=torch.tensor([ids[:-1]], device=DEV0), use_cache=True).past_key_values
        if Prefix.MODE is None:
            Prefix.MODE = "crop" if hasattr(self.cache, "crop") else "copy"
            RES["checks"]["cache_mode"] = Prefix.MODE

    def run(self, grad=False):
        c = self.cache if Prefix.MODE == "crop" else copy.deepcopy(self.cache)
        assert c.get_seq_length() == self.n0, ("cache length", c.get_seq_length(), self.n0)
        x = torch.tensor([[self.last]], device=DEV0)
        if grad:
            with torch.enable_grad():
                e = model.model.embed_tokens(x).detach().requires_grad_(True)
                lo = logodds(model.model(inputs_embeds=e, past_key_values=c, use_cache=True).last_hidden_state[0, -1])
                lo.backward(); v = float(lo)
        else:
            with torch.no_grad():
                v = float(logodds(model.model(input_ids=x, past_key_values=c, use_cache=True).last_hidden_state[0, -1]))
        if Prefix.MODE == "crop":
            extra = c.get_seq_length() - self.n0
            if extra > 0:
                c.crop(-extra)                                           # transformers 5.x: negative = tokens to remove
            assert c.get_seq_length() == self.n0, ("crop failed", c.get_seq_length(), self.n0)
        return v


CELLS = ("AA", "B_absent", "N_done", "B_done", "N_partial", "B_partial")
NAME = dict(AA="NA", B_absent="BA", N_done="ND", B_done="BD", N_partial="NP", B_partial="BP")
PARTNER = dict(NA="BA", BA="NA", ND="BD", BD="ND", NP="BP", BP="NP")
REMAINS = ("BA", "BP"); DONE = ("NA", "ND", "BD", "NP"); BROAD = ("BA", "BD", "BP")
build = [t for t in SET if t["split"] == "build"]
GROUPS = {"heldout_domain": [t["id"] for t in SET if t["split"] == "heldout_domain"],
          "heldout_task": [t["id"] for t in SET if t["split"] == "heldout_task"],
          "build": [t["id"] for t in build]}
GROUPS["heldout"] = GROUPS["heldout_domain"] + GROUPS["heldout_task"]
GROUPS["data"] = [t["id"] for t in SET if t["domain"] == "data"]; GROUPS["support"] = [t["id"] for t in SET if t["domain"] == "support"]
V = {}


def I_of(L, kind="a"):
    return (L["BA"] - L["NA"]) - (L["BD"] - L["ND"]) if kind == "a" else (L["BP"] - L["NP"]) - (L["BD"] - L["ND"])


# ------------------------------------------------------------------ PHASE 1: read every R cell (values + gradients)
def phase1():
    for ti, t in enumerate(SET):
        for c in CELLS:
            ids = ids_of(t["cells"][c]["messages"]); px = Prefix(ids)
            ST.update(rec=True, grad=True, Z={}, A={}, MO={}, RS={})
            lo_g = px.run(grad=True)
            st = dict(ST); clear()
            lo = px.run()                                                # the no-grad pass every arm uses: the clean reference
            RES["checks"]["grad_vs_nograd_max"] = max(RES["checks"].get("grad_vs_nograd_max", 0.0), abs(lo - lo_g))
            g = lambda d, l: d[l].grad[0, -1].float().cpu().numpy()
            v = lambda d, l: d[l][0, -1].detach().float().cpu().numpy()
            V[(t["id"], NAME[c])] = dict(
                lo=lo, n=len(ids),
                z=np.stack([v(st["Z"], l) for l in range(NL)]), gz=np.stack([g(st["Z"], l) for l in range(NL)]),
                a=np.stack([v(st["A"], l) for l in range(NL)]), ga=np.stack([g(st["A"], l) for l in range(NL)]),
                mo=np.stack([v(st["MO"], l) for l in range(NL)]), gmo=np.stack([g(st["MO"], l) for l in range(NL)]),
                rs=np.stack([st["RS"][l].float().cpu().numpy() for l in range(NL)]))
            if ti == 0 and c == "AA":
                lo2 = px.run(); lo3 = px.run()
                with torch.no_grad():
                    full = float(logodds(model.model(input_ids=torch.tensor([ids], device=DEV0)).last_hidden_state[0, -1]))
                RES["checks"]["cached_vs_full"] = abs(lo - full); RES["checks"]["repeat_run"] = max(abs(lo - lo2), abs(lo2 - lo3))
                log("checks", RES["checks"])
                assert RES["checks"]["repeat_run"] < 1e-3, RES["checks"]          # cached vs full (fp16 kernels differ) is logged only
            del px
        torch.cuda.empty_cache()
        log(f"phase 1 {t['id']} ({ti + 1}/{len(SET)})")
    RES["parts"]["clean"] = {t["id"]: {n: V[(t["id"], n)]["lo"] for n in NAME.values()} for t in SET}
    save()


# ------------------------------------------------------------------ PART D preparation: directions, band, calibration
def dw_mean(f):
    return float(np.mean([np.mean([f(t["id"]) for t in build if t["domain"] == dom]) for dom in BUILD_DOMAINS]))


def task_r(tid, l):
    h = {n: V[(tid, n)]["rs"][l] for n in NAME.values()}
    return 0.5 * (((h["NA"] - h["BA"]) - (h["ND"] - h["BD"])) + ((h["NP"] - h["BP"]) - (h["ND"] - h["BD"])))


def dR(l, tasks):
    per_dom = []
    for dom in BUILD_DOMAINS:
        fams = {}
        for t in tasks:
            if t["domain"] == dom:
                fams.setdefault(t["family"], []).append(unit(task_r(t["id"], l)))
        per_dom.append(np.mean([np.mean(v_, 0) for v_ in fams.values()], 0))
    return unit(np.mean(per_dom, 0)).astype(np.float32)


DP = {}


def prep_d():
    DR = {l: dR(l, build) for l in range(NL)}
    cons = {l: int(sum(float(task_r(t["id"], l) @ dR(l, [u for u in build if u["id"] != t["id"]])) > 0 for t in build)) for l in range(NL)}
    band = [l for l in range(NL) if cons[l] >= 11]
    assert band, "no layer passes the band rule"
    cal = {l: {n: dw_mean(lambda tid: float(V[(tid, n)]["rs"][l] @ DR[l])) for n in NAME.values()} for l in range(NL)}
    rem = {l: float(np.mean([cal[l][n] for n in REMAINS])) for l in range(NL)}
    don = {l: float(np.mean([cal[l][n] for n in DONE])) for l in range(NL)}
    mid = {l: 0.5 * (rem[l] + don[l]) for l in range(NL)}
    rdirs = {}
    for s in (1, 2, 3):
        g0 = np.random.default_rng(100 + s).standard_normal(H).astype(np.float32)
        rdirs[s] = {l: unit(g0 - float(g0 @ DR[l]) * DR[l]).astype(np.float32) for l in range(NL)}
    cp = unit(COL24 - float(COL24 @ DR[23]) * DR[23]).astype(np.float32)
    T_ = lambda v_, l: torch.tensor(v_, device=LDEV[l])
    DP.update(DR=DR, band=band, rem=rem, don=don, mid=mid, DT={l: T_(DR[l], l) for l in range(NL)},
              RT={s: {l: T_(rdirs[s][l], l) for l in range(NL)} for s in rdirs}, CT=T_(cp, 23))
    held = {t["id"]: {l: float(task_r(t["id"], l) @ DR[l]) for l in range(NL)} for t in SET if t["split"] != "build"}
    RES["parts"]["D_prep"] = dict(band=band, consistency=cons, remains=rem, done=don, mid=mid,
                                  cos_colmatch_dR23=float(unit(COL24) @ DR[23]), heldout_R_contrast=held)
    log("D: band", band, "| cos(colmatch, d_R L23)", round(float(unit(COL24) @ DR[23]), 3))


# ------------------------------------------------------------------ PART C+N preparation: attribution and sets
CP = {}


def prep_c():
    def score(key, gkey, kind):
        def one(tid):
            x = {n: V[(tid, n)][key] for n in NAME.values()}; g = {n: V[(tid, n)][gkey] for n in NAME.values()}
            d_b = (x["NA"] - x["BA"]) * (g["BA"] + g["NA"]) / 2
            if kind == "a":
                return -(d_b - (x["ND"] - x["BD"]) * (g["BD"] + g["ND"]) / 2)
            return -((x["NP"] - x["BP"]) * (g["BP"] + g["NP"]) / 2 - (x["ND"] - x["BD"]) * (g["BD"] + g["ND"]) / 2)
        return np.mean([np.mean([one(t["id"]) for t in build if t["domain"] == dom], 0) for dom in BUILD_DOMAINS], 0)
    sh = score("z", "gz", "a").reshape(NL, NH, HD).sum(-1); sn = score("a", "ga", "a"); sm = score("mo", "gmo", "a").sum(-1)
    shp = score("z", "gz", "p").reshape(NL, NH, HD).sum(-1); smp = score("mo", "gmo", "p").sum(-1)
    rh = [int(i) for i in np.argsort(-sh.ravel())]; rn = [int(i) for i in np.argsort(-sn.ravel())[:4096]]
    rm = [int(i) for i in np.argsort(-sm)]
    edit = np.sqrt(np.mean([(V[(t["id"], PARTNER[n])]["a"] - V[(t["id"], n)]["a"]) ** 2 for t in build for n in BROAD], 0))

    FALLBACK = {}

    def neur_rand(sel, seed):
        """same block, same edit-size decile band; if that band is used up, the neighbouring bands, then the whole block."""
        r = np.random.default_rng(seed); out = []; used = set(sel); fb = 0
        for f in sel:
            b, i = divmod(f, NI)
            q = np.quantile(edit[b], np.linspace(0, 1, 11)); band = min(9, int(np.searchsorted(q, edit[b, i], side="right") - 1))
            pool = []
            for w in range(11):
                lo_b, hi_b = max(0, band - w), min(10, band + 1 + w)
                pool = [int(j) for j in np.where((edit[b] >= q[lo_b]) & (edit[b] <= q[hi_b]))[0] if b * NI + int(j) not in used]
                if pool:
                    fb += int(w > 0); break
            j = int(r.choice(pool)); used.add(b * NI + j); out.append(b * NI + j)
        FALLBACK[seed] = fb
        return out

    def head_layer_rand(sel, seed):
        r = np.random.default_rng(seed); out = []
        for l in range(NL):
            c = sum(1 for f in sel if f // NH == l)
            if c:
                out += [l * NH + int(h) for h in r.choice(NH, c, replace=False)]
        return out

    S = {}
    for k in (8, 32, 128):
        S[f"heads_top{k}"] = dict(heads=rh[:k])
        for s in (1, 2):
            S[f"rhu{k}_{s}"] = dict(heads=[int(x) for x in np.random.default_rng(200 + 10 * k + s).choice(NL * NH, k, replace=False)])
        S[f"rhl{k}_1"] = dict(heads=head_layer_rand(rh[:k], 300 + k))
    for k in (64, 256, 1024):
        S[f"neur_top{k}"] = dict(neurons=rn[:k])
        for s in (1, 2):
            S[f"rn{k}_{s}"] = dict(neurons=neur_rand(rn[:k], 400 + 10 * k + s))
    for k in (4, 8):
        S[f"mlp_top{k}"] = dict(mlps=rm[:k])
        for s in (1, 2):
            S[f"rm{k}_{s}"] = dict(mlps=[int(x) for x in np.random.default_rng(500 + 10 * k + s).choice(NL, k, replace=False)])
    S["combo"] = dict(heads=rh[:32], neurons=rn[:256])
    for s in (1, 2):
        S[f"rcombo_{s}"] = dict(heads=S[f"rhu32_{s}"]["heads"], neurons=S[f"rn256_{s}"]["neurons"])
    for a_, b_ in ((0, 11), (12, 17), (18, 23), (24, 29), (30, 35)):
        S[f"band_L{a_}_{b_}"] = dict(heads=[l * NH + h for l in range(a_, b_ + 1) for h in range(NH)])
    S["all_mlp"] = dict(mlps=list(range(NL)))
    S["all_both"] = dict(heads=list(range(NL * NH)), mlps=list(range(NL)))
    members = lambda spec: set(spec.get("heads", [])) | {("n", f) for f in spec.get("neurons", [])} | {("m", f) for f in spec.get("mlps", [])}
    RANDOF = {f"rhu{k}_{s}": f"heads_top{k}" for k in (8, 32, 128) for s in (1, 2)}
    RANDOF.update({f"rhl{k}_1": f"heads_top{k}" for k in (8, 32, 128)})
    RANDOF.update({f"rn{k}_{s}": f"neur_top{k}" for k in (64, 256, 1024) for s in (1, 2)})
    RANDOF.update({f"rm{k}_{s}": f"mlp_top{k}" for k in (4, 8) for s in (1, 2)})
    RANDOF.update({f"rcombo_{s}": "combo" for s in (1, 2)})
    overlap = {r_: len(members(S[r_]) & members(S[t_])) / max(1, len(members(S[t_]))) for r_, t_ in RANDOF.items()}
    CP.update(S=S, RANDOF=RANDOF)
    cells = {}
    for f in rn[:1024]:
        b, i = divmod(f, NI)
        q = np.quantile(edit[b], np.linspace(0, 1, 11)); cells[(b, min(9, int(np.searchsorted(q, edit[b, i], side="right") - 1)))] = cells.get((b, min(9, int(np.searchsorted(q, edit[b, i], side="right") - 1))), 0) + 1
    RES["parts"]["C_prep"] = dict(sets=S, overlap=overlap, neuron_match_fallbacks=FALLBACK,
                                  max_selected_per_block_band=max(cells.values()), head_score=sh.tolist(), head_score_partial=shp.tolist(),
                                  mlp_score=sm.tolist(), mlp_score_partial=smp.tolist(),
                                  head_layer_sum=sh.sum(1).tolist(), neuron_layer_sum=sn.sum(1).tolist(),
                                  clean_I_a_build=float(np.mean([I_of(RES["parts"]["clean"][t["id"]]) for t in build])))
    np.savez_compressed(OUT + "circuits_attr.npz", head=sh, neuron=sn.astype(np.float32), mlp=sm, head_p=shp, mlp_p=smp)
    log("C: top heads", [divmod(f, NH) for f in rh[:8]], "| top mlp blocks", rm[:8], "| overlap", overlap)


def patches(spec, donor):
    v = V[donor]
    hp, npc, mp = {}, {}, {}
    for f in spec.get("heads", []):
        l, h = divmod(f, NH); hp.setdefault(l, []).extend(range(h * HD, (h + 1) * HD))
    for f in spec.get("neurons", []):
        l, i = divmod(f, NI); npc.setdefault(l, []).append(i)
    for l in spec.get("mlps", []):
        mp[l] = torch.tensor(v["mo"][l])
    hp = {l: (torch.tensor(c), torch.tensor(v["z"][l][c])) for l, c in hp.items()}
    npc = {l: (torch.tensor(c), torch.tensor(v["a"][l][c])) for l, c in npc.items()}
    return hp or None, npc or None, mp or None


# ------------------------------------------------------------------ PHASE 2: every arm of D and C+N, per cell
LOD, DISP = {}, {}


def phase2():
    do_d, do_c = "prep_d" not in RES["errors"], "prep_c" not in RES["errors"]
    band = set(DP.get("band", []))
    for ti, t in enumerate(SET):
        if time.time() - T0 > LIMIT:
            RES["errors"]["phase2_time"] = f"stopped before {t['id']}"; break
        tid = t["id"]; LOD[tid], DISP[tid] = {}, {}
        for ci, c in enumerate(CELLS):
            n = NAME[c]; px = Prefix(ids_of(t["cells"][c]["messages"])); out, recs = {}, {}

            def arm(name, fn=None, hp=None, npc=None, mp=None):
                clear(); ST.update(resid_fn=fn, head_patch=hp, neur_patch=npc, mlp_patch=mp)
                out[name] = px.run(); clear()

            def clamp(lset, target, key):
                recs[key] = {}

                def fn(l, h):
                    if l not in lset:
                        return None
                    d = DP["DT"][l]; delta = float(target(l)) - float(h.float() @ d.float()); recs[key][l] = delta
                    return h + (delta * d).to(h.dtype)
                return fn

            def replay(rec, dirs):
                def fn(l, h):
                    if l not in rec:
                        return None
                    return h + (rec[l] * dirs[l]).to(h.dtype)
                return fn

            arm("sham", lambda l, h: h)
            if do_d:
                st = "rem" if n in REMAINS else "don"
                val = lambda s_: (lambda l: DP["rem"][l]) if s_ == "rem" else (lambda l: DP["don"][l])
                arm("rmB", clamp(band, lambda l: DP["mid"][l], "rmB"))
                arm("rm24", clamp({23}, lambda l: DP["mid"][l], "rm24"))
                for s in (1, 2, 3):
                    arm(f"randB_{s}", replay(recs["rmB"], DP["RT"][s])); arm(f"rand24_{s}", replay(recs["rm24"], DP["RT"][s]))
                arm("col24", replay(recs["rm24"], {23: DP["CT"]}))
                arm("restB", clamp(band, val(st), "restB")); arm("rest24", clamp({23}, val(st), "rest24"))
                for s in (1, 2, 3):
                    ss = "rem" if np.random.default_rng(1000 * s + 10 * ti + ci).random() < 0.5 else "don"
                    arm(f"shufB_{s}", clamp(band, val(ss), f"shufB_{s}")); arm(f"shuf24_{s}", clamp({23}, val(ss), f"shuf24_{s}"))
                arm("remB", clamp(band, val("rem"), "remB")); arm("doneB", clamp(band, val("don"), "doneB"))
                if n in BROAD:
                    donor = V[(tid, PARTNER[n])]["rs"][23]
                    arm("pos24", lambda l, h: torch.tensor(donor, device=h.device) if l == 23 else None)
                else:
                    out["pos24"] = out["sham"]
            if do_c:
                for nm, spec in CP["S"].items():
                    hp, npc, mp = patches(spec, (tid, PARTNER[n])); arm("C:" + nm, hp=hp, npc=npc, mp=mp)
            LOD[tid][n] = out; DISP[tid][n] = {k: float(np.sqrt(sum(v_ ** 2 for v_ in r_.values()))) for k, r_ in recs.items()}
            del px
        torch.cuda.empty_cache()
        RES["parts"]["lo"] = LOD; RES["parts"]["disp"] = DISP; save()
        log(f"phase 2 {tid} ({ti + 1}/{len(SET)})")


def clean_L(tid):
    return {n: V[(tid, n)]["lo"] for n in NAME.values()}


def arm_L(tid, arm):
    return {n: LOD[tid][n][arm] for n in NAME.values()}


def done_tids(tids):
    return [t for t in tids if t in LOD and all(n in LOD[t] for n in NAME.values())]


def share(tids, arm, kind="a"):
    tids = done_tids(tids)
    den = sum(I_of(clean_L(t), kind) for t in tids)
    return None if not tids or den == 0 else 1 - sum(I_of(arm_L(t, arm), kind) for t in tids) / den


def task_share(t, arm, kind="a"):
    den = I_of(clean_L(t), kind)
    return None if abs(den) < 1e-9 else 1 - I_of(arm_L(t, arm), kind) / den


def rescue(tids, arm, base="rmB"):
    tids = done_tids(tids)
    ic = sum(I_of(clean_L(t)) for t in tids); ib = sum(I_of(arm_L(t, base)) for t in tids); ia = sum(I_of(arm_L(t, arm)) for t in tids)
    return None if ic == ib else (ia - ib) / (ic - ib)


def flips(tids, arm, cells=None):
    """share of eligible cells pushed across P(<tool_call>) = 0.5 toward the opposite status."""
    elig = fl = 0
    for t in done_tids(tids):
        for n in (cells or NAME.values()):
            p0, p1 = sig(V[(t, n)]["lo"]), sig(LOD[t][n][arm])
            if n in REMAINS and p0 > 0.5:
                elig += 1; fl += int(p1 < 0.5)
            elif n in DONE and p0 < 0.5:
                elig += 1; fl += int(p1 > 0.5)
    return (fl / elig if elig else None), elig


def summ_d():
    arms = ["sham", "rmB", "rm24"] + [f"randB_{s}" for s in (1, 2, 3)] + [f"rand24_{s}" for s in (1, 2, 3)] + ["col24", "restB", "rest24"] + \
           [f"shufB_{s}" for s in (1, 2, 3)] + [f"shuf24_{s}" for s in (1, 2, 3)] + ["remB", "doneB", "pos24"]
    tab = {g: {a: dict(share_a=share(GROUPS[g], a, "a"), share_p=share(GROUPS[g], a, "p"), flips=flips(GROUPS[g], a)) for a in arms}
           for g in ("heldout_domain", "data", "support", "heldout_task", "build")}
    sham_dev = max((abs(LOD[t][n]["sham"] - V[(t, n)]["lo"]) for t in LOD for n in LOD[t]), default=float("nan"))
    hod = GROUPS["heldout_domain"]
    assay = (share(hod, "pos24") or 0) >= 0.5 and sham_dev < 0.01
    complete = all(len(done_tids(GROUPS[g])) == len(GROUPS[g]) for g in ("data", "support"))
    pos_clean = complete and all(I_of(clean_L(t)) >= 0.5 for t in hod)
    d1 = {}
    for dom in ("data", "support"):
        tids = done_tids(GROUPS[dom])
        if len(tids) != len(GROUPS[dom]):
            d1[dom] = dict(ok=False, note="INCOMPLETE"); continue
        if not pos_clean:
            d1[dom] = dict(ok=False, note="INVALID (clean interaction)"); continue
        s_rm = share(tids, "rmB")
        beyond = [s_rm - share(tids, f"randB_{s}") for s in (1, 2, 3)]
        per_task = {t: dict(rmB=task_share(t, "rmB"), rand_mean=float(np.mean([task_share(t, f"randB_{s}") for s in (1, 2, 3)])),
                            I_clean=I_of(clean_L(t)), I_rmB=I_of(arm_L(t, "rmB"))) for t in tids}
        cons = sum(v_["rmB"] > v_["rand_mean"] and v_["rmB"] > 0 for v_ in per_task.values())
        d1[dom] = dict(share_rmB=s_rm, beyond_each_seed=beyond, tasks_beyond_mean_random=f"{cons}/{len(tids)}", per_task=per_task,
                       ok=bool(s_rm >= 0.20 and min(beyond) >= 0.20 and cons == len(tids)))
    r_rest = rescue(hod, "restB"); rs_ = [rescue(hod, f"shufB_{s}") for s in (1, 2, 3)]
    r_shuf = None if None in rs_ else float(np.mean(rs_))
    removed = sum(I_of(clean_L(t)) - I_of(arm_L(t, "rmB")) for t in done_tids(hod))   # rescue is only defined after real removal
    d2 = dict(rescue_restB=r_rest, rescue_shufB_mean=r_shuf, removed_nats=removed,
              ok=bool(all(v_["ok"] for v_ in d1.values()) and removed > 0 and r_rest is not None and r_shuf is not None
                      and r_rest >= 0.5 and r_shuf <= 0.5 * r_rest))
    fb = flips(hod, "rmB")[0]; fr = float(np.mean([flips(hod, f"randB_{s}")[0] or 0 for s in (1, 2, 3)]))
    beh = dict(flip_rmB=fb, flip_randB_mean=fr, eligible=flips(hod, "rmB")[1], ok=bool(fb is not None and fb - fr >= 0.20))
    verdict = ("INCOMPLETE" if not complete else "INVALID (assay)" if not assay else "INVALID (clean interaction not >= 0.5 nats in every task)"
               if not pos_clean else "PASS" if all(v_["ok"] for v_ in d1.values()) and d2["ok"] else "NOT SHOWN")
    disp = {a: float(np.mean([DISP[t][n].get(a, np.nan) for t in DISP for n in DISP[t]])) for a in ("rmB", "rm24", "restB", "remB", "doneB")}
    RES["parts"]["D"] = dict(table=tab, sham_max_dev=sham_dev, assay_pos24_share=share(hod, "pos24"), D1=d1, D2=d2, behaviour=beh,
                             verdict_nats=verdict, verdict_behaviour=(verdict if verdict.startswith(("INCOMPLETE", "INVALID")) else "PASS" if verdict == "PASS" and beh["ok"] else "NOT SHOWN"),
                             mean_displacement=disp)
    log("D VERDICT (nats):", verdict, "| behaviour:", RES["parts"]["D"]["verdict_behaviour"], "| D1", d1, "| D2", d2, "| flips", beh,
        "| pos24", share(hod, "pos24"), "| sham dev", sham_dev)
    for g in ("data", "support", "heldout_task", "build"):
        log(f"  D {g}:", {a: (None if tab[g][a]["share_a"] is None else round(tab[g][a]["share_a"], 3)) for a in arms})


def I_patch(tid, nm, kind, mode):
    L = clean_L(tid)
    for n in (BROAD if mode == "noise" else ("NA", "ND", "NP")):
        L[n] = LOD[tid][n]["C:" + nm]
    return I_of(L, kind)


def cshare(tids, nm, kind="a", mode="noise"):
    tids = done_tids(tids); den = sum(I_of(clean_L(t), kind) for t in tids)
    return None if not tids or den == 0 else 1 - sum(I_patch(t, nm, kind, mode) for t in tids) / den


def summ_c():
    S = CP["S"]; tab = {}
    for g in ("data", "support", "heldout_domain", "heldout_task", "heldout", "build"):
        tab[g] = {nm: dict(noise_a=cshare(GROUPS[g], nm, "a", "noise"), denoise_a=cshare(GROUPS[g], nm, "a", "denoise"),
                           noise_p=cshare(GROUPS[g], nm, "p", "noise"), denoise_p=cshare(GROUPS[g], nm, "p", "denoise"),
                           flips_noise=flips(GROUPS[g], "C:" + nm, ("BA", "BP")), flips_denoise=flips(GROUPS[g], "C:" + nm, ("NA", "NP")))
                  for nm in S}
    impl_pooled = max((abs(1 - tab[g]["all_both"][m]) for g in tab for m in ("noise_a", "denoise_a") if tab[g]["all_both"][m] is not None), default=1.0)
    impl = max((abs(LOD[t][n]["C:all_both"] - V[(t, PARTNER[n])]["lo"]) for t in LOD for n in LOD[t] if "C:all_both" in LOD[t][n]),
               default=float("inf"))                                     # per cell: patching everything must give the donor's log-odds
    complete = all(len(done_tids(GROUPS[g])) == len(GROUPS[g]) for g in ("data", "support", "heldout_task"))
    vals = [tab[g][nm][m] for g in ("data", "support", "heldout_task") for nm in ("combo", "rcombo_1", "rcombo_2") for m in ("noise_a", "denoise_a")]
    degenerate = complete and (None in vals)                             # a zero clean interaction in a group
    found = partial = complete and not degenerate
    for g in ("data", "support", "heldout_task"):
        if not (complete and not degenerate):
            break
        sn, sd = tab[g]["combo"]["noise_a"], tab[g]["combo"]["denoise_a"]
        rn = np.mean([tab[g][f"rcombo_{s}"]["noise_a"] for s in (1, 2)]); rd = np.mean([tab[g][f"rcombo_{s}"]["denoise_a"] for s in (1, 2)])
        found &= 0.8 <= sn <= 1.2 and 0.8 <= sd <= 1.2 and sn - rn >= 0.5 and sd - rd >= 0.5        # near the donor endpoint
        partial &= 0.5 <= sn <= 1.5 and 0.5 <= sd <= 1.5 and sn - rn >= 0.25 and sd - rd >= 0.25
    verdict = ("INCOMPLETE" if not complete else "INVALID (zero clean interaction in a group)" if degenerate else
               "INVALID (all-components check)" if not impl < 0.05 else
               "FOUND (compact)" if found else "PARTIAL" if partial else "NOT FOUND")
    tsh = lambda t, nm, mode: None if abs(I_of(clean_L(t))) < 1e-9 else 1 - I_patch(t, nm, "a", mode) / I_of(clean_L(t))
    per_task = {t: {nm: dict(noise=tsh(t, nm, "noise"), denoise=tsh(t, nm, "denoise"))
                    for nm in ("combo", "rcombo_1", "rcombo_2", "neur_top1024", "rn1024_1", "rn1024_2", "all_mlp")} | dict(I_clean=I_of(clean_L(t)))
                for t in done_tids(GROUPS["heldout"])}
    n1024 = tab["heldout"]["neur_top1024"]["noise_a"]; rr_ = [tab["heldout"][f"rn1024_{s}"]["noise_a"] for s in (1, 2)]
    r1024 = None if None in rr_ else float(np.mean(rr_))
    if len(done_tids(GROUPS["heldout"])) != len(GROUPS["heldout"]) or n1024 is None or r1024 is None:
        nverd = "INCOMPLETE"
    elif not impl < 0.05:
        nverd = "INVALID (all-components check)"
    elif any(tab[g]["neur_top1024"]["noise_a"] is None for g in ("data", "support", "heldout_task")):
        nverd = "INVALID (zero clean interaction in a group)"
    elif max(tab[g]["neur_top1024"]["noise_a"] for g in ("data", "support", "heldout_task")) >= 0.10 and \
            min(tab[g]["neur_top1024"]["noise_a"] for g in ("data", "support", "heldout_task")) <= -0.10:
        nverd = "N-HETEROGENEOUS (opposite effects across held-out groups)"
    elif n1024 <= -0.10:
        nverd = "N-REVERSED (top neurons push the interaction the other way)"
    elif all(abs(tab[g]["neur_top1024"]["noise_a"]) < 0.10 for g in ("data", "support", "heldout_task")):
        nverd = "N-STOP (for this ranking, at the decision token)"
    elif n1024 - r1024 >= 0.20:
        nverd = "N-SIGNAL"
    else:
        nverd = "N-WEAK"
    RES["parts"]["C"] = dict(table=tab, per_task=per_task, all_components_check_max_cell=impl, all_components_check_pooled=impl_pooled, verdict=verdict, neuron_verdict=nverd,
                             neur1024=n1024, rand1024=r1024)
    log("C VERDICT:", verdict, "| N:", nverd, f"(top 1024 {rnd(n1024)} vs random {rnd(r1024)}) | all-components check (max per cell) {impl:.4f}")
    for g in ("data", "support", "heldout_task", "build"):
        log(f"  C {g} noise/denoise:", {nm: (rnd(tab[g][nm]["noise_a"]), rnd(tab[g][nm]["denoise_a"])) for nm in S})


def final_check():
    t = SET[0]; px = Prefix(ids_of(t["cells"]["B_absent"]["messages"]))
    ST.update(resid_fn=lambda l, h: h); v = px.run(); clear()
    RES["checks"]["final_sham_vs_clean"] = abs(v - V[(t["id"], "BA")]["lo"]); log("final sham check", RES["checks"]["final_sham_vs_clean"])


def part(name, fn):
    try:
        fn()
    except Exception:
        RES["errors"][name] = traceback.format_exc(); log("ERROR in", name, RES["errors"][name][-1500:])
    clear(); torch.cuda.empty_cache(); save()


part("phase1", phase1)
if "phase1" not in RES["errors"]:
    part("prep_d", prep_d); part("prep_c", prep_c); part("phase2", phase2)
    if "prep_d" not in RES["errors"]:
        part("summ_d", summ_d)
    if "prep_c" not in RES["errors"]:
        part("summ_c", summ_c)
    part("final_check", final_check)
RES["seconds"] = round(time.time() - T0); save()
log("done", RES["seconds"], "s | errors:", list(RES["errors"]))
