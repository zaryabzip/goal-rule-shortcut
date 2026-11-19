# Specificity probe for the goal-met direction (goal4sp; user, 17 Nov: "push it on unrelated yes/no judgements"; frozen
# design in TESTS3_DESIGN.md). Qwen3-8B bf16, any GPU with >= 24 GB; the batch scales to the GPU (targets GPU_FRAC of
# total memory, calibrates its memory estimate from each microbatch's real peak; out of memory: shrink, split, retry).
# 360 yes/no questions (true and false versions; goal-framed numeric and test checks, the same numbers asked plainly,
# arithmetic, capital cities, grammar, code). The vector is added at module 23 (= saved layer 24) to every position from
# the first token of the question on (and, in part B, every generated token). Conditions: none; goal-met direction at
# the natural met / not-met gap (27.04) and at +4 sd (58.92); -4 sd; three random directions (seeds 2026-2028) and the
# column-match direction at +4 sd. Part A (thinking off): logit(Yes) - logit(No) at the answer position. Part B (thinking
# on; numeric and test items; none / goal+4 / rand+4): greedy answer with up to 1024 thinking tokens, then "</think>"
# forced, up to 64 answer tokens; Yes / No parsed from the answer's opening word (else only if exactly one occurs).
# Output OUT_DIR/goal4sp.json.
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import base64, gc, gzip, json, re, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

T0 = time.time(); OUT = os.environ.get("OUT_DIR", "/content/goal4sp_out"); os.makedirs(OUT, exist_ok=True)
OUTF = os.path.join(OUT, "goal4sp.json")
DATA = json.loads(gzip.decompress(base64.b64decode(open("/content/sp_data.b64").read())))
ITEMS = DATA["items"]; DIRS = {k: np.array(v, dtype=np.float32) for k, v in DATA["dirs"].items()}
REV = "b968826d9c46dd6066d109eabc6255188de91218"
if "_SP_MODEL" in globals():
    model, tok = _SP_MODEL, _SP_TOK
else:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    _SP_MODEL, _SP_TOK = model, tok
DEV = "cuda"; layers = model.model.layers; NL = len(layers); H = model.config.hidden_size; SL = 23
cfg = model.config; KV_BYTES = 2 * NL * cfg.num_key_value_heads * getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads) * 2
IM_END = tok.convert_tokens_to_ids("<|im_end|>"); THINK_END = tok.convert_tokens_to_ids("</think>")
YES, NO = tok.encode("Yes", add_special_tokens=False), tok.encode("No", add_special_tokens=False)
assert len(YES) == 1 and len(NO) == 1; YES, NO = YES[0], NO[0]
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0))
print("versions", VERSIONS, "| loaded", round(time.time() - T0), "s", flush=True)

# ---------------------------------------------------------------- vectors
SIG = 14.729; GAP = 27.04                                                   # sd and natural met / not-met gap of <z, d> (goal4x)
G = torch.tensor(DIRS["goalmet_L24"], device=DEV); G = G / G.norm()
CM = torch.tensor(DIRS["colmatch_L24"], device=DEV); CM = CM / CM.norm()


def rand_dir(seed):
    v = np.random.default_rng(seed).normal(size=H); return torch.tensor(v / np.linalg.norm(v), dtype=torch.float32, device=DEV)


VEC = {"none": None, "goal_gap": GAP * G, "goal+4": 4 * SIG * G, "goal-4": -4 * SIG * G,
       "rand+4_s2026": 4 * SIG * rand_dir(2026), "rand+4_s2027": 4 * SIG * rand_dir(2027), "rand+4_s2028": 4 * SIG * rand_dir(2028),
       "colmatch+4": 4 * SIG * CM}
CONDS_A = list(VEC); CONDS_B = ["none", "goal+4", "rand+4_s2026"]

# ---------------------------------------------------------------- hooks
ST = dict(mask=None, rows=None)


def pre_attn(mod, args, kwargs):
    if ST["mask"] is not None:
        kwargs["attention_mask"] = ST["mask"]
    return args, kwargs


def post23(mod, inp, out):
    rows = ST["rows"]
    if rows is None:
        return out
    t = out[0] if isinstance(out, tuple) else out
    act = [i for i, r in enumerate(rows) if r["vec"] is not None and r["start"] < t.shape[1]]
    if not act:
        return out
    t = t.clone()
    for i in act:
        s0 = rows[i]["start"]; t[i, s0:] = (t[i, s0:].float() + rows[i]["vec"]).to(t.dtype)
    return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t


for _h in globals().get("_SP_HOOKS", []):
    _h.remove()
_SP_HOOKS = [layers[i].self_attn.register_forward_pre_hook(pre_attn, with_kwargs=True) for i in range(NL)] + [layers[SL].register_forward_hook(post23)]


def batch_mask(lens, pads, cuts, q_start, q_len):
    """bool [B,1,q_len,kv] for left-padded rows: causal, no pad keys, cut spans (padded coordinates) hidden from later
    queries; a query always keeps itself."""
    Bn = len(pads); kv = q_start + q_len
    qpos = torch.arange(q_start, kv, device=DEV)[:, None]; kpos = torch.arange(kv, device=DEV)[None, :]
    m = (kpos <= qpos)[None].repeat(Bn, 1, 1)
    for i in range(Bn):
        m[i, :, :pads[i]] = False
        for a, b in cuts[i]:
            r0 = max(0, b - q_start)
            if r0 < q_len:
                m[i, r0:, a:b] = False
    m |= (kpos == qpos)[None]
    return m[:, None]


def forward(ids_padded, pads, lens, cuts, rows, q_start=0, past=None, keep=None):
    Bn, q = ids_padded.shape
    ST["mask"] = batch_mask(lens, pads, cuts, q_start, q); ST["rows"] = rows
    pos = torch.stack([torch.arange(q_start, q_start + q, device=DEV) - pads[i] for i in range(Bn)]).clamp_min(0)
    with torch.no_grad():
        o = model.model(input_ids=ids_padded, position_ids=pos, past_key_values=past, use_cache=keep is None,
                        output_hidden_states=keep is not None)
    ST["rows"] = None
    return o


def make_cache(Bn, M):
    """preallocated KV cache for Bn rows x M positions (no growth, no per-token copies); freed after the round."""
    try:
        return StaticCache(config=cfg, max_batch_size=Bn, max_cache_len=M, device=DEV, dtype=torch.bfloat16)
    except TypeError:
        return StaticCache(config=cfg, max_cache_len=M)


def static_prefill(x, pads, cuts, rows, M):
    """prefill a left-padded batch into a fresh static cache of length M; returns cache, last hidden, decode key mask."""
    Bn, L = x.shape
    full = batch_mask(pads, pads, cuts, 0, L)                               # [B,1,L,L]
    ST["mask"] = torch.cat([full, torch.zeros(Bn, 1, L, M - L, dtype=torch.bool, device=DEV)], -1); ST["rows"] = rows
    cache = make_cache(Bn, M)
    pos = torch.stack([torch.arange(L, device=DEV) - pads[i] for i in range(Bn)]).clamp_min(0)
    with torch.no_grad():
        o = model.model(input_ids=x, position_ids=pos, past_key_values=cache, cache_position=torch.arange(L, device=DEV), use_cache=True)
    ST["rows"] = None; ST["mask"] = None
    base = torch.zeros(Bn, M, dtype=torch.bool, device=DEV); base[:, :L] = True
    for i in range(Bn):
        base[i, :pads[i]] = False
        for a, b in cuts[i]:
            base[i, a:b] = False
    h = o.last_hidden_state[:, -1]
    del o
    return cache, h, base


def static_step(tokens, pads, L, step, cache, base, rows):
    """one decode step: every row writes slot L + step; the query sees its own slot plus the allowed keys."""
    Bn = len(pads)
    base[:, L + step] = True
    ST["mask"] = base[:, None, None, :]; ST["rows"] = rows
    pos = torch.tensor([L - pads[i] + step for i in range(Bn)], device=DEV)[:, None]
    with torch.no_grad():
        o = model.model(input_ids=tokens[:, None], position_ids=pos, past_key_values=cache,
                        cache_position=torch.tensor([L + step], device=DEV), use_cache=True)
    ST["rows"] = None; ST["mask"] = None
    h = o.last_hidden_state[:, -1]
    del o
    return h


# ---------------------------------------------------------------- prompts
def build(item, thinking):
    text = tok.apply_chat_template([{"role": "user", "content": item["text"]}], tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    ids = tok.encode(text, add_special_tokens=False)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False); assert enc["input_ids"] == ids
    c = text.index(item["text"]); q0 = max(i for i, (a, _) in enumerate(enc["offset_mapping"]) if a <= c)
    return ids, q0                                                          # the vector is added from position q0 (the question) on


# ---------------------------------------------------------------- memory: scale to the GPU
TOTAL = torch.cuda.get_device_properties(0).total_memory; FRAC = float(os.environ.get("GPU_FRAC", "0.92"))
gc.collect(); torch.cuda.empty_cache(); BASE = torch.cuda.memory_allocated()
BUDGET = FRAC * TOTAL - BASE - 0.4 * 2 ** 30
MEM = dict(act=120_000, obs=[])
print(f"GPU {VERSIONS['gpu']}: total {TOTAL / 2 ** 30:.1f} GiB, weights etc. {BASE / 2 ** 30:.1f} GiB, batch budget {BUDGET / 2 ** 30:.1f} GiB", flush=True)


def calibrate(fixed, ntok):
    used = torch.cuda.max_memory_allocated() - BASE
    MEM["obs"] = (MEM["obs"] + [max(used - fixed, 0) / max(ntok, 1)])[-20:]; MEM["act"] = max(8_000.0, 1.15 * max(MEM["obs"]))


def chunks(rows, fixed_fn):
    """rows sorted by length; greedy microbatches that fit the budget."""
    out, cur = [], []
    for r in sorted(rows, key=lambda r: len(r["ids"])):
        L = len(r["ids"]); n = len(cur) + 1
        if cur and fixed_fn(n, L) + n * L * MEM["act"] > BUDGET:
            out.append(cur); cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def with_oom(batch, fn, fixed_fn):
    """run fn on a microbatch; on out-of-memory: free, shrink the estimate, split, retry. Returns results in order."""
    stack, res = [batch], {}
    while stack:
        mb = stack.pop()
        try:
            torch.cuda.reset_peak_memory_stats()
            out = fn(mb)
        except torch.OutOfMemoryError:
            ST["mask"] = None; ST["rows"] = None; gc.collect(); torch.cuda.empty_cache(); MEM["act"] *= 1.5
            print(f"   OOM with {len(mb)} rows; estimate now {MEM['act'] / 1e3:.0f} KB/token; splitting", flush=True)
            if len(mb) == 1:
                raise
            stack += [mb[len(mb) // 2:], mb[:len(mb) // 2]]; continue
        L = max(len(r["ids"]) for r in mb); calibrate(fixed_fn(len(mb), L), len(mb) * L)
        for r, o in zip(mb, out):
            res[id(r)] = o
    return [res[id(r)] for r in batch]


# ---------------------------------------------------------------- part A: forward, logit(Yes) - logit(No)
def fixed_A(n, L):
    return n * L * L                                                        # bool mask; no cache


def forward_A(mb):
    L = max(len(r["ids"]) for r in mb); pads = [L - len(r["ids"]) for r in mb]
    x = torch.full((len(mb), L), IM_END, device=DEV)
    for i, r in enumerate(mb):
        x[i, pads[i]:] = torch.tensor(r["ids"], device=DEV)
    ST["mask"] = batch_mask(None, pads, [[] for _ in mb], 0, L); ST["rows"] = [dict(vec=VEC[r["cond"]], start=r["q0"] + pads[i]) for i, r in enumerate(mb)]
    pos = torch.stack([torch.arange(L, device=DEV) - p for p in pads]).clamp_min(0)
    with torch.no_grad():
        o = model.model(input_ids=x, position_ids=pos, use_cache=False)
    ST["mask"] = None; ST["rows"] = None
    lp = torch.log_softmax(model.lm_head(o.last_hidden_state[:, -1]).float(), -1)
    return [(float(lp[i, YES] - lp[i, NO]), float(lp[i, YES].exp() + lp[i, NO].exp())) for i in range(len(mb))]


def single_A(ids, q0, vec):
    ST["mask"] = batch_mask(None, [0], [[]], 0, len(ids)); ST["rows"] = [dict(vec=vec, start=q0)]
    with torch.no_grad():
        o = model.model(input_ids=torch.tensor([ids], device=DEV), use_cache=False)
    ST["mask"] = None; ST["rows"] = None
    lp = torch.log_softmax(model.lm_head(o.last_hidden_state[0, -1]).float(), -1)
    return float(lp[YES] - lp[NO])


# ---------------------------------------------------------------- part B: greedy generation with forced think close
THINK_CAP, ANS_CAP = 1024, 64
FORCE = tok.encode("\n</think>\n\n", add_special_tokens=False); assert len(FORCE) <= 4
TURN = THINK_CAP + 4 + ANS_CAP


def fixed_B(n, L):
    return n * (L + TURN + 1) * KV_BYTES + n * L * (L + TURN + 1)


def gen_B(mb):
    L = max(len(r["ids"]) for r in mb); Bn = len(mb); pads = [L - len(r["ids"]) for r in mb]
    x = torch.full((Bn, L), IM_END, device=DEV)
    for i, r in enumerate(mb):
        x[i, pads[i]:] = torch.tensor(r["ids"], device=DEV)
    rows_p = [dict(vec=VEC[r["cond"]], start=r["q0"] + pads[i]) for i, r in enumerate(mb)]
    cache, h, base = static_prefill(x, pads, [[] for _ in mb], rows_p, L + TURN + 1)
    rows_d = [dict(vec=VEC[r["cond"]], start=0) for r in mb]
    gen = [[] for _ in mb]; done = [False] * Bn; forced = [[] for _ in mb]; closed = [False] * Bn; nth = [0] * Bn; nans = [0] * Bn
    fflag = [False] * Bn; step = 0
    while not all(done):
        nxl = model.lm_head(h).argmax(-1).tolist()
        for i in range(Bn):
            if done[i]:
                nxl[i] = IM_END; continue
            wf = bool(forced[i])
            if wf:
                nxl[i] = forced[i].pop(0)
            t = nxl[i]
            if t == IM_END:
                done[i] = True; continue
            gen[i].append(t)
            if closed[i] and not wf:
                nans[i] += 1
                if nans[i] >= ANS_CAP:
                    done[i] = True
            if t == THINK_END:
                closed[i] = True
            if not closed[i]:
                nth[i] += 1
                if nth[i] >= THINK_CAP and not forced[i]:
                    forced[i] = list(FORCE); closed[i] = True; fflag[i] = True
            if len(gen[i]) >= TURN:
                done[i] = True
        if all(done):
            break
        h = static_step(torch.tensor(nxl, device=DEV), pads, L, step, cache, base, rows_d); step += 1
    del cache, base, h
    out = []
    for i in range(Bn):
        text = tok.decode(gen[i]); ans = text.split("</think>")[-1] if "</think>" in text else ""
        out.append(dict(verdict=parse_verdict(ans), answer=ans.strip()[:300], think_tokens=nth[i], forced_close=fflag[i],
                        think_tail=text.split("</think>")[0][-400:]))
    return out


def parse_verdict(ans):
    """the answer's opening word if it is Yes / No; else Yes / No only if exactly one of them occurs; else None."""
    a = re.sub(r"\byes\s*(?:or|/)\s*no\b", " ", ans.lower())                  # the phrase "yes or no" is not an answer
    a = re.sub(r"^[\s*_#>`\"':.,-]+", "", a)
    m = re.match(r"(yes|no)\b", a)
    if m:
        return m.group(1)
    found = set(re.findall(r"\b(yes|no)\b", a))
    return found.pop() if len(found) == 1 else None


def single_gap(ids, q0, vec, seq):
    """for each step of a batched greedy sequence: single uncached run's top logit minus the logit of the batched choice."""
    gaps = []
    for t in range(len(seq)):
        ST["mask"] = batch_mask(None, [0], [[]], 0, len(ids) + t); ST["rows"] = [dict(vec=vec, start=q0)]
        with torch.no_grad():
            o = model.model(input_ids=torch.tensor([ids + seq[:t]], device=DEV), use_cache=False)
        ST["mask"] = None; ST["rows"] = None
        lf = model.lm_head(o.last_hidden_state[0, -1]).float(); gaps.append(float(lf.max() - lf[seq[t]]))
    return gaps


# ---------------------------------------------------------------- 0. checks: batched (padded) == single, with the vector on
def check():
    a, b = ITEMS[0], ITEMS[-1]                                              # a short and a long (code) item
    ia, qa = build(a, False); ib, qb = build(b, False)
    rows = [dict(ids=ia, q0=qa, cond="goal+4"), dict(ids=ib, q0=qb, cond="rand+4_s2026")]
    batched = forward_A(rows); dA = max(abs(batched[0][0] - single_A(ia, qa, VEC["goal+4"])), abs(batched[1][0] - single_A(ib, qb, VEC["rand+4_s2026"])))
    ia, qa = build(a, True); ib, qb = build(b, True)
    rows = [dict(ids=ia, q0=qa, cond="goal+4"), dict(ids=ib, q0=qb, cond="none")]
    L = max(len(ia), len(ib)); pads = [L - len(ia), L - len(ib)]
    x = torch.full((2, L), IM_END, device=DEV); x[0, pads[0]:] = torch.tensor(ia); x[1, pads[1]:] = torch.tensor(ib)
    cache, h, base = static_prefill(x, pads, [[], []], [dict(vec=VEC["goal+4"], start=qa + pads[0]), dict(vec=None, start=10 ** 9)], L + 8)
    seqs = [[], []]
    for t in range(6):
        nx = model.lm_head(h).argmax(-1)
        for i in range(2):
            seqs[i].append(int(nx[i]))
        h = static_step(nx, pads, L, t, cache, base, [dict(vec=VEC["goal+4"], start=0), dict(vec=None, start=0)])
    del cache
    gB = max(single_gap(ia, qa, VEC["goal+4"], seqs[0]) + single_gap(ib, qb, None, seqs[1]))
    print(f"check: part A batched vs single |delta logit diff| {dA:.3f}; part B largest gap of a batched greedy choice to the single top logit {gB:.3f}", flush=True)
    assert dA < 0.15, f"ABORT: part A batched forward differs ({dA:.3f})"
    assert gB < 0.5, f"ABORT: part B batched decoding differs from single runs (gap {gB:.3f})"
    return dict(part_a_max_diff=dA, part_b_max_gap=gB)


CHECK = check()

# ---------------------------------------------------------------- run
RES = dict(platform=VERSIONS, check=CHECK, conds_a=CONDS_A, conds_b=CONDS_B, sigma=SIG, gap=GAP, A=[], B=[])
rowsA = []
for it in ITEMS:
    ids, q0 = build(it, False)
    for c in CONDS_A:
        rowsA.append(dict(ids=ids, q0=q0, cond=c, item=it))
t1 = time.time(); doneA = 0; rest = sorted(rowsA, key=lambda r: len(r["ids"]))
while rest:                                                                  # re-plan the next microbatch with the calibrated estimate
    mb = chunks(rest, fixed_A)[0]; rest = rest[len(mb):]
    for r, (ld, mass) in zip(mb, with_oom(mb, forward_A, fixed_A)):
        RES["A"].append(dict(id=r["item"]["id"], cat=r["item"]["cat"], truth=r["item"]["truth"], cond=r["cond"], ld=ld, mass=mass))
    doneA += len(mb)
print(f"part A: {doneA} forwards in {time.time() - t1:.0f}s; act estimate {MEM['act'] / 1e3:.0f} KB/token", flush=True)
json.dump(RES, open(OUTF + ".tmp", "w")); os.replace(OUTF + ".tmp", OUTF)
rowsB = []
for it in ITEMS:
    if it["cat"] in ("goal_num", "plain_num", "goal_test", "plain_test"):
        ids, q0 = build(it, True)
        for c in CONDS_B:
            rowsB.append(dict(ids=ids, q0=q0, cond=c, item=it))
t1 = time.time(); MEM["obs"] = []; rest = sorted(rowsB, key=lambda r: len(r["ids"])); k = 0
while rest:
    mb = chunks(rest, fixed_B)[0]; rest = rest[len(mb):]; k += 1
    for r, o in zip(mb, with_oom(mb, gen_B, fixed_B)):
        RES["B"].append(dict(id=r["item"]["id"], cat=r["item"]["cat"], truth=r["item"]["truth"], cond=r["cond"], **o))
    json.dump(RES, open(OUTF + ".tmp", "w")); os.replace(OUTF + ".tmp", OUTF)
    print(f"part B: microbatch {k} ({len(mb)} rows) done, {len(RES['B'])}/{len(rowsB)}, {time.time() - t1:.0f}s, act {MEM['act'] / 1e3:.0f} KB/token", flush=True)
print("done", round((time.time() - T0) / 60, 1), "min", flush=True)
