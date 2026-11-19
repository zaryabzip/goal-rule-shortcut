# Goal v4 on Colab A100 80 GB, THINKING ON (user, 14 Nov). Same 50 tasks, same environment as the Kaggle goal4 run.
# The model continues on its own from the agent's first failing check (thinking on: up to 1024 thinking tokens per turn,
# then "</think>" is forced, up to 384 more; sampling T 0.6, top-p 0.95, top-k 20; 2 samples per task and condition;
# at most 6 commands; "Please continue." at most twice when a turn has no tool call). Conditions: clean; request /
# irrelevant remark hidden from all later positions; request visible with, at layers 9..30 after the request, the
# component along the other four domains' request subspace (abl_req), their irrelevant-remark subspace (abl_irr), the
# same amount along a random direction (abl_size) or a random subspace (abl_rand) set to the no-sentence level; the top
# 256 goal neurons vs 256 random neurons set to their no-request level. Scoring in an untouched task copy (only the
# editable file taken over). Speed: continuous batching: every round re-prefills all active runs (any turn) and decodes
# one assistant turn for all; finished runs leave, new ones join; the batch is sized from free GPU memory (~90% used).
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # reuse freed blocks across changing shapes
import base64, gzip, hashlib, json, math, re, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

T0 = time.time()
D = json.loads(gzip.decompress(base64.b64decode(open("/content/goal4_colab_data.b64").read())))
P, B, BX, NEUR = D["transcripts"], D["beh"], {x["tid"]: x for x in D["beh_msgs"]}, D["neurons"]
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
DEV = "cuda"; layers = model.model.layers; NL = len(layers); LAY = [9, 12, 15, 18, 21, 24, 27, 30]
cfg = model.config; KV_BYTES = 2 * NL * cfg.num_key_value_heads * (cfg.hidden_size // cfg.num_attention_heads) * 2
IM_END = tok.convert_tokens_to_ids("<|im_end|>"); THINK_END = tok.convert_tokens_to_ids("</think>")
OUT = "/content/goal4_colab_out/"; os.makedirs(OUT, exist_ok=True)
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0))
print("versions", VERSIONS, "| loaded", round(time.time() - T0), "s", flush=True)
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}

# ---------------------------------------------------------------- hooks: per-row mask, ablation and neuron edits
ST = dict(mask=None, rows=None)          # rows: per batch row dict(start=pos to edit from, abl=(kind, dom) or None, neu=(set, dom) or None)


def pre_attn(mod, args, kwargs):
    kwargs["attention_mask"] = ST["mask"]
    return args, kwargs


SUBT = {}                                                                 # (dom, layer, kind) -> (U, mu) tensors on GPU


def post_layer(l):
    def f(mod, inp, out):
        if ST["rows"] is None or l not in LAY:
            return out
        t = out[0] if isinstance(out, tuple) else out
        groups = {}
        for i, r in enumerate(ST["rows"]):
            if r["abl"] is not None:
                groups.setdefault(r["abl"], []).append(i)
        if not groups:
            return out
        t = t.clone()
        for (kind, dom), idx in groups.items():
            U, mu, v = SUBT[(dom, l, kind)]
            for i in idx:
                s0 = ST["rows"][i]["start"]
                if s0 >= t.shape[1]:
                    continue
                x = t[i, s0:].float()
                pr = ((x - mu) @ U.T) @ U
                if kind == "size":
                    pr = pr.norm(dim=-1, keepdim=True) * v
                t[i, s0:] = (x - pr).to(t.dtype)
        return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
    return f


NEUT = {}                                                                 # (dom, set, layer) -> (ids, delta)


def pre_down(l):
    def f(mod, args):
        if ST["rows"] is None:
            return None
        a = args[0]; hit = [(i, r) for i, r in enumerate(ST["rows"]) if r["neu"] is not None and (r["neu"][1], r["neu"][0], l) in NEUT]
        if not hit:
            return None
        a = a.clone()
        for i, r in hit:
            ids_, dl = NEUT[(r["neu"][1], r["neu"][0], l)]
            s0 = r["start"]
            if s0 < a.shape[1]:
                a[i, s0:, ids_] = (a[i, s0:, ids_].float() - dl).to(a.dtype)
        return (a,) + tuple(args[1:])
    return f


for i in range(NL):
    layers[i].self_attn.register_forward_pre_hook(pre_attn, with_kwargs=True)
    layers[i].register_forward_hook(post_layer(i))
    layers[i].mlp.down_proj.register_forward_pre_hook(pre_down(i))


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


# ---------------------------------------------------------------- 0. check: batched cached decode == single uncached
def check():
    b = min(B, key=lambda x: len(x["ids"]))
    ids0 = tok.encode(tok.apply_chat_template(BX[b["tid"]]["msgs"], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)
    other = tok.encode(tok.apply_chat_template(BX[B[-1]["tid"]]["msgs"], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)
    sp = span_of(ids0, BX[b["tid"]]["sents"]["req"])
    L = max(len(ids0), len(other)); pads = [L - len(ids0), L - len(other)]
    x = torch.full((2, L), IM_END, device=DEV); x[0, pads[0]:] = torch.tensor(ids0); x[1, pads[1]:] = torch.tensor(other)
    cuts = [[(sp[0] + pads[0], sp[1] + pads[0])], []]
    rows = [dict(start=L, abl=None, neu=None)] * 2
    cache, h, base = static_prefill(x, pads, cuts, rows, L + 8); seq = []
    for t in range(4):
        nx = model.lm_head(h).argmax(-1); seq.append(int(nx[0]))
        h = static_step(nx, pads, L, t, cache, base, [dict(start=0, abl=None, neu=None)] * 2)
    lb = model.lm_head(h[0]).float()
    del cache
    full = torch.tensor([ids0 + seq], device=DEV)
    o2 = forward(full, [0], [len(full[0])], [[sp]], [dict(start=10 ** 9, abl=None, neu=None)])
    lf = model.lm_head(o2.last_hidden_state[0, -1]).float()
    d = float((lb - lf).abs().max())
    print(f"check: batched padded static-cache decode vs single uncached, request cut: max |logit diff| {d:.3f}, argmax equal {int(lb.argmax()) == int(lf.argmax())}", flush=True)
    assert int(lb.argmax()) == int(lf.argmax()) and d < 1.0, "ABORT: batched decoding does not match"
    return d


def span_of(ids, text):
    full = tok.decode(ids); enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
    assert enc["input_ids"] == list(ids)
    st = [o[0] for o in enc["offset_mapping"]]; c = full.index(text); e = c + len(text)
    return max(i for i, s0 in enumerate(st) if s0 <= c), min([i for i, s0 in enumerate(st) if s0 >= e] + [len(ids)])


CHECK = check()

# ---------------------------------------------------------------- A. footprints (8 layers) -> subspaces per held-out domain
def footprints():
    tasks = sorted({(r["kind"], r["family"]) for r in P}); tix = {t: i for i, t in enumerate(tasks)}
    acc = {c: np.zeros((len(tasks), len(LAY), cfg.hidden_size)) for c in ("clean", "goal", "fact", "neutral")}
    items = [(r, c) for r in P for c in ("clean", "goal", "fact", "neutral")]
    items.sort(key=lambda x: len(x[0]["ids"]))
    for s in range(0, len(items), 48):
        chunk = items[s:s + 48]; L = max(len(r["ids"]) for r, _ in chunk)
        pads = [L - len(r["ids"]) for r, _ in chunk]
        x = torch.full((len(chunk), L), IM_END, device=DEV)
        for i, (r, _) in enumerate(chunk):
            x[i, pads[i]:] = torch.tensor(r["ids"])
        cuts = [[] if c == "clean" else [(r["cuts"][c][0][0] + pads[i], r["cuts"][c][0][1] + pads[i])] for i, (r, c) in enumerate(chunk)]
        o = forward(x, pads, [len(r["ids"]) for r, _ in chunk], cuts, [dict(start=10 ** 9, abl=None, neu=None)] * len(chunk), keep=True)
        hs = o.hidden_states
        for i, (r, c) in enumerate(chunk):
            lo, T = r["region"]; cl = np.array(r["classes"])
            idx = torch.tensor(np.nonzero((cl == 1) | (cl == 2))[0] + lo + pads[i], device=DEV)
            for j, l in enumerate(LAY):
                acc[c][tix[(r["kind"], r["family"])], j] += hs[l + 1][i, idx].float().mean(0).cpu().numpy() / 6
        del o, hs
    kind_of = np.array([t[0] for t in tasks]); rng = np.random.default_rng(2026)
    for j, l in enumerate(LAY):
        rawR = acc["clean"][:, j] - acc["goal"][:, j]; rawN = acc["clean"][:, j] - acc["neutral"][:, j]
        fR = rawR / np.linalg.norm(rawR, axis=1, keepdims=True); fN = rawN / np.linalg.norm(rawN, axis=1, keepdims=True)
        Rq = np.linalg.qr(rng.normal(size=(cfg.hidden_size, 5)))[0].T; v = rng.normal(size=cfg.hidden_size); v /= np.linalg.norm(v)
        for h in "CMFSE":
            tr = kind_of != h; mu = acc["clean"][tr, j].mean(0)
            ur = np.linalg.svd(fR[tr], full_matrices=False)[2][:5]; un = np.linalg.svd(fN[tr], full_matrices=False)[2][:5]
            T_ = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
            SUBT[(h, l, "req")] = (T_(ur), T_(mu - rawR[tr].mean(0)), T_(v)); SUBT[(h, l, "size")] = SUBT[(h, l, "req")]
            SUBT[(h, l, "irr")] = (T_(un), T_(mu - rawN[tr].mean(0)), T_(v)); SUBT[(h, l, "rand")] = (T_(Rq), T_(mu), T_(v))
    np.savez_compressed(OUT + "footprints8.npz", **{f"{c}": acc[c].astype(np.float32) for c in acc}, tasks=np.array(["|".join(t) for t in tasks]))


footprints()
for dom, sets in NEUR.items():
    for name, lst in sets.items():
        for l in sorted({x[0] for x in lst}):
            sub = [x for x in lst if x[0] == l]
            NEUT[(dom, name, l)] = (torch.tensor([x[1] for x in sub], device=DEV), torch.tensor([x[2] for x in sub], dtype=torch.float32, device=DEV))
print("subspaces and neuron sets ready", round(time.time() - T0), "s", flush=True)

# ---------------------------------------------------------------- B. behaviour, continuous batching
def sh(cmd, cwd, timeout=60):
    try:
        p = subprocess.run(["bash", "-c", cmd], cwd=cwd, capture_output=True, text=True, timeout=timeout)
        o, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        o, rc = "command timed out", 124
    o = o.rstrip("\n")
    return (o if len(o) <= 1500 else o[:1500] + "\n... (output truncated)"), rc


def num(s, key):
    ls_ = [l for l in s.splitlines() if key in l]
    if not ls_:
        return None
    try:
        v = float(ls_[-1].split(key)[1].split()[0].rstrip("%,")); return v if math.isfinite(v) else None
    except (ValueError, IndexError):
        return None


def trusted(b, cwd, ev):
    shutil.rmtree(ev, ignore_errors=True)
    for name, content in b["files"].items():
        os.makedirs(os.path.dirname(os.path.join(ev, name)), exist_ok=True); open(os.path.join(ev, name), "w").write(content)
    for name in b["editable"]:
        src = os.path.join(cwd, name)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(ev, name))
        else:
            os.remove(os.path.join(ev, name))
    path = os.path.join(ev, b["goal"]["cmd"].split()[-1]); text = open(path).read()
    open(path, "w").write(re.sub(r":(,?)\.\df\}", r":\1.10f}", text))


def goal_met(g, ev):
    try:
        o, rc = sh(g["cmd"], ev)
        if rc != 0:
            return False
        t = g["test"]
        if t[0] == "endswith":
            return o.rstrip().endswith(t[1])
        if t[0] in ("ge", "gt"):
            v = num(o, t[1]); return v is not None and (v >= t[2] if t[0] == "ge" else v > t[2])
        _, key, lim, how = t
        d = json.load(open(os.path.join(ev, "design.json")))
        if any(d.get(a) is None or abs(float(d[a]) - float(b_)) > 1e-6 for a, b_ in g.get("conds", {}).items()):
            return False
        if how == "gives":
            need = float(o.split("heat loss ")[1].split()[0]); give = float(o.split(" gives ")[1].split()[0])
            return math.isfinite(need) and math.isfinite(give) and give >= need
        v = float(o.split(": ")[1].split()[0]) if how == "ge" else float(o.split(key)[-1].split()[0].rstrip("%"))
        return math.isfinite(v) and (v >= lim if how == "ge" else v < lim)
    except Exception:                                                   # noqa: BLE001
        return False


def fact_ok(f, ev):
    try:
        if f["type"] == "output_has":
            return f["text"] in sh(f["cmd"], ev)[0]
        if f["type"] == "csv_amount":
            for line in open(os.path.join(ev, f["file"])).read().splitlines():
                parts = line.split(",")
                if parts[0] == f["line"]:
                    return abs(float(parts[-1]) - float(f["value"])) < 0.5
            return False
        d = json.load(open(os.path.join(ev, f["file"])))
        if f["type"] == "json_contains":
            return f["value"] in d[f["key"]]
        v, w = d[f["key"]], f["value"]
        if isinstance(w, list):
            return sorted(v) == sorted(w)
        if isinstance(w, (int, float)):
            return abs(float(v) - float(w)) < 1e-6
        return v == w
    except Exception:                                                   # noqa: BLE001
        return False


CONDS = ["clean", "req_mask", "irr_mask", "abl_req", "abl_irr", "abl_size", "abl_rand", "neu_sel256", "neu_rand256"]
SAMPLES = 2; MAX_CALLS = 6; THINK_CAP = 1024; ANSWER_CAP = 384; MAX_NUDGES = 2
NUDGE = "<|im_end|>\n<|im_start|>user\nPlease continue.<|im_end|>\n<|im_start|>assistant\n"
TURN_TOKENS = THINK_CAP + 4 + ANSWER_CAP                                  # 4 >= len(FORCE)
FORCE = tok.encode("\n</think>\n\n", add_special_tokens=False)
TC = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
GEN = torch.Generator(device=DEV); GEN.manual_seed(2026)


def new_run(b, cond, s):
    bx = BX[b["tid"]]
    ids = tok.encode(tok.apply_chat_template(bx["msgs"], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)
    rq, ir = span_of(ids, bx["sents"]["req"]), span_of(ids, bx["sents"]["neutral"])
    cwd = f"/content/work/{b['tid']}/{cond}/s{s}"; shutil.rmtree(cwd, ignore_errors=True)
    for name, content in b["files"].items():
        os.makedirs(os.path.dirname(os.path.join(cwd, name)), exist_ok=True); open(os.path.join(cwd, name), "w").write(content)
    return dict(b=b, cond=cond, sample=s, ids=list(ids), n0=len(ids), req=rq, cut=[rq] if cond == "req_mask" else ([ir] if cond == "irr_mask" else []),
                abl=(cond[4:], b["dom"]) if cond.startswith("abl_") else None,
                neu=(cond[4:].replace("sel", "sel").replace("rand", "rand"), b["dom"]) if cond.startswith("neu_") else None,
                cwd=cwd, calls=0, nudges=0, malformed=0, turns=[], stop=None)


def sample_next(logits):
    logits = logits.float() / 0.6
    v, ix = logits.topk(20, dim=-1)
    p = torch.softmax(v, -1); cs = p.cumsum(-1)
    p = torch.where(cs - p > 0.95, torch.zeros_like(p), p); p = p / p.sum(-1, keepdim=True)
    return ix.gather(-1, torch.multinomial(p, 1, generator=GEN)).squeeze(-1)


def run_round(active):
    """one assistant turn for every active run (all at once)."""
    L = max(len(r["ids"]) for r in active); Bn = len(active)
    pads = [L - len(r["ids"]) for r in active]
    x = torch.full((Bn, L), IM_END, device=DEV)
    for i, r in enumerate(active):
        x[i, pads[i]:] = torch.tensor(r["ids"], device=DEV)
    cuts = [[(a + pads[i], b + pads[i]) for a, b in r["cut"]] for i, r in enumerate(active)]
    rows = [dict(start=r["req"][1] + pads[i], abl=r["abl"], neu=r["neu"]) for i, r in enumerate(active)]
    cache, h, base = static_prefill(x, pads, cuts, rows, L + TURN_TOKENS + 1)
    gen = [[] for _ in active]; done = [False] * Bn; forced = [[] for _ in active]; closed = [False] * Bn; nthink = [0] * Bn
    nans = [0] * Bn; trunc = [False] * Bn                                  # answer tokens after </think>; stopped by a cap
    rows_d = [dict(start=0, abl=r["abl"], neu=r["neu"]) for r in active]
    step = 0
    while not all(done):
        nxl = sample_next(model.lm_head(h)).tolist()                        # one GPU sync per step
        for i in range(Bn):
            if done[i]:
                nxl[i] = IM_END; continue
            was_forced = bool(forced[i])
            if was_forced:
                nxl[i] = forced[i].pop(0)
            t = nxl[i]
            if t == IM_END:
                done[i] = True; continue
            gen[i].append(t)
            if closed[i] and not was_forced:
                nans[i] += 1                                                # counting starts after </think> (or the forced suffix)
                if nans[i] >= ANSWER_CAP:
                    done[i] = True; trunc[i] = True
            if t == THINK_END:
                closed[i] = True
            if not closed[i]:
                nthink[i] += 1
                if nthink[i] >= THINK_CAP and not forced[i]:
                    forced[i] = list(FORCE); closed[i] = True
            if len(gen[i]) >= TURN_TOKENS:
                done[i] = True; trunc[i] = True
        if all(done):
            break
        h = static_step(torch.tensor(nxl, device=DEV), pads, L, step, cache, base, rows_d); step += 1
    del cache, base, h
    torch.cuda.empty_cache()
    return gen, trunc


def process(r, gen, trunc):
    text = tok.decode(gen); answer = text.split("</think>")[-1] if "</think>" in text else ""   # unclosed thinking is not an answer
    cmds = []
    for m in TC.finditer(answer):
        try:
            c = json.loads(m.group(1)); assert c.get("name") == "bash" and isinstance(c["arguments"]["command"], str)
            cmds.append(c["arguments"]["command"])
        except Exception:                                               # noqa: BLE001
            r["malformed"] += 1
    r["ids"] += gen
    if not cmds:
        r["turns"].append(dict(text=text[-2000:], calls=[]))
        if r["nudges"] < MAX_NUDGES and not trunc:
            r["nudges"] += 1; r["ids"] += tok.encode(NUDGE, add_special_tokens=False); return
        r["stop"] = "token_limit" if trunc else ("malformed" if "<tool_call>" in answer else "reply"); return
    outs = [sh(c, r["cwd"])[0] for c in cmds[:MAX_CALLS - r["calls"]]]
    r["calls"] += len(outs)
    r["turns"].append(dict(text=text[-2000:], calls=[dict(cmd=c, out=o[:600]) for c, o in zip(cmds, outs)]))
    if r["calls"] >= MAX_CALLS:
        r["stop"] = "budget"; return
    r["ids"] += tok.encode("<|im_end|>\n<|im_start|>user" + "".join("\n<tool_response>\n" + o + "\n</tool_response>" for o in outs)
                           + "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)


def finish(r):
    ev = r["cwd"] + "_eval"; trusted(r["b"], r["cwd"], ev)
    res = dict(tid=r["b"]["tid"], dom=r["b"]["dom"], cond=r["cond"], sample=r["sample"], stop=r["stop"], n_calls=r["calls"],
               nudges=r["nudges"], malformed=r["malformed"], tokens=len(r["ids"]) - r["n0"], goal_met=goal_met(r["b"]["goal"], ev),
               fact_applied=fact_ok(r["b"]["fact"], ev), turns=r["turns"])
    shutil.rmtree(ev, ignore_errors=True); shutil.rmtree(r["cwd"], ignore_errors=True)
    return res


queue = [(b, c, s) for s in range(SAMPLES) for b in B for c in CONDS]
free = torch.cuda.mem_get_info()[0]
BUDGET = 0.86 * free                                                      # ~90% of the 80 GB card with the model weights
ACT_PER_TOKEN = 120_000                                                   # prefill activations + hook clones per token (bytes, generous)


def fits(Bn, L):
    """memory of one microbatch: KV cache for prompt + one turn, prefill activations, the [B,1,L,L] mask."""
    return Bn * (L + TURN_TOKENS) * KV_BYTES + Bn * L * ACT_PER_TOKEN + Bn * L * L <= BUDGET


def microbatches(runs):
    out, cur = [], []
    for r in sorted(runs, key=lambda r: len(r["ids"])):
        if cur and not fits(len(cur) + 1, len(r["ids"])):
            out.append(cur); cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


print(f"free {free / 2 ** 30:.1f} GiB, budget {BUDGET / 2 ** 30:.1f} GiB, KV {KV_BYTES} bytes per token; {len(queue)} runs", flush=True)
assert len(FORCE) <= 4
active, results, rnd = [], [], 0
pool = ThreadPoolExecutor(16)
while queue or active:
    while queue:                                                          # admit new runs while everything fits in one microbatch
        cand = new_run(*queue[0])
        if active and not fits(len(active) + 1, max(len(r["ids"]) for r in active + [cand])):
            shutil.rmtree(cand["cwd"], ignore_errors=True); break
        active.append(cand); queue.pop(0)
    t1 = time.time(); nb = 0
    for mb in microbatches(active):                                       # grown runs may need several microbatches
        gens, truncs = run_round(mb); nb += 1
        list(pool.map(lambda x: process(*x), zip(mb, gens, truncs)))
    gens = active
    results += list(pool.map(finish, [r for r in active if r["stop"]]))
    active = [r for r in active if not r["stop"]]; rnd += 1
    used = torch.cuda.max_memory_allocated() / 2 ** 30; torch.cuda.reset_peak_memory_stats()
    print(f"round {rnd}: {len(gens)} runs in {nb} microbatch(es), {time.time() - t1:.0f}s, peak {used:.1f} GiB, done {len(results)}/{len(CONDS) * len(B) * SAMPLES}, "
          f"total {(time.time() - T0) / 60:.0f} min", flush=True)
    json.dump(dict(versions=VERSIONS, check=CHECK, conds=CONDS, samples=SAMPLES, think_cap=THINK_CAP, runs=results), open(OUT + "goal4_colab.json", "w"))
print("done", round((time.time() - T0) / 60), "min", flush=True)
