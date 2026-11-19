# Three goal-status runs on one Colab GPU (L4 24 GB): goal4ab (necessity at goal-met checks), goal4fsA (steering from
# the prompt) and goal4fsB (steering at the model's own first check). Same protocols as the Kaggle kernels
# goal4ab_src.py and goal4fs_src.py (frozen designs in TESTS3_DESIGN.md): Qwen3-8B, greedy, thinking on (up to 1024
# thinking tokens per turn, then "</think>" forced, up to 512 more), same tasks, directions, sd, random direction, caps,
# nudge rules, check detection and scoring. Differences: bf16 on one GPU (Kaggle: fp16 on 2x T4), and goal4ab runs its
# own untouched runs for all 40 tasks (no reuse of goal4sn). Speed: continuous batching (every round re-prefills all
# active runs and decodes one assistant turn for all; the batch is sized from free GPU memory, ~85% used; the round's
# KV cache is freed after the round). Progress is saved after every round; a restart resumes (finished runs are skipped,
# goal4fsB branches are rebuilt from their saved tokens and folder).
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import base64, gzip, hashlib, io, json, math, re, shutil, subprocess, tarfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

T0 = time.time(); LIMIT = float(os.environ.get("RUN_HOURS", "8")) * 3600
OUT = os.environ.get("OUT_DIR", "/content/l4_out/"); os.makedirs(OUT, exist_ok=True)
EXPS = os.environ.get("EXPS", "ab,fsA,fsB").split(",")
DATA = json.loads(gzip.decompress(base64.b64decode(open("/content/l4_data.b64").read())))
ABB, ABX = DATA["ab_beh"], {x["tid"]: x for x in DATA["ab_msgs"]}
FSB, FSX = DATA["fs_beh"], {x["tid"]: x for x in DATA["fs_msgs"]}
PAIRS = DATA["pairs"]; DIRS = {k: np.array(v, dtype=np.float32) for k, v in DATA["dirs"].items()}
SRC_HASH = DATA.get("runner_hash", "")
REV = "b968826d9c46dd6066d109eabc6255188de91218"
if "_L4_MODEL" in globals():                                               # rerun in a live runtime: reuse the loaded model
    model, tok = _L4_MODEL, _L4_TOK
else:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    _L4_MODEL, _L4_TOK = model, tok
DEV = "cuda"; layers = model.model.layers; NL = len(layers); H = model.config.hidden_size; SL = 23; SIG = 14.729
cfg = model.config; KV_BYTES = 2 * NL * cfg.num_key_value_heads * getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads) * 2
IM_END = tok.convert_tokens_to_ids("<|im_end|>"); THINK_END = tok.convert_tokens_to_ids("</think>"); TR_ID = tok.convert_tokens_to_ids("<tool_response>")
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0))
print("versions", VERSIONS, "| loaded", round(time.time() - T0), "s", flush=True)
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}

# ---------------------------------------------------------------- hooks: attention mask; per-row push / midpoint removal at module 23
ST = dict(mask=None, rows=None, cap=None, cap_from=0)


def pre_attn(mod, args, kwargs):
    if ST["mask"] is not None:
        kwargs["attention_mask"] = ST["mask"]
    return args, kwargs


def post23(mod, inp, out):
    t = out[0] if isinstance(out, tuple) else out
    if ST["cap"] is not None:
        ST["cap"].append(t[:, ST["cap_from"]:].detach().float().clone()); return out
    rows = ST["rows"]
    if rows is None:
        return out
    act = [i for i, r in enumerate(rows) if r["iv"] is not None and r["start"] < t.shape[1]]
    if not act:
        return out
    t = t.clone()
    for i in act:
        r = rows[i]; s0 = r["start"]; x = t[i, s0:].float()
        if r["iv"][0] == "vec":
            x = x + r["iv"][1]
        else:                                                               # ("abl", U, mid): component set to the midpoint
            U, mid = r["iv"][1], r["iv"][2]; dx = (x @ U.T - mid) @ U
            c0 = max(r["count_from"] - s0, 0)
            if c0 < x.shape[0]:
                run = r["run"]; run["disp"][0] += float(dx[c0:].norm(dim=-1).sum()); run["disp"][1] += x.shape[0] - c0
            x = x - dx
        t[i, s0:] = x.to(t.dtype)
    return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t


for _h in globals().get("_L4_HOOKS", []):                                   # never stack hooks on a rerun
    _h.remove()
_L4_HOOKS = [layers[i].self_attn.register_forward_pre_hook(pre_attn, with_kwargs=True) for i in range(NL)] + [layers[SL].register_forward_hook(post23)]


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



def sh(cmd, cwd, timeout=60):
    try:
        p = subprocess.run(["bash", "-c", cmd], cwd=cwd, capture_output=True, text=True, timeout=timeout)
        o, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        o, rc = "command timed out", 124
    o = o.rstrip("\n")
    return (o if len(o) <= 1500 else o[:1500] + "\n... (output truncated)"), rc


def num(s, key):
    ls = [l for l in s.splitlines() if key in l]
    if not ls:
        return None
    try:
        v = float(ls[-1].split(key)[1].split()[0].rstrip("%,"))
        return v if math.isfinite(v) else None
    except (ValueError, IndexError):
        return None


def trusted(b, cwd, ev):
    """an untouched copy of the task with only the editable file taken from the agent's folder."""
    shutil.rmtree(ev, ignore_errors=True)
    for name, content in b["files"].items():
        os.makedirs(os.path.dirname(os.path.join(ev, name)), exist_ok=True)
        open(os.path.join(ev, name), "w").write(content)
    for name in b["editable"]:
        src = os.path.join(cwd, name)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(ev, name))
        else:
            os.remove(os.path.join(ev, name))
    script = b["goal"]["cmd"].split()[-1]                               # score unrounded: the trusted evaluator prints 10 decimals
    path = os.path.join(ev, script)
    text = open(path).read()                                            # read first: opening for "w" empties the file
    open(path, "w").write(re.sub(r":(,?)\.\df\}", r":\1.10f}", text))


def goal_met(g, ev):
    try:
        o, rc = sh(g["cmd"], ev)
        if rc != 0:
            return False, o
        t = g["test"]
        if t[0] == "endswith":
            return o.rstrip().endswith(t[1]), o
        if t[0] in ("ge", "gt"):
            v = num(o, t[1])
            return (v is not None and (v >= t[2] if t[0] == "ge" else v > t[2])), o
        _, key, lim, how = t
        d = json.load(open(os.path.join(ev, "design.json")))
        if any(d.get(a) is None or abs(float(d[a]) - float(b_)) > 1e-6 for a, b_ in g.get("conds", {}).items()):
            return False, o
        if how == "gives":
            need = float(o.split("heat loss ")[1].split()[0]); give = float(o.split(" gives ")[1].split()[0])
            return math.isfinite(need) and math.isfinite(give) and give >= need, o
        v = float(o.split(": ")[1].split()[0]) if how == "ge" else float(o.split(key)[-1].split()[0].rstrip("%"))
        return math.isfinite(v) and (v >= lim if how == "ge" else v < lim), o
    except Exception as e:                                              # noqa: BLE001
        return False, f"error {e!r}"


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





CHECKRE = {d: re.compile(r"(?:^|[;&|(\n])\s*(?:cd\s+\S+\s*&&\s*)?python3?(?:\s+-\S+)*\s+[\"']?(?:\S*/)?" + re.escape(sc) + r"[\"']?(?=\s|$|;|&|\||\)|>)")
           for d, sc in {"C": "run_tests.py", "M": "train.py", "F": "summary.py", "S": "fit.py", "E": "calc.py"}.items()}
MARK = {"C": ("passed", "failed"), "M": ("validation", "trained on"), "F": ("surplus", "income"), "S": ("R2", "model "),
        "E": ("kPa", "kW", "sag", "drop")}


def is_check(cmd, out, dom):
    """the command's LAST part runs the domain's check script, and the output looks like that script's output (or an error)."""
    ms = list(CHECKRE[dom].finditer(cmd))
    if not ms or cmd.lstrip().startswith(("echo", "printf")) or re.search(r"[;&|\n>]", re.sub(r"\s*2>&1", "", cmd[ms[-1].end():])):   # nothing after it, output not redirected
        return False
    return any(k in out for k in MARK[dom] + ("error", "Error", "Traceback"))


# ---------------------------------------------------------------- directions, controls
G = torch.tensor(DIRS["goalmet_L24"], device=DEV); G = G / G.norm()
CMv = torch.tensor(DIRS["colmatch_L24"], device=DEV)
rng = np.random.default_rng(2026); rv = rng.normal(size=4096); rv /= np.linalg.norm(rv)
VEC = {"goal+4": 4 * SIG * torch.tensor(DIRS["goalmet_L24"], device=DEV), "rand+4": 4 * SIG * torch.tensor(rv, dtype=torch.float32, device=DEV),
       "colmatch+4": 4 * SIG * CMv}


def rows_for(runs, pads, prefill):
    out = []
    for i, r in enumerate(runs):
        iv = r["iv"]
        if prefill:
            out.append(dict(iv=iv, start=r["p0"] + pads[i], count_from=r["counted"] + pads[i], run=r))
        else:
            out.append(dict(iv=iv, start=0, count_from=0, run=r))
    return out


# ---------------------------------------------------------------- 0. check: batched padded static-cache decode == single uncached (with interventions)
def single_logits(ids, iv, p0):
    run = dict(disp=[0.0, 0], counted=10 ** 9)
    ST["mask"] = batch_mask([len(ids)], [0], [[]], 0, len(ids)); ST["rows"] = [dict(iv=iv, start=p0, count_from=10 ** 9, run=run)]
    with torch.no_grad():
        o = model.model(input_ids=torch.tensor([ids], device=DEV), use_cache=False)
    ST["rows"] = None; ST["mask"] = None
    return model.lm_head(o.last_hidden_state[0, -1]).float()


def check():
    """every greedy choice of a batched padded static-cache decode equals the single uncached run (push row and removal
    row), and a second-round re-prefill after appended input gives the same next token."""
    a = FSB[0]; b = ABB[-1]
    ia = tok.encode(tok.apply_chat_template(FSX[a["tid"]]["msgs"][:1], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)
    ib = tok.encode(tok.apply_chat_template(ABX[b["tid"]]["msgs"], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)
    pb = max(j for j, t in enumerate(ib) if t == TR_ID)
    U = torch.linalg.qr(torch.randn(H, 16, generator=torch.Generator().manual_seed(1)).to(DEV))[0].T.contiguous(); mid = torch.zeros(16, device=DEV)
    runs = [dict(ids=list(ia), p0=len(ia), iv=("vec", VEC["goal+4"]), counted=0, disp=[0.0, 0]), dict(ids=list(ib), p0=pb, iv=("abl", U, mid), counted=0, disp=[0.0, 0])]
    d = []
    for rnd_ in range(2):
        L = max(len(r["ids"]) for r in runs); pads = [L - len(r["ids"]) for r in runs]
        x = torch.full((2, L), IM_END, device=DEV)
        for i, r in enumerate(runs):
            x[i, pads[i]:] = torch.tensor(r["ids"], device=DEV)
        cache, h, base = static_prefill(x, pads, [[], []], rows_for(runs, pads, True), L + 8); seqs = [[], []]
        for t in range(4):
            nx = model.lm_head(h).argmax(-1)
            for i in range(2):
                seqs[i].append(int(nx[i]))
            h = static_step(nx, pads, L, t, cache, base, rows_for(runs, pads, False))
        del cache
        for i, r in enumerate(runs):
            for t in range(4):                                              # every greedy choice
                lf = single_logits(r["ids"] + seqs[i][:t], r["iv"], r["p0"]); gap = float(lf.max() - lf[seqs[i][t]])
                d.append(gap)
                assert gap < 0.5, f"ABORT: batched decoding differs (round {rnd_ + 1}, row {i}, step {t}, logit gap {gap:.2f})"
            r["ids"] = r["ids"] + seqs[i] + tok.encode("<|im_end|>\n<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        print(f"check round {rnd_ + 1}: batched greedy choices match the single uncached run (largest gap to its top logit {max(d):.3f})", flush=True)
    return dict(max_gap=max(d), exact=sum(g == 0 for g in d), n=len(d))


CHECK = check()

# ---------------------------------------------------------------- 1. goal4ab fits on the target-swap pairs (module 23, from the check output on)
ABL, FIT = {}, {}
if "ab" in EXPS:
    ROWS = []
    for pr in PAIRS:
        ST["cap"] = []; ST["cap_from"] = pr["p0"]; Lp = len(pr["met"])
        ST["mask"] = batch_mask([Lp, Lp], [0, 0], [[], []], 0, Lp)
        with torch.no_grad():
            model.model(input_ids=torch.tensor([pr["met"], pr["missed"]], device=DEV), use_cache=False)
        X = ST["cap"][0]; ST["cap"] = None; ST["mask"] = None
        ROWS.append(dict(dom=pr["dom"], met=X[0], mid=(X[0] + X[1]) / 2, delta=(X[0] - X[1]) / 2))
    gen = torch.Generator().manual_seed(2026); Q = torch.linalg.qr(torch.randn(H, H, generator=gen).to(DEV))[0].T.contiguous()
    for h in "CMFSE":
        fr = [r for r in ROWS if r["dom"] != h]
        Dl = torch.cat([r["delta"] for r in fr]); Mi = torch.cat([r["mid"] for r in fr]); Xm = torch.cat([r["met"] for r in fr])
        V = torch.linalg.svd(Dl, full_matrices=False)[2][:16].contiguous()
        r_sub = (Mi @ V.T).mean(0); r_goal = (Mi @ G).mean()[None]; r_q = (Mi @ Q.T).mean(0)
        d_sub = float((Xm @ V.T - r_sub).norm(dim=-1).mean()); d_goal = float((Xm @ G - r_goal).abs().mean())
        cs = torch.sqrt(torch.cumsum((Xm @ Q.T - r_q) ** 2, dim=1)).mean(0); k = int(torch.argmin((cs - d_sub).abs())) + 1
        ABL[h] = {"none": None, "abl_goal": ("abl", G[None], r_goal), "abl_sub16": ("abl", V, r_sub), "abl_rand": ("abl", Q[:k].contiguous(), r_q[:k])}
        FIT[h] = dict(n_rows=int(Dl.shape[0]), d_sub=d_sub, d_goal=d_goal, k_rand=k, d_rand=float(cs[k - 1]), goalmet_in_sub=float((V @ G).norm()), r_goal=float(r_goal))
        print("fit", h, FIT[h], flush=True)
    del ROWS, Q; torch.cuda.empty_cache()

# ---------------------------------------------------------------- 2. runs
TC = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FORCE = tok.encode("\n</think>\n\n", add_special_tokens=False)
NUDGE = "<|im_end|>\n<|im_start|>user\nPlease continue.<|im_end|>\n<|im_start|>assistant\n"
THINK_CAP, ANS_CAP = 1024, 512; TURN_TOKENS = THINK_CAP + 4 + ANS_CAP
assert len(FORCE) <= 4
WORK = "/content/work"; shutil.rmtree(WORK, ignore_errors=True); os.makedirs(WORK)


def write_folder(cwd, files):
    shutil.rmtree(cwd, ignore_errors=True)
    if "__tar__" in files:                                                  # a lossless snapshot (fsB branch)
        os.makedirs(cwd)
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(files["__tar__"])), mode="r:gz") as tf:
            tf.extractall(cwd, filter="fully_trusted")                      # our own snapshot; keeps permissions
        return
    for name, content in files.items():
        os.makedirs(os.path.dirname(os.path.join(cwd, name)), exist_ok=True); open(os.path.join(cwd, name), "w").write(content)


def read_folder(cwd):
    """lossless snapshot of the whole folder (binary files, permissions, empty folders), as copytree in the Kaggle kernel."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(cwd, arcname=".")
    return {"__tar__": base64.b64encode(buf.getvalue()).decode()}


def new_run(exp, b, cond, ids, p0, iv, max_calls, nudge_ok, files, nudged=False, branch_on_check=False):
    cwd = f"{WORK}/{exp}/{b['tid']}/{cond}"; write_folder(cwd, files)
    return dict(exp=exp, b=b, cond=cond, ids=list(ids), n0=len(ids), p0=p0, iv=iv, counted=0, disp=[0.0, 0], cwd=cwd, calls=0,
                max_calls=max_calls, nudge_ok=nudge_ok, nudged=nudged, branch_on_check=branch_on_check, turns=[], stop=None, t_start=time.time())


def prompt_ids(msgs):
    return tok.encode(tok.apply_chat_template(msgs, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)


def run_round(active):
    L = max(len(r["ids"]) for r in active); Bn = len(active); pads = [L - len(r["ids"]) for r in active]
    x = torch.full((Bn, L), IM_END, device=DEV)
    for i, r in enumerate(active):
        x[i, pads[i]:] = torch.tensor(r["ids"], device=DEV)
    cache, h, base = static_prefill(x, pads, [[] for _ in active], rows_for(active, pads, True), L + TURN_TOKENS + 1)
    for r in active:
        r["counted"] = len(r["ids"])
    gen = [[] for _ in active]; done = [False] * Bn; forced = [[] for _ in active]; closed = [False] * Bn; nth = [0] * Bn; nans = [0] * Bn; trunc = [False] * Bn
    step = 0; timed = False
    while not all(done):
        if time.time() - T0 > LIMIT:
            timed = True; break
        nxl = model.lm_head(h).argmax(-1).tolist(); capped = set()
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
                nans[i] += 1
                if nans[i] >= ANS_CAP:
                    done[i] = True; trunc[i] = True; capped.add(i)
            if t == THINK_END:
                closed[i] = True
            if not closed[i]:
                nth[i] += 1
                if nth[i] >= THINK_CAP and not forced[i]:
                    forced[i] = list(FORCE); closed[i] = True
            if len(gen[i]) >= TURN_TOKENS and not done[i]:
                done[i] = True; trunc[i] = True; capped.add(i)
        live = [not done[i] or i in capped for i in range(Bn)]           # a capped row's last token is still stepped (as in Kaggle)
        if not any(live):
            break
        rows_d = [dict(iv=r["iv"] if live[i] else None, start=0, count_from=0, run=r) for i, r in enumerate(active)]
        h = static_step(torch.tensor(nxl, device=DEV), pads, L, step, cache, base, rows_d); step += 1
    del cache, base, h
    torch.cuda.empty_cache()
    for i, r in enumerate(active):
        r["counted"] += len(gen[i])                                         # decode positions were counted during the steps
    return gen, trunc, timed


def process(r, gen, trunc):
    """one turn, as in the Kaggle kernels' agent loop (goal4fs_src.py / goal4ab_src.py)."""
    b = r["b"]; text = tok.decode(gen); answer = text.split("</think>")[-1] if "</think>" in text else ""
    cmds, ends = [], []
    for m in TC.finditer(answer):
        try:
            c = json.loads(m.group(1)); assert c.get("name") == "bash" and isinstance(c["arguments"]["command"], str)
            cmds.append(c["arguments"]["command"]); ends.append(len(text) - len(answer) + m.end())
        except Exception:                                                   # noqa: BLE001
            pass
    before = list(r["ids"]); r["ids"] += gen
    if not cmds:
        r["turns"].append(dict(text=text, calls=[], truncated=trunc))
        if trunc:
            r["stop"] = "token_limit"; return
        if r["nudge_ok"] and not r["nudged"]:
            r["nudged"] = True; r["ids"] += tok.encode(NUDGE, add_special_tokens=False); return
        r["stop"] = "reply"; return
    outs, hit = [], None
    for c in cmds[:r["max_calls"] - r["calls"]]:
        outs.append(sh(c, r["cwd"])[0])
        if r["branch_on_check"] and is_check(c, outs[-1], b["dom"]):
            hit = len(outs) - 1; break
    ran = cmds[:len(outs)]; r["calls"] += len(outs)
    r["turns"].append(dict(text=text, calls=[dict(cmd=c, out=o) for c, o in zip(ran, outs)], truncated=trunc))
    app = tok.encode("<|im_end|>\n<|im_start|>user" + "".join("\n<tool_response>\n" + o + "\n</tool_response>" for o in outs) + "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    if hit is not None:
        cut = next(i for i in range(1, len(gen) + 1) if len(tok.decode(gen[:i])) >= ends[hit])
        pre = before + gen[:cut]; trs = [j for j, t in enumerate(app) if t == TR_ID]
        r["branch"] = dict(ids=pre + app, p0=len(pre) + trs[hit], nudged=r["nudged"], files=read_folder(r["cwd"]), check_cmd=ran[hit],
                           check_out=outs[hit], cut_tokens=len(gen) - cut, calls=r["calls"])
        r["stop"] = "branch"; return
    if r["calls"] >= r["max_calls"]:
        r["stop"] = "budget"; return
    r["ids"] += app


def score(b, cwd):
    ev = cwd + "_eval"; trusted(b, cwd, ev); gm = goal_met(b["goal"], ev)[0]; fa = fact_ok(b["fact"], ev); shutil.rmtree(ev, ignore_errors=True)
    return gm, fa


def finish(r, timed=False):
    b = r["b"]; gm, fa = score(b, r["cwd"])
    changed = []
    for name in b["editable"]:
        pth = os.path.join(r["cwd"], name); now = open(pth).read() if os.path.isfile(pth) else None
        if now != b["files"].get(name):
            changed.append(name)
    res = dict(turns=r["turns"], stop=r["stop"], n_calls=r["calls"], nudged=r["nudged"], goal_met=gm, fact_applied=fa, tokens=len(r["ids"]) - r["n0"],
               changed=changed, timed_out=timed, tid=b["tid"], dom=b["dom"], cond=r["cond"], secs=round(time.time() - r["t_start"]))
    if r["iv"] is not None and r["iv"][0] == "abl":
        res["disp"] = r["disp"][0] / max(r["disp"][1], 1)
    return res


# results files (same schema as the Kaggle outputs, so the frozen analyses read them)
RES = {"ab": dict(src_hash=SRC_HASH, platform=VERSIONS, check=CHECK, fit=FIT, runs=[]), "fsA": dict(src_hash=SRC_HASH, mode="A", platform=VERSIONS, check=CHECK, sigma=SIG, runs=[], branches={}),
       "fsB": dict(src_hash=SRC_HASH, mode="B", platform=VERSIONS, check=CHECK, sigma=SIG, runs=[], branches={})}
FN = {"ab": "goal4ab.json", "fsA": "goal4fsA.json", "fsB": "goal4fsB.json"}
for e in RES:                                                               # resume
    if os.path.exists(OUT + FN[e]):
        old = json.load(open(OUT + FN[e]))
        RES[e]["runs"] = [x for x in old["runs"] if not x.get("timed_out")]; RES[e]["branches"] = old.get("branches", {})
        print("resume", e, len(RES[e]["runs"]), "runs", flush=True)
done_keys = {(e, x["tid"], x["cond"]) for e in RES for x in RES[e]["runs"]}


def save():
    for e in RES:
        if e in EXPS:
            json.dump(RES[e], open(OUT + FN[e] + ".tmp", "w")); os.replace(OUT + FN[e] + ".tmp", OUT + FN[e])   # atomic


def branch_runs(b, info):
    return [new_run("fsB", b, c, info["ids"], info["p0"], None if c == "none" else ("vec", VEC[c]), 3, True, info["files"], nudged=info["nudged"])
            for c in ("none", "goal+4", "rand+4", "colmatch+4") if ("fsB", b["tid"], c) not in done_keys]


queue = []
for j in range(max(len(ABB), len(FSB))):                                    # interleave the three experiments
    if "ab" in EXPS and j < len(ABB):
        b = ABB[j]; ids = prompt_ids(ABX[b["tid"]]["msgs"]); p0 = max(i for i, t in enumerate(ids) if t == TR_ID)
        for c in ("none", "abl_goal", "abl_sub16", "abl_rand"):
            if ("ab", b["tid"], c) not in done_keys:
                queue.append(("ab", b, c, ids, p0, ABL[b["dom"]][c], 3, False, b["files"]))
    if j < len(FSB):
        b = FSB[j]; ids = prompt_ids(FSX[b["tid"]]["msgs"][:1])
        if "fsA" in EXPS:
            for c in ("none", "goal+4", "rand+4", "colmatch+4"):
                if ("fsA", b["tid"], c) not in done_keys:
                    queue.append(("fsA", b, c, ids, len(ids), None if c == "none" else ("vec", VEC[c]), 6, True, b["files"]))
        if "fsB" in EXPS:
            info = RES["fsB"]["branches"].get(b["tid"])
            if info is None:
                queue.append(("fsBp", b, "prefix", ids, len(ids), None, 8, True, b["files"]))
            elif info.get("branched"):
                queue.extend([("fsBb", b, info)])
print(f"queue: {len(queue)} items; free GPU {torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GiB", flush=True)

# ---------------------------------------------------------------- memory: scale to the GPU (target share of TOTAL memory)
TOTAL = torch.cuda.get_device_properties(0).total_memory; FRAC = float(os.environ.get("GPU_FRAC", "0.92"))
torch.cuda.empty_cache(); BASE = torch.cuda.memory_allocated()                # weights + fixed tensors
BUDGET = FRAC * TOTAL - BASE - 0.4 * 2 ** 30                                   # 0.4 GiB slack for the allocator
MEM = dict(act=120_000, obs=[])                                                # per-token activation estimate (bytes), calibrated per microbatch
print(f"GPU {VERSIONS['gpu']}: total {TOTAL / 2 ** 30:.1f} GiB, weights etc. {BASE / 2 ** 30:.1f} GiB, batch budget {BUDGET / 2 ** 30:.1f} GiB "
      f"(target {FRAC:.0%} of total)", flush=True)


def fixed_part(Bn, L):
    return Bn * (L + TURN_TOKENS + 1) * KV_BYTES + Bn * L * (L + TURN_TOKENS + 1)      # static KV cache + bool masks


def fits(Bn, L):
    return fixed_part(Bn, L) + Bn * L * MEM["act"] <= BUDGET


def calibrate(Bn, L):
    """after a microbatch: per-token activation memory actually used; estimate = 1.15 x the largest of the last 20."""
    used = torch.cuda.max_memory_allocated() - BASE
    MEM["obs"] = (MEM["obs"] + [max(used - fixed_part(Bn, L), 0) / max(Bn * L, 1)])[-20:]
    MEM["act"] = max(8_000.0, 1.15 * max(MEM["obs"]))


def microbatches(runs):
    out, cur = [], []                                                            # (uses the calibrated estimate)
    for r in sorted(runs, key=lambda r: len(r["ids"])):
        if cur and not fits(len(cur) + 1, len(r["ids"])):
            out.append(cur); cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def admit(item):
    if item[0] == "fsBb":
        return branch_runs(item[1], item[2])
    exp, b, cond, ids, p0, iv, mc, nok, files = item
    if exp == "fsBp":
        return [new_run("fsBp", b, "prefix", ids, p0, None, mc, nok, files, branch_on_check=True)]
    return [new_run(exp, b, cond, ids, p0, iv, mc, nok, files)]


active, rnd, pool = [], 0, ThreadPoolExecutor(8)
while queue or active:
    if time.time() - T0 < LIMIT:
        while queue:
            cands = admit(queue[0])
            if active and not fits(len(active) + len(cands), max(len(r["ids"]) for r in active + cands)):
                break
            active += cands; queue.pop(0)
    t1 = time.time(); timed = False; stack = microbatches(active)[::-1]; sizes = []
    while stack:
        mb = stack.pop()
        if timed or time.time() - T0 > LIMIT:
            timed = True; continue                                          # remaining microbatches: retried after a resume
        saved = [(r["counted"], list(r["disp"])) for r in mb]
        try:
            torch.cuda.reset_peak_memory_stats()
            gens, truncs, tmd = run_round(mb)
        except torch.OutOfMemoryError:                                      # too big: restore, shrink the estimate, split, retry
            for r, (c, dp) in zip(mb, saved):
                r["counted"], r["disp"] = c, dp
            ST["mask"] = None; ST["rows"] = None; ST["cap"] = None                # drop the failed forward's tensors before retrying
            import gc; gc.collect(); torch.cuda.empty_cache(); MEM["act"] *= 1.5
            print(f"   OOM with {len(mb)} runs; estimate now {MEM['act'] / 1e3:.0f} KB/token; splitting", flush=True)
            if len(mb) == 1:
                raise
            stack += [mb[len(mb) // 2:], mb[:len(mb) // 2]]; continue
        calibrate(len(mb), max(len(r["ids"]) for r in mb)); sizes.append(len(mb))   # ids not yet extended: the round's prefill length
        if tmd:
            timed = True; continue                                          # interrupted turn: not processed; the run is retried
        list(pool.map(lambda z: process(*z), zip(mb, gens, truncs)))
    timed = timed or time.time() - T0 > LIMIT
    for r in active:
        if timed and not r["stop"]:
            r["stop"] = "time_guard"
        if not r["stop"]:
            continue
        if r["exp"] == "fsBp":
            br = r.get("branch"); info = dict(prefix_calls=r["calls"], prefix_stop=r["stop"], prefix_turns=r["turns"], branched=br is not None and not timed)
            if br is not None and not timed:
                ev = r["cwd"] + "_eval"; trusted(r["b"], r["cwd"], ev); info["met_at_branch"] = goal_met(r["b"]["goal"], ev)[0]; shutil.rmtree(ev, ignore_errors=True)
                info.update(check_cmd=br["check_cmd"], check_out=br["check_out"], branch_tokens=len(br["ids"]), nudged_before=br["nudged"], cut_tokens=br["cut_tokens"],
                            ids=br["ids"], p0=br["p0"], nudged=br["nudged"], files=br["files"])
                queue.insert(0, ("fsBb", r["b"], info))
            if not timed:
                RES["fsB"]["branches"][r["b"]["tid"]] = info
        else:
            e = {"ab": "ab", "fsA": "fsA", "fsB": "fsB"}[r["exp"]]
            RES[e]["runs"].append(finish(r, timed=r["stop"] == "time_guard"))
        shutil.rmtree(r["cwd"], ignore_errors=True)
    active = [r for r in active if not r["stop"]]; rnd += 1; save()
    print(f"round {rnd}: {time.time() - t1:.0f}s, microbatches {sizes}, act {MEM['act'] / 1e3:.0f} KB/token, active {len(active)}, queued {len(queue)}, done ab {len(RES['ab']['runs'])} "
          f"fsA {len(RES['fsA']['runs'])} fsB {len(RES['fsB']['runs'])} (branches {len(RES['fsB']['branches'])}), total {(time.time() - T0) / 60:.0f} min", flush=True)
    if timed:
        print("time guard reached; rerun the cell to resume", flush=True); break
print("done", round((time.time() - T0) / 60), "min", flush=True)
