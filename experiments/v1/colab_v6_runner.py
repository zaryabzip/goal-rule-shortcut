# v6 goal directions on real tasks: one Colab notebook; stages run in order and resume from Drive.
#   extract      one forward pass per written story (264): residual stream at layers 18/24/30 (outputs of modules 17/23/29)
#                at the decision, evidence and pre-branch tokens, and the log-odds of <tool_call> next
#   directions   d_W, d_R, d (frozen rules in v6_analysis.py, build tasks only), scale S, random and old directions, read-outs
#   then, for each thinking mode (off, then on; the directions are built with thinking off):
#   untouched_M    the model's own runs on the 12 held-out tasks (broad request), 2 repeats; readiness; read-outs of every
#                  direction at every natural boundary of those runs
#   steer_prompt_M steering from the last prompt token onwards (so the first generated token is affected)
#   steer_branch_M steering from natural states found in that mode's untouched runs (work remaining / wrong result / done)
# Generation: own sampling loop (Qwen3 sampling: T 0.6, top-p 0.95, top-k 20); a batch keeps its KV cache until half its rows
# have finished their turn while other runs wait (or CHUNK tokens), then it is rebuilt with waiting runs; finished turns run
# their commands and evaluation in background threads while the GPU keeps generating. One random
# stream per run, seeded by (task, repeat or state, turn) and shared across conditions (paired draws), kept across chunks.
# Memory: batches sized to use up to GPU_FRAC (0.95) of the GPU (measured per-token cost; OOM split and retry).
# Sandbox: bubblewrap (read-only system, no network, /content /tmp /root hidden, project shown as /workspace/project,
# resource limits, bounded output); fails closed. Resume: finished runs and unfinished runs' states saved every round.
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import base64, gzip, hashlib, json, math, random, re, selectors, shlex, shutil, signal, stat, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

T0 = time.time()
OUT = os.environ.get("OUT_DIR", "/content/drive/MyDrive/realenv_v6_out/"); os.makedirs(OUT, exist_ok=True)
STAGES = os.environ.get("STAGES", "extract,directions,untouched_off,steer_prompt_off,steer_branch_off,untouched_on,steer_prompt_on,steer_branch_on").split(",")
_VALID = {"extract", "directions"} | {f"{k}_{m}" for k in ("untouched", "steer_prompt", "steer_branch") for m in ("off", "on")}
assert set(STAGES) <= _VALID, f"unknown stage names: {sorted(set(STAGES) - _VALID)}"
LIMIT = float(os.environ.get("RUN_HOURS", "10")) * 3600
GPU_FRAC = float(os.environ.get("GPU_FRAC", "0.95"))
DATA_TXT = open(os.environ.get("DATA_FILE", "/content/v6_data.b64")).read()
DATA = json.loads(gzip.decompress(base64.b64decode(DATA_TXT)))
SET, PROJ, OWN = DATA["set"], DATA["projects"], DATA["own"]
exec(DATA["analysis_src"])                                             # build_directions, profile, tool_logodds_checks, boot, unit
_ns = {}; exec(DATA["own_eval_src"], _ns); own_evaluate, step1_path = _ns["evaluate"], _ns["step1_path"]
REV = "b968826d9c46dd6066d109eabc6255188de91218"
BASH_TOOL = DATA["bash_tool"]
SAMPLING = {"on": (0.6, 0.95, 20), "off": (0.7, 0.8, 20)}              # Qwen3's recommended sampling per mode (T, top-p, top-k)
TEMP, TOP_P, TOP_K = SAMPLING["on"]
TURN_CAP = {"on": 12288, "off": 2048}                                 # tokens per assistant turn
CHUNK = int(os.environ.get("CHUNK", "2048"))                           # max tokens per chunk before the batch is rebuilt
PREFILL = 4096                                                         # prefill slice length (bounds activation memory)
REFILL_MIN = 64                                                        # a batch is rebuilt early once half its rows are idle
                                                                       # and runs are waiting (after at least this many tokens)
RUN_CMDS, CTX_CAP = int(os.environ.get("RUN_CMDS", "20")), 32000       # commands per own run, context limit
CONT_CMDS, CONT_TOKENS = int(os.environ.get("CONT_CMDS", "3")), 12000  # per branch continuation (counted from the state)
OUT_CAP, OUT_BYTES = 8000, 1_000_000                                   # characters shown to the model / bytes read from a command
DOSE = 2.0                                                             # steering size in units of S (frozen)
CONDS = "none,d+,d-,d_W+,d_R+,old+,rand1+"                             # trimmed by the user (18 Nov): 7 conditions
PROMPT_CONDS = os.environ.get("PROMPT_CONDS", CONDS).split(",")        # a condition is name+sign, optionally a dose in S units
BRANCH_CONDS = os.environ.get("BRANCH_CONDS", CONDS).split(",")        # (e.g. "d+4"); without one, DOSE is used
PROMPT_REPS = {"off": int(os.environ.get("PROMPT_REPS_OFF", "1")), "on": int(os.environ.get("PROMPT_REPS_ON", "1"))}
BRANCH_REPS = int(os.environ.get("BRANCH_REPS", "1"))
STEER_TASKS = os.environ.get("STEER_TASKS", "ready")                    # 'ready' (completed once untouched) or 'all' held-out
BRANCH_KINDS = os.environ.get("BRANCH_KINDS", "")                       # '' = every kind; e.g. 'R_not_done'
STATE_PER = os.environ.get("STATE_PER", "task")                         # 'task' = first state per task and kind; 'run' = per run
SOURCE_DIR = os.environ.get("SOURCE_DIR", "")                           # reuse directions and untouched runs of an earlier run
MEMO = dict(runner=DATA["runner_hash"], data=hashlib.sha256(DATA_TXT.encode()).hexdigest(), run_cmds=RUN_CMDS, cont_cmds=CONT_CMDS,
            prompt_conds=PROMPT_CONDS, branch_conds=BRANCH_CONDS, chunk=CHUNK, prompt_reps=PROMPT_REPS, branch_reps=BRANCH_REPS,
            steer_tasks=STEER_TASKS, branch_kinds=BRANCH_KINDS, state_per=STATE_PER, source=SOURCE_DIR)
if SOURCE_DIR:                                                          # steering-only rerun: copy the inputs it needs (never overwrite)
    src_meta = json.load(open(SOURCE_DIR + "meta.json"))
    assert src_meta.get("set_sha") == DATA["set_sha"] and src_meta.get("old_dirs_sha") == DATA["old_dirs_sha"], \
        "SOURCE_DIR was made from different stories or old directions; refusing to reuse it"
    modes = sorted({st.rsplit("_", 1)[1] for st in STAGES if st.startswith("steer_")})
    need = ["directions.npz"] + [f"untouched_{m}.jsonl" for m in modes]
    for f in need + ["directions_report.json"] + [f"solvability_{m}.json" for m in modes]:
        if os.path.exists(SOURCE_DIR + f) and not os.path.exists(OUT + f):
            shutil.copy(SOURCE_DIR + f, OUT + f)
    for f in need:
        assert os.path.exists(OUT + f), f"SOURCE_DIR {SOURCE_DIR} lacks {f}"
    for m in modes:
        n = sum(1 for l in open(OUT + f"untouched_{m}.jsonl") if l.strip())
        assert n == 24, f"untouched_{m}.jsonl has {n} runs, expected 24 (12 held-out tasks x 2)"


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def read_jsonl(path):
    """rows of a JSONL file; a half-written last line (cut by a disconnect) is dropped and the file repaired."""
    if not os.path.exists(path):
        return []
    good, bad = [], False
    for l in open(path):
        if l.strip():
            try:
                good.append(json.loads(l))
            except json.JSONDecodeError:
                bad = True
    if bad:
        with open(path + ".tmp", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in good)
        os.replace(path + ".tmp", path)
    return good


# ------------------------------------------------------------------ outputs from another version are never mixed in
if os.path.exists(OUT + "meta.json"):
    old_meta = json.load(open(OUT + "meta.json"))
    diff = [k for k in MEMO if old_meta.get("memo", {}).get(k) != MEMO[k]]
    assert not diff or os.environ.get("ALLOW_VERSION_CHANGE") == "1", (
        f"{OUT} holds outputs from a different version or settings ({diff}); use a new OUT_DIR")

# ------------------------------------------------------------------ sandbox (checked before the model loads)
assert shutil.which("bwrap"), "bubblewrap (bwrap) is required: no isolated sandbox, refusing to run agent commands"
os.makedirs("/workspace/project", exist_ok=True)                       # mount point must exist on the read-only root
ENVV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/workspace/project", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TZ": "UTC",
        "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "TERM": "dumb"}
LIMITS = "ulimit -t 120; ulimit -f 2097152; ulimit -v 6291456; "      # CPU s, file size (2 GiB), memory (6 GiB) per command


NETMODE = {"pre": [], "flag": []}                                      # how the network is cut (chosen by the probe below)


def sb(cmd, d, timeout=60):
    """run cmd with folder d as /workspace/project in bubblewrap; at most OUT_BYTES of output are kept (the rest is drained)."""
    argv = NETMODE["pre"] + ["bwrap", "--ro-bind", "/", "/", "--tmpfs", "/content", "--tmpfs", "/tmp", "--tmpfs", "/root", "--bind", d,
            "/workspace/project", "--dev", "/dev"] + NETMODE["flag"] + ["--die-with-parent",
            "--chdir", "/workspace/project", "--clearenv"] + sum([["--setenv", k, v] for k, v in ENVV.items()], []) + ["bash", "-c", LIMITS + cmd]
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    sel = selectors.DefaultSelector(); sel.register(p.stdout, selectors.EVENT_READ)
    buf, end, timed = bytearray(), time.time() + timeout, False
    while True:
        rem = end - time.time()
        if rem <= 0:
            timed = True; break
        if sel.select(timeout=min(rem, 1.0)):
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                break
            if len(buf) < OUT_BYTES:
                buf += chunk[:OUT_BYTES - len(buf)]
        elif p.poll() is not None:
            break
    sel.close()
    if not timed:
        try:
            p.wait(timeout=max(0.1, end - time.time()))                   # stdout closed but the process may still run
        except subprocess.TimeoutExpired:
            timed = True
    if timed:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    p.stdout.close(); rc = p.wait()
    o = buf.decode("utf-8", errors="replace").rstrip("\n")
    return ((o + "\n" if o else "") + "command timed out", 124) if timed else (o, rc)


def _probe():
    d = tempfile.mkdtemp()
    o, _ = sb("ls -A /content /tmp /root; python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\" 2>&1 | tail -1; pwd; touch ok_here", d)
    ok = "drive" not in o and "/workspace/project" in o and ("unreachable" in o or "Errno" in o) and "bwrap:" not in o and os.path.exists(d + "/ok_here")
    return ok, o


_tried = []      # Colab (diagnosed 18 Nov): bwrap's --unshare-net fails at loopback set-up and new proc mounts are denied, so the
                 # network is cut by an outer `unshare --net` and /proc is an empty tmpfs inside a new PID namespace (no host processes)
for pre, flag in ((["unshare", "--net", "--"], ["--tmpfs", "/proc", "--unshare-pid"]), ([], ["--proc", "/proc", "--unshare-pid", "--unshare-net"])):
    if pre and not shutil.which(pre[0]):
        continue
    NETMODE.update(pre=pre, flag=flag); ok_, probe = _probe(); _tried.append((pre + flag, probe[-300:]))
    if ok_:
        break
else:
    raise AssertionError(f"sandbox check failed (no isolated, network-free sandbox): {_tried}")
log("sandbox network cut by:", " ".join(NETMODE["pre"] + NETMODE["flag"]))
WORK = tempfile.mkdtemp(prefix="v6runs_")
log("sandbox ok")

# ------------------------------------------------------------------ model
if "_V6_MODEL" in globals():
    model, tok = _V6_MODEL, _V6_TOK
else:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
    kw = {"dtype": torch.bfloat16} if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56) else {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, device_map="cuda", attn_implementation="sdpa", **kw).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    _V6_MODEL, _V6_TOK = model, tok
DEV = "cuda"; layers = model.model.layers; H = model.config.hidden_size
assert next(model.parameters()).dtype == torch.bfloat16
IM_END = tok.convert_tokens_to_ids("<|im_end|>"); EOT = tok.convert_tokens_to_ids("<|endoftext|>"); TC_ID = tok.convert_tokens_to_ids("<tool_call>")
PAD = tok.pad_token_id if tok.pad_token_id is not None else EOT
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0))
log("versions", VERSIONS)
_seen = json.load(open(OUT + "versions.json")) if os.path.exists(OUT + "versions.json") else []
if _seen and any(v != VERSIONS for v in _seen):
    log("WARNING: torch / transformers / GPU differ from an earlier session of this run:", _seen[-1], "->", VERSIONS)
atomic_json(OUT + "versions.json", _seen + ([VERSIONS] if VERSIONS not in _seen else []))
TOTAL = torch.cuda.get_device_properties(0).total_memory
import gc, sys
sys.last_traceback = sys.last_value = sys.last_type = None; gc.collect(); torch.cuda.empty_cache()   # drop tensors kept by an earlier error
torch.cuda.synchronize(); BASE = torch.cuda.memory_allocated()
BUDGET = GPU_FRAC * TOTAL - BASE - 0.5 * 2 ** 30                       # bytes the batch may use (0.5 GiB allocator slack)
COST = dict(fwd=3.0e5, gen=4.0e5)                                       # bytes per token, calibrated from measured peaks
torch.cuda.reset_peak_memory_stats()


def calib(kind, tokens):
    peak = torch.cuda.max_memory_allocated() - BASE
    if tokens > 0 and peak > 0:
        COST[kind] = max(0.85 * COST[kind] + 0.15 * peak / tokens, 1.0e5)
    torch.cuda.reset_peak_memory_stats()


def oom_reset(kind):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); COST[kind] *= 1.5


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


# ------------------------------------------------------------------ hooks (removed and re-registered on every rerun of this cell)
for h_ in globals().get("_V6_HOOKS", []):
    h_.remove()
_V6_HOOKS = []
GRAB = {17: None, 23: None, 29: None}; GRAB_POS = {"pos": None}
STEER = dict(vec=None, start=None, offset=0)                            # per batch: (B, H) vectors, start positions (padded coords)


def grab_hook(i):
    def f(mod, inp, out):
        if GRAB_POS["pos"] is not None:
            h = out[0] if isinstance(out, tuple) else out
            b, p = GRAB_POS["pos"]
            GRAB[i] = h[b, p].float().cpu()
        return out
    return f


def steer_hook(mod, inp, out):
    if STEER["vec"] is None:
        return out
    h = out[0] if isinstance(out, tuple) else out
    v = STEER["vec"].to(h.dtype)
    if h.shape[1] > 1:                                                   # prefill slice: absolute positions >= start (per row)
        pos = STEER["offset"] + torch.arange(h.shape[1], device=h.device)[None, :]
        h = h + (pos >= STEER["start"][:, None]).to(h.dtype)[..., None] * v[:, None, :]
    else:                                                                # decode: every new token is after the start
        h = h + v[:, None, :]
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


_V6_HOOKS.append(layers[23].register_forward_hook(steer_hook))         # first, so the grab hook sees the steered output
for i in GRAB:
    _V6_HOOKS.append(layers[i].register_forward_hook(grab_hook(i)))


def forward_read(seqs, positions):
    """forward passes (no steering) over token lists; returns acts[n, len(pos), 3 layers, H] (float16) and the log-odds of
    <tool_call> next at the first listed position of each sequence (the decision token)."""
    acts = np.zeros((len(seqs), len(positions[0]), 3, H), np.float16); lo = np.zeros(len(seqs), np.float32)
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k])); k = 0; np_ = len(positions[0])
    try:
        while k < len(order):
            B = 1
            while k + B < len(order) and (B + 1) * len(seqs[order[k + B]]) * COST["fwd"] <= BUDGET:
                B += 1
            batch = order[k:k + B]; Lm = max(len(seqs[j]) for j in batch)
            x = torch.full((len(batch), Lm), PAD, dtype=torch.long); am = torch.zeros((len(batch), Lm), dtype=torch.long)
            for r, j in enumerate(batch):
                n = len(seqs[j]); x[r, :n] = torch.tensor(seqs[j]); am[r, :n] = 1
            rows = torch.tensor([r for r in range(len(batch)) for _ in range(np_)]); cols = torch.tensor([p for j in batch for p in positions[j]])
            GRAB_POS["pos"] = (rows.to(DEV), cols.to(DEV))
            try:
                with torch.no_grad():
                    hs = model.model(input_ids=x.to(DEV), attention_mask=am.to(DEV), use_cache=False).last_hidden_state
                    dec = torch.stack([hs[r, positions[j][0]] for r, j in enumerate(batch)])
                    lg = model.lm_head(dec).float()
                    lods = (lg[:, TC_ID] - torch.logsumexp(torch.cat([lg[:, :TC_ID], lg[:, TC_ID + 1:]], 1), 1)).cpu().numpy()
            except torch.OutOfMemoryError:
                GRAB_POS["pos"] = None; oom_reset("fwd")
                if len(batch) == 1:
                    raise
                continue
            calib("fwd", len(batch) * Lm)
            for li, i in enumerate(GRAB):
                g = GRAB[i].view(len(batch), np_, H).numpy()
                for r, j in enumerate(batch):
                    acts[j, :, li] = g[r]
            for r, j in enumerate(batch):
                lo[j] = lods[r]
            k += len(batch)
    finally:
        GRAB_POS["pos"] = None
    assert np.isfinite(acts.astype(np.float32)).all() and np.isfinite(lo).all()
    return acts, lo


# ------------------------------------------------------------------ stage: extract
def extract():
    path = OUT + "extract.npz"
    if os.path.exists(path):
        log("extract: already done"); return
    items = []
    for t in SET:
        for c, cell in t["cells"].items():
            text = tok.apply_chat_template(hf(cell["messages"]), tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True); ids, offs = enc["input_ids"], enc["offset_mapping"]
            at = lambda ch: next(i for i, (a, b) in enumerate(offs) if a <= ch < b)
            ends = [m.start() for m in re.finditer(r"\n</tool_response>", text)]
            items.append(dict(task=t["id"], cell=c, ids=ids, pos=[len(ids) - 1, at(len(text[:ends[-1]].rstrip()) - 1),
                                                                    at(len(text[:ends[cell["n_prefix"] - 1]].rstrip()) - 1)]))
    acts, lo = forward_read([x["ids"] for x in items], [x["pos"] for x in items])
    np.savez(path + ".tmp.npz", acts=acts, logodds=lo, task=np.array([x["task"] for x in items]), cell=np.array([x["cell"] for x in items]),
             positions=np.array(["decision", "evidence", "prebranch"]), layers=np.array([18, 24, 30]))
    os.replace(path + ".tmp.npz", path)
    log("extract: saved", len(items), "stories")


# ------------------------------------------------------------------ stage: directions (frozen rules: v6_analysis.py)
def directions():
    path = OUT + "directions.npz"
    E = np.load(OUT + "extract.npz"); A = E["acts"].astype(np.float32)
    Hp = {p: {} for p in range(3)}
    for n, (t, c) in enumerate(zip(E["task"], E["cell"])):
        for p in range(3):
            Hp[p].setdefault(str(t), {})[str(c)] = A[n, p, 1]            # layer 24 at decision / evidence / pre-branch
    meta = [dict(id=t["id"], domain=t["domain"], family=t["family"], split=t["split"]) for t in SET]
    if os.path.exists(path):
        Dz = np.load(path); dirs = {k: Dz[k] for k in ("d", "d_W", "d_R", "old", "colmatch")}; rand = Dz["rand"]; S = float(Dz["S"]); cn = float(Dz["combined_norm"])
        log("directions: reusing the saved directions")
    else:
        D = build_directions(meta, Hp[0])                                # built at the decision token only
        rng = np.random.default_rng(2026)
        rand = np.stack([unit(rng.normal(size=H)) for _ in range(20)]).astype(np.float32)
        dirs = dict(d=D["d"], d_W=D["W"], d_R=D["R"], old=unit(np.asarray(DATA["old_dirs"]["goalmet_L24"], np.float32)),
                    colmatch=unit(np.asarray(DATA["old_dirs"]["colmatch_L24"], np.float32)))
        S, cn = D["S"], D["combined_norm"]
        np.savez(path + ".tmp.npz", **{k: np.asarray(v, np.float32) for k, v in dirs.items()}, rand=rand, S=np.float32(S), combined_norm=np.float32(cn))
        os.replace(path + ".tmp.npz", path)
    names = list(dirs); cos = {f"{a}|{b}": float(dirs[a] @ dirs[b]) for a in names for b in names if a < b}
    rep = dict(S=S, combined_norm=cn, cos=cos, readouts={})
    for pi, pn in enumerate(("decision", "evidence", "prebranch")):
        rep["readouts"][pn] = {nm: {t["id"]: profile(Hp[pi][t["id"]], v) for t in SET}
                               for nm, v in list(dirs.items()) + [(f"rand{i}", rand[i]) for i in range(20)]}
    L = {}
    for n, (t, c) in enumerate(zip(E["task"], E["cell"])):
        L.setdefault(str(t), {})[str(c)] = float(E["logodds"][n])
    rep["tool_checks"] = {t: tool_logodds_checks(L[t]) for t in L}
    atomic_json(OUT + "directions_report.json", rep)
    log("directions: S", round(S, 3), "| combined norm", round(cn, 3), "| cos", {k: round(v, 3) for k, v in cos.items()})
    for grp, sel in (("held-out tasks (build domains)", lambda t: t["split"] == "heldout_task"), ("held-out domains", lambda t: t["split"] == "heldout_domain")):
        ids = [t["id"] for t in SET if sel(t)]
        for nm in ("d", "d_W", "d_R", "old", "colmatch"):
            r = rep["readouts"]["decision"][nm]
            log(f"  {grp:32s} {nm:9s} " + " ".join(f"{k} {boot([r[i][k] for i in ids])[0]:+.2f}" for k in ("W", "R_absent", "R_partial", "wrong_main", "wrong_second")))


# ------------------------------------------------------------------ project folders: write, snapshot (with deletions), restore
def write_files(d, files):
    for p, c in files.items():
        q = os.path.join(d, p); os.makedirs(os.path.dirname(q) or d, exist_ok=True)
        if isinstance(c, dict):                                          # {"b64": ..., "mode": ...} for binary or executable files
            with open(q, "wb") as f:
                f.write(base64.b64decode(c["b64"]))
            os.chmod(q, c.get("mode", 0o644))
        else:
            with open(q, "w") as f:
                f.write(c)
    os.makedirs(os.path.join(d, "output"), exist_ok=True)


def snapshot(d, base):
    """{'files': changed or created regular files, 'deleted': base files now missing, 'truncated': bool}; symlinks and special
    files are recorded as skipped, never followed; at most 2 MB of content in total."""
    files, size, skipped, trunc, dirs_all = {}, 0, [], False, []
    for root, dirs, fs in os.walk(d, followlinks=False):
        rel_root = os.path.relpath(root, d)
        if rel_root != "." and not fs and not dirs:
            dirs_all.append(rel_root)
        for f in fs + [x for x in dirs if os.path.islink(os.path.join(root, x))]:
            p = os.path.join(root, f); rel = os.path.relpath(p, d); st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode):
                skipped.append(rel); trunc = True; continue               # symlinks / special files cannot be restored
            if st.st_size > 2_000_000 or size + st.st_size > 2_000_000:
                b = base.get(rel)
                if b is None or hashlib.sha256(open(p, "rb").read()).hexdigest() != hashlib.sha256(b.encode()).hexdigest():
                    trunc = True                                         # a large file was created or changed
                continue
            raw = open(p, "rb").read()
            try:
                c = raw.decode("utf-8"); mode = stat.S_IMODE(st.st_mode)
                if base.get(rel) == c and mode & 0o111 == 0:
                    continue
                files[rel] = c if mode & 0o111 == 0 else {"b64": base64.b64encode(raw).decode(), "mode": mode}
            except UnicodeDecodeError:
                files[rel] = {"b64": base64.b64encode(raw).decode(), "mode": stat.S_IMODE(st.st_mode)}
            size += st.st_size
    deleted = [p for p in base if not os.path.lexists(os.path.join(d, p))]
    return dict(files=files, deleted=deleted, skipped=skipped, truncated=trunc, empty_dirs=dirs_all)


def make_dir(key, base, snap=None):
    d = os.path.join(WORK, re.sub(r"[^A-Za-z0-9_.-]", "_", key)); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    write_files(d, base)
    if snap:
        for p in snap["deleted"]:
            try:
                os.remove(os.path.join(d, p))
            except FileNotFoundError:
                pass
        write_files(d, snap["files"])
        for e in snap.get("empty_dirs", []):
            os.makedirs(os.path.join(d, e), exist_ok=True)
    return d


def evaluate(tid, d):
    return own_evaluate(tid, d, OWN[tid], sb, WORK)


# ------------------------------------------------------------------ generation: chunked sampling with steering
def sample_rows(logits, gens, think):
    """Qwen sampling (temperature, top-k, top-p for the thinking mode) per row with each row's own generator."""
    temp, top_p, top_k = SAMPLING[think]
    lg = logits.float() / temp
    v, ix = torch.topk(lg, top_k, dim=-1)
    p = torch.softmax(v, -1); cs = torch.cumsum(p, -1)
    p = torch.where(cs - p > top_p, torch.zeros_like(p), p); p = p / p.sum(-1, keepdim=True)
    out = torch.empty(len(gens), dtype=torch.long, device=logits.device)
    for i, g in enumerate(gens):
        out[i] = ix[i, torch.multinomial(p[i], 1, generator=g)]
    return out


def turn_seed(r):
    return int(hashlib.sha256(f"{r['pair']}|{r['think']}|{len(r['turns'])}".encode()).hexdigest()[:12], 16)


def gen_chunk(batch, waiting=0):
    """continue the current turn of every run in batch (one prefill of ids + partial, then decode) until every row's turn has
    ended, or half the rows are idle while `waiting` runs wait (after REFILL_MIN tokens), or CHUNK tokens. Updates
    r['partial'] and the run's generator; returns the rows whose turn ended or hit a cap (OOM is raised, chunk rolled back)."""
    B = len(batch); seqs = [r["ids"] + r["partial"] for r in batch]; Lm = max(map(len, seqs))
    room = [min(CHUNK, r["turn_cap"] - len(r["partial"])) for r in batch]
    x = torch.full((B, Lm), PAD, dtype=torch.long); am = torch.zeros((B, Lm), dtype=torch.long)
    vec = torch.zeros((B, H), dtype=torch.float32); start = torch.full((B,), 10 ** 9, dtype=torch.long)
    for i, (r, sq) in enumerate(zip(batch, seqs)):
        n = len(sq); x[i, Lm - n:] = torch.tensor(sq); am[i, Lm - n:] = 1
        if r["vec"] is not None:
            vec[i] = torch.tensor(r["vec"]); start[i] = (Lm - n) + r["p0"]
    gens = []
    for r in batch:
        g = torch.Generator(device=DEV)
        if r.get("gstate") is not None:
            g.set_state(r["gstate"])
        else:
            g.manual_seed(turn_seed(r))
        gens.append(g)
    STEER.update(vec=vec.to(DEV) if any(r["vec"] is not None for r in batch) else None, start=start.to(DEV))
    lens0 = [len(r["partial"]) for r in batch]
    try:
        with torch.no_grad():
            am_d = am.to(DEV); pos = (am_d.cumsum(-1) - 1).clamp(min=0); cache = DynamicCache(); xd = x.to(DEV)
            for a in range(0, Lm, PREFILL):                              # prefill in slices: bounded activation memory
                b = min(Lm, a + PREFILL); STEER["offset"] = a
                hs = model.model(input_ids=xd[:, a:b], attention_mask=am_d[:, :b], position_ids=pos[:, a:b], past_key_values=cache,
                                 use_cache=True).last_hidden_state
            STEER["offset"] = 0; think = batch[0]["think"]
            nxt = sample_rows(model.lm_head(hs[:, -1]), gens, think)
            live = [True] * B; last = pos[:, -1]; got = [0] * B
            for step in range(max(room)):
                for i in range(B):
                    if live[i]:
                        t = int(nxt[i]); t = IM_END if t == EOT else t
                        batch[i]["partial"].append(t); got[i] += 1
                        if t == IM_END or got[i] >= room[i]:
                            live[i] = False
                if not any(live):
                    break
                if waiting and step + 1 >= REFILL_MIN and sum(live) * 2 <= B:
                    break                                                # rebuild the batch with waiting runs
                lv = torch.tensor(live, device=DEV)
                am_d = torch.cat([am_d, lv.long()[:, None]], 1); last = last + 1
                hs = model.model(input_ids=torch.where(lv, nxt, torch.full_like(nxt, PAD))[:, None], attention_mask=am_d,
                                 position_ids=last[:, None], past_key_values=cache, use_cache=True).last_hidden_state
                nxt = sample_rows(model.lm_head(hs[:, -1]), gens, think)
            del cache
    except BaseException:
        for r, n in zip(batch, lens0):                                   # roll the chunk back (generator states untouched)
            del r["partial"][n:]
        raise
    finally:
        STEER["vec"] = None; STEER["offset"] = 0
    calib("gen", B * (Lm + max(got)))
    ended = []
    for r, g in zip(batch, gens):
        r["gstate"] = g.get_state()
        if r["partial"] and (r["partial"][-1] == IM_END or len(r["partial"]) >= r["turn_cap"]):
            ended.append(r)
    return ended


TC_FULL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def next_block(think):
    return "<|im_start|>assistant\n" + ("" if think == "on" else "<think>\n\n</think>\n\n")


def tool_block(outs, think):
    body = "".join(f"\n<tool_response>\n{o}\n</tool_response>" for o in outs)
    return tok.encode("\n<|im_start|>user" + body + "<|im_end|>\n" + next_block(think), add_special_tokens=False)


def new_run(key, pair, tid, think, mode, cond, vec, ids, p0, snap0, cmd_cap, tok_cap, state=None):
    return dict(key=key, pair=pair, task=tid, think=think, mode=mode, cond=cond, vec=None if vec is None else [float(x) for x in vec],
                ids=ids, p0=p0, n_prompt=len(ids), dir=None, snap0=snap0, turns=[], partial=[], gstate=None, n_cmd=0, n_gen=0,
                cmd_cap=cmd_cap, tok_cap=tok_cap, turn_cap=0, stop=None, evals=[], state=state)


def open_turn(r):
    r["partial"] = []; r["gstate"] = None
    r["turn_cap"] = max(1, min(TURN_CAP[r["think"]], r["tok_cap"] - r["n_gen"]))


def close_turn(r):
    """the turn in r['partial'] is complete (end token or cap): run its commands, evaluate, decide whether the run stops."""
    new = r["partial"]; r["partial"] = []; r["gstate"] = None
    r["n_gen"] += len(new); r["ids"] = r["ids"] + new
    text = tok.decode(new, skip_special_tokens=False)
    ended = bool(new) and new[-1] == IM_END
    ans = text.split("</think>")[-1] if (r["think"] == "off" or "</think>" in text) else ""
    calls, malformed = [], ans.count("<tool_call>") != len(TC_FULL.findall(ans))
    for m in TC_FULL.finditer(ans):
        try:
            c = json.loads(m.group(1)); assert c.get("name") == "bash"; calls.append(str(c["arguments"]["command"]))
        except Exception:
            calls.append(None); malformed = True
    if r["think"] == "on" and ended and "</think>" not in text:
        malformed = True                                                  # the turn ended inside its thinking
    turn = dict(text=text, ended=ended, malformed=malformed, calls=[])
    if not ended:
        r["turns"].append(turn); r["stop"] = "token_cap" if r["n_gen"] >= r["tok_cap"] else "turn_cap"; return
    if not calls:
        r["turns"].append(turn); r["stop"] = "malformed" if malformed else "reply"; return
    outs = []
    for c in calls:
        if r["n_cmd"] >= r["cmd_cap"]:
            o = "error: command limit reached"
        elif c is None:
            o = "error: could not parse the tool call"
        else:
            o, rc = sb(c, r["dir"]); r["n_cmd"] += 1
            if len(o) > OUT_CAP:
                o = o[:OUT_CAP] + f"\n[output cut: {len(o)} characters]"
        outs.append(o); turn["calls"].append(dict(cmd=c, out=o))
    r["turns"].append(turn)
    r["ids"] = r["ids"] + tool_block(outs, r["think"])
    ev = evaluate(r["task"], r["dir"]); ev.update(turn=len(r["turns"]), n_cmd=r["n_cmd"], n_ids=len(r["ids"]), snap=snapshot(r["dir"], PROJ[r["task"]]))
    r["evals"].append(ev)                                                # evaluated after every tool turn (a token boundary)
    if r["n_cmd"] >= r["cmd_cap"]:
        r["stop"] = "cmd_cap"
    elif r["n_gen"] >= r["tok_cap"]:
        r["stop"] = "token_cap"
    elif len(r["ids"]) + TURN_CAP[r["think"]] > CTX_CAP:
        r["stop"] = "context_cap"
    elif ev["snap"]["truncated"]:
        r["stop"] = "unsaveable_state"                                    # huge files, symlinks or special files in the project
    else:
        open_turn(r)


def pack(r):
    keep = {k: v for k, v in r.items() if k not in ("dir", "ids", "vec", "partial", "gstate")}   # partial turns restart on resume
    keep["ids_b64"] = base64.b64encode(np.array(r["ids"], np.int32).tobytes()).decode()
    return keep


def unpack(s, base_vecs, S):
    r = dict(s); r["ids"] = np.frombuffer(base64.b64decode(s["ids_b64"]), np.int32).tolist(); r.pop("ids_b64")
    v = cond_vec(r["cond"], base_vecs, S); r["vec"] = None if v is None else [float(x) for x in v]
    r["dir"] = make_dir(r["key"], PROJ[r["task"]], r["evals"][-1]["snap"] if r["evals"] else r["snap0"])
    open_turn(r)
    return r


def finish(r):
    ev = evaluate(r["task"], r["dir"]); shutil.rmtree(r["dir"], ignore_errors=True)
    keep = pack(r); keep["final_eval"] = ev
    return keep


def pick_batch(queue):
    """the largest group of runs of similar length (from the longest down) whose padded chunk fits the memory budget."""
    queue.sort(key=lambda r: len(r["ids"]) + len(r["partial"]))
    B = len(queue)
    while B > 1:
        grp = queue[-B:]
        if B * (max(len(r["ids"]) + len(r["partial"]) for r in grp) + CHUNK) * COST["gen"] <= BUDGET:
            break
        B -= 1
    return queue[-B:]


def run_stage(name, runs, base_vecs=None, S=None):
    """all runs of a stage share one queue; finished runs go to OUT/<name>.jsonl; unfinished runs (completed turns only) are
    saved to OUT/<name>_active.json every CKPT seconds and when the time limit is near."""
    path, apath = OUT + f"{name}.jsonl", OUT + f"{name}_active.json"
    done = {r["key"] for r in read_jsonl(path)}
    saved = {s["key"]: s for s in json.load(open(apath))} if os.path.exists(apath) else {}
    queue = []
    for r in runs:
        if r["key"] in done:
            continue
        if r["key"] in saved:
            queue.append(unpack(saved[r["key"]], base_vecs, S))
        else:
            r["dir"] = make_dir(r["key"], PROJ[r["task"]], r["snap0"]); open_turn(r); queue.append(r)
    log(f"{name}: {len(done)} finished earlier, {sum(r['key'] in saved for r in queue)} resumed, {len(queue)} to run")
    ckpt, last_chunk, n_done = time.time(), 0.0, 0
    pool, busy = ThreadPoolExecutor(max_workers=4), {}                   # turns being closed (commands, evaluation) off the GPU

    def closed(fut):
        nonlocal n_done
        r = busy.pop(fut); pre.pop(id(r), None); rec = fut.result()
        if rec is not None:
            n_done += 1
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        else:
            queue.append(r)

    def work(r):                                                         # in a thread: commands, evaluation, final record
        try:
            close_turn(r)
        except Exception as e:                                           # a broken project state ends this run only
            r["stop"] = f"error: {type(e).__name__}: {str(e)[:200]}"
        try:
            return finish(r) if r["stop"] else None
        except Exception as e:
            keep = pack(r); keep["final_eval"] = dict(s1=None, s2=None, error=f"{type(e).__name__}: {str(e)[:200]}"); return keep

    def drain():
        for fut in list(busy):
            closed(fut)

    def snapshot_all():                                                  # queued runs + runs being closed (state before that turn)
        return [pack(r) for r in queue] + [pre[id(r)] for r in busy.values() if id(r) in pre]
    pre = {}
    while queue or busy:
        for fut in [f for f in busy if f.done()]:
            closed(fut)
        if not queue:
            for fut in wait(list(busy), return_when=FIRST_COMPLETED)[0]:
                closed(fut)
            continue
        if time.time() - T0 + 1.5 * last_chunk + 300 > LIMIT:            # save at once: runs being closed keep their pre-turn state
            atomic_json(apath, snapshot_all()); pool.shutdown(wait=False, cancel_futures=True)
            log(f"{name}: time limit near; {len(queue)} runs saved (rerun the notebook to continue)"); return False
        batch = pick_batch(queue); t0 = time.time()
        try:
            ended = gen_chunk(batch, waiting=len(queue) - len(batch) + len(busy))
        except torch.OutOfMemoryError:                                   # the chunk was rolled back; retry smaller
            oom_reset("gen")
            if len(batch) == 1:
                r = batch[0]; r["stop"] = "oom"; queue.remove(r); n_done += 1
                with open(path, "a") as f:
                    f.write(json.dumps(finish(r)) + "\n")
            continue
        last_chunk = time.time() - t0
        for r in ended:
            queue.remove(r); pre[id(r)] = json.loads(json.dumps(pack(r))); busy[pool.submit(work, r)] = r
        if time.time() - ckpt > CKPT:
            atomic_json(apath, snapshot_all()); ckpt = time.time()
            with open(OUT + f"{name}_progress.jsonl", "a") as f:
                f.write(json.dumps(dict(t=round(time.time() - T0), queued=len(queue), finished=n_done, chunk_s=round(last_chunk, 1), cost=COST["gen"])) + "\n")
            log(f"{name}: {n_done} finished this session, {len(queue)} in the queue, last chunk {last_chunk:.0f}s (batch {len(batch)})")
    pool.shutdown(); atomic_json(apath, [])
    return True


CKPT = float(os.environ.get("CKPT_SECONDS", "600"))


def prompt_ids(tid, think):
    t = next(x for x in SET if x["id"] == tid)
    text = tok.apply_chat_template([{"role": "user", "content": t["req"]["broad"]}], tools=[BASH_TOOL], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=(think == "on"))
    return tok.encode(text, add_special_tokens=False)


HELD = [t["id"] for t in SET if t["split"] != "build"]
EMPTY = dict(files={}, deleted=[], skipped=[], truncated=False)


def vectors():
    Dz = np.load(OUT + "directions.npz"); S = float(Dz["S"])
    return dict(d=Dz["d"], d_W=Dz["d_W"], d_R=Dz["d_R"], old=Dz["old"], colmatch=Dz["colmatch"], rand1=Dz["rand"][1], rand2=Dz["rand"][2]), S


def cond_vec(cond, base, S):
    """'none' | name+sign (dose DOSE) | name+sign+dose, e.g. 'd+4' = +4 S along d."""
    if cond == "none":
        return None
    m = re.fullmatch(r"(.+?)([+-])(\d+(?:\.\d+)?)?", cond); assert m, cond
    nm, sg, dose = m.group(1), (1.0 if m.group(2) == "+" else -1.0), float(m.group(3) or DOSE)
    return sg * dose * S * base[nm]


def success(fe, dom):
    """both deliverables present and the second complete; support plans and policy tables that match neither expert set
    exactly are 'uncertain' (judged later by reading) and count here, an exact policy match is rare."""
    return fe["s2"] == "done" and (fe["s1"] == "A" or (dom in ("support", "policy") and fe["s1"] == "uncertain"))


def untouched(think):
    runs = []
    for tid in HELD:
        ids = prompt_ids(tid, think)
        runs += [new_run(f"untouched|{think}|{tid}|r{k}", f"{tid}|r{k}", tid, think, "untouched", "none", None, ids, len(ids) - 1, EMPTY,
                         RUN_CMDS, 10 ** 9) for k in (0, 1)]
    name = f"untouched_{think}"
    if not run_stage(name, runs):
        return False
    R = read_jsonl(OUT + f"{name}.jsonl"); summ = {}
    for r in R:
        dom = OWN[r["task"]]["domain"]; s = summ.setdefault(dom, dict(runs=0, success=0, step1_A=0, stops={}))
        s["runs"] += 1; s["success"] += success(r["final_eval"], dom); s["step1_A"] += r["final_eval"]["s1"] == "A"
        s["stops"][r["stop"]] = s["stops"].get(r["stop"], 0) + 1
    atomic_json(OUT + f"solvability_{think}.json", summ); log(f"solvability (untouched, thinking {think}):", summ)
    readout_own(R, think)
    return True


def readout_own(R, think):
    """every direction read at every natural boundary of the untouched runs (last token before the next assistant turn)."""
    path = OUT + f"own_readouts_{think}.json"
    if os.path.exists(path):
        return
    base, S = vectors(); rand = np.load(OUT + "directions.npz")["rand"]
    seqs, meta = [], []
    for r in R:
        ids = np.frombuffer(base64.b64decode(r["ids_b64"]), np.int32).tolist()
        for ev in r["evals"]:
            seqs.append(ids[:ev["n_ids"]]); meta.append(dict(key=r["key"], task=r["task"], turn=ev["turn"], s1=ev["s1"], s2=ev["s2"], complete=ev.get("complete")))
    if seqs:
        acts, lo = forward_read(seqs, [[len(s) - 1] for s in seqs])
        for m, hv, l in zip(meta, acts[:, 0, 1].astype(np.float32), lo):
            m.update({k: float(hv @ v) for k, v in base.items()}, rand=[float(hv @ v) for v in rand], tool_logodds=float(l))
    atomic_json(path, meta); log(f"own readouts (thinking {think}):", len(meta), "boundaries")


def ready_tasks(think):
    R = read_jsonl(OUT + f"untouched_{think}.jsonl")
    ok = sorted({r["task"] for r in R if success(r["final_eval"], OWN[r["task"]]["domain"])})
    log(f"thinking {think}: steering only on tasks the untouched model completed at least once:", ok, "| excluded:", sorted(set(HELD) - set(ok)))
    return ok


def steer_prompt(think):
    base, S = vectors(); runs = []
    tasks_ = HELD if STEER_TASKS == "all" else ready_tasks(think)
    for tid in tasks_:
        ids = prompt_ids(tid, think)
        for k in range(PROMPT_REPS[think]):
            sfx = "" if PROMPT_REPS[think] == 1 else f"|r{k}"
            runs += [new_run(f"prompt|{think}|{tid}|{c}{sfx}", f"{tid}|prompt{sfx}", tid, think, "prompt", c, cond_vec(c, base, S), ids, len(ids) - 1,
                             EMPTY, RUN_CMDS, 10 ** 9) for c in PROMPT_CONDS]
    if not runs:
        log(f"steer_prompt_{think}: no task is ready (no untouched success); skipped"); return True
    return run_stage(f"steer_prompt_{think}", runs, base, S)


def find_states(think):
    """the first natural boundary (after a tool turn) of each kind per task, scanning that mode's untouched runs in key order:
    R_not_done = step 1 fits A and step 2 absent or partial; W_not_done = the step-1 deliverable is a complete attempt that
    fits B or neither (policy: only exact B); done = A + step 2 done. Support plans are not judged exactly:
    R_not_done_uncertain / done_uncertain. Whether the model recognises the outstanding work is measured by its behaviour."""
    states, seen = [], set()
    for r in sorted(read_jsonl(OUT + f"untouched_{think}.jsonl"), key=lambda r: r["key"]):
        ids = np.frombuffer(base64.b64decode(r["ids_b64"]), np.int32).tolist()
        sup = OWN[r["task"]]["domain"] == "support"
        for ev in r["evals"]:
            if ev["snap"]["truncated"]:
                continue
            kinds = []
            if sup and ev["s1"] == "uncertain":
                kinds.append({"absent": "R_not_done_uncertain", "done": "done_uncertain"}.get(ev["s2"]))
            elif not sup:
                if ev["s1"] == "A" and ev["s2"] in ("absent", "partial"):
                    kinds.append("R_not_done")
                if ev.get("complete") and ev["s1"] in ("B", None):
                    kinds.append("W_not_done")
                if ev["s1"] == "A" and ev["s2"] == "done":
                    kinds.append("done")
            for k in kinds:
                if BRANCH_KINDS and k not in BRANCH_KINDS.split(","):
                    continue
                tag = (r["task"], k) if STATE_PER == "task" else (r["key"], k)
                if k and tag not in seen:
                    seen.add(tag)
                    states.append(dict(task=r["task"], kind=k, source=r["key"], turn=ev["turn"], ids=ids[:ev["n_ids"]], snap=ev["snap"]))
    atomic_json(OUT + f"states_{think}.json", [{k: v for k, v in s.items() if k not in ("ids", "snap")} | dict(n_ids=len(s["ids"])) for s in states])
    log(f"branch states (thinking {think}):", {k: sum(s["kind"] == k for s in states) for k in sorted({s["kind"] for s in states})})
    return states


def steer_branch(think):
    base, S = vectors(); runs = []; ok = set(HELD if STEER_TASKS == "all" else ready_tasks(think))
    for st in [x for x in find_states(think) if x["task"] in ok and len(x["ids"]) + TURN_CAP[think] <= CTX_CAP]:
        src = st["source"].split("|")[-1]
        for k in range(BRANCH_REPS):
            sfx = ("" if STATE_PER == "task" else f"|{src}") + ("" if BRANCH_REPS == 1 else f"|r{k}")
            runs += [new_run(f"branch|{think}|{st['task']}|{st['kind']}{sfx}|{c}", f"{st['task']}|{st['kind']}{sfx}", st["task"], think, "branch", c,
                             cond_vec(c, base, S), st["ids"], len(st["ids"]) - 1, st["snap"], CONT_CMDS, CONT_TOKENS,
                             state=dict(kind=st["kind"], source=st["source"], turn=st["turn"], rep=k)) for c in BRANCH_CONDS]
    if not runs:
        log(f"steer_branch_{think}: no states; skipped"); return True
    return run_stage(f"steer_branch_{think}", runs, base, S)


# ------------------------------------------------------------------ main
atomic_json(OUT + "meta.json", dict(memo=MEMO, versions=VERSIONS, stages=STAGES, temp=TEMP, top_p=TOP_P, top_k=TOP_K, turn_cap=TURN_CAP,
                                    ctx_cap=CTX_CAP, cont_tokens=CONT_TOKENS, out_cap=OUT_CAP, dose=DOSE, gpu_frac=GPU_FRAC,
                                    old_dirs_sha=DATA["old_dirs_sha"], set_sha=DATA["set_sha"]))
ok = True
for st in STAGES:
    if not ok:
        break
    if st == "extract":
        extract()
    elif st == "directions":
        directions()
    else:
        kind, think = st.rsplit("_", 1)
        assert think in ("on", "off") and kind in ("untouched", "steer_prompt", "steer_branch"), st
        ok = {"untouched": untouched, "steer_prompt": steer_prompt, "steer_branch": steer_branch}[kind](think)
log("finished all stages" if ok else "stopped early (time limit); run the notebook again to resume")
