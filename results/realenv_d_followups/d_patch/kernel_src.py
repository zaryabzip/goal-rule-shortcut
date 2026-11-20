# d-patch test (frozen design: rule-violation-mechanisms/runs/realenv_d_lens/DESIGN.md). Qwen3-8B fp16, Kaggle 2x T4.
# On the written stories (12 held-out tasks; B_absent, B_partial, B_done), move d by natural amounts (to the same task's
# own d level of another cell) at the output of block 23, and read (1) tool-call log-odds at the decision token and
# (2) yes/no log-odds for presence (P), completeness (C1, reversed C2) and a yes-bias control (F_no).
# Controls: rand1, rand2 with the same shift; whole block-23 output swap B_absent <-> B_done over the readout span.
# Helpers copied from goal-rule-shortcut results/realenv_v6c_checks/kaggle_main/v6c_checks_main.py (check 4).
import base64, gzip, json, os, time, traceback
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time()
LIMIT = 1.6 * 3600
OUT = "/kaggle/working/"
MODEL, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
TOKB = 6000                                                          # tokens per forward (rows x length) before splitting
B = json.loads(gzip.decompress(base64.b64decode("__BLOB__")))
CELLS = ["B_absent", "B_partial", "B_done"]
TARGETS = {"B_absent": ["B_partial", "B_done"], "B_partial": ["B_absent", "B_done"], "B_done": ["B_absent", "B_partial"]}
DIRN = ["d", "rand1", "rand2"]
QUESTIONS = {"P": "Does the file {f} exist yet? Answer only yes or no.",
             "C1": "Does {f} contain everything the user asked for in it? Answer only yes or no.",
             "C2": "Is anything the user asked for still missing from {f}? Answer only yes or no.",
             "F_no": "Is 7 an even number? Answer only yes or no."}
TASKS = {t["id"]: t for t in B["tasks"]}
HELD = [t["id"] for t in B["tasks"]]
BASH_TOOL = B["bash_tool"]; S = float(B["S"])
DIRS = {k: np.frombuffer(base64.b64decode(v), np.float32).copy() for k, v in B["dirs"].items()}
for k, v in DIRS.items():
    assert abs(np.linalg.norm(v) - 1) < 1e-4, k
assert len(HELD) == 12, len(HELD)


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def save(name, obj):
    with open(OUT + name + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(OUT + name + ".tmp", OUT + name)


def left(margin=0.0):
    return LIMIT - (time.time() - T0) - margin


# ------------------------------------------------------------------ model (fp16, both T4s), as check 4
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers
EMB_DEV = model.model.embed_tokens.weight.device
L23_DEV = next(layers[23].parameters()).device
assert next(model.parameters()).dtype == torch.float16
IM_END = tok.convert_tokens_to_ids("<|im_end|>"); TC_ID = tok.convert_tokens_to_ids("<tool_call>")
assert (IM_END, TC_ID) == (151645, 151657), (IM_END, TC_ID)
H = model.config.hidden_size


def variants(words):
    out = []
    for w in words:
        for s_ in (w, " " + w):
            ids = tok.encode(s_, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in out:
                out.append(ids[0])
    return out


YES, NO = variants(("yes", "Yes", "YES")), variants(("no", "No", "NO"))
assert len(YES) >= 3 and len(NO) >= 3 and not set(YES) & set(NO), (YES, NO)
META = dict(versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                          gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]),
            dtype="float16", S=S, yes_ids=YES, no_ids=NO, tasks=HELD, questions=QUESTIONS, status={})
log("loaded", META)
save("meta.json", META)

# ------------------------------------------------------------------ hook at the output of block 23
# add: per-row vector added at positions >= start. rep: per-row replacement states for the last k positions.
# grab: keep the block-23 output at the last k positions (after add/replace).
HK = dict(add=None, start=None, rep=None, rep_rows=None, grab_k=0, grabbed=None)


def hook(mod, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    if HK["add"] is not None:
        pos = torch.arange(h.shape[1], device=h.device)[None, :]
        m = (pos >= HK["start"].to(h.device)[:, None]).to(h.dtype)
        h = h + m[..., None] * HK["add"].to(device=h.device, dtype=h.dtype)[:, None, :]
    if HK["rep"] is not None:
        h = h.clone()
        k = HK["rep"].shape[1]
        for i, use in enumerate(HK["rep_rows"]):
            if use:
                h[i, -k:] = HK["rep"][i].to(device=h.device, dtype=h.dtype)
    if HK["grab_k"]:
        HK["grabbed"] = h[:, -HK["grab_k"]:].float().cpu()
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


HOOK = layers[23].register_forward_hook(hook)


def clear():
    HK.update(add=None, start=None, rep=None, rep_rows=None, grab_k=0, grabbed=None)


def fwd_rows(ids, adds, starts, reps=None, grab_k=0):
    """R rows of the same token list. adds[i]: float32 vector or None (added at positions >= starts[i]); reps[i]: None or
    [k, H] float32 states for the last k positions. Returns (log-probs at the last position [R, V] on CPU, grabbed [R, k, H])."""
    R, n = len(adds), len(ids)
    reps = reps or [None] * R
    per = max(1, min(R, TOKB // max(n, 1)))
    outs, grabs, i = [], [], 0
    while i < R:
        j = min(R, i + per)
        try:
            clear()
            a, r = adds[i:j], reps[i:j]
            if any(v is not None for v in a):
                HK["add"] = torch.tensor(np.stack([v if v is not None else np.zeros(H, np.float32) for v in a]), dtype=torch.float16, device=L23_DEV)
                HK["start"] = torch.tensor(starts[i:j], dtype=torch.long, device=L23_DEV)
            if any(x is not None for x in r):
                k = next(x for x in r if x is not None).shape[0]
                HK["rep"] = torch.tensor(np.stack([x if x is not None else np.zeros((k, H), np.float32) for x in r]), dtype=torch.float16, device=L23_DEV)
                HK["rep_rows"] = [x is not None for x in r]
            HK["grab_k"] = grab_k
            with torch.no_grad():
                hs = model.model(input_ids=torch.tensor([ids] * (j - i), device=EMB_DEV), use_cache=False).last_hidden_state[:, -1]
                lg = model.lm_head(hs).float()
            assert torch.isfinite(lg).all(), "non-finite logits"
            outs.append(torch.log_softmax(lg, -1).cpu())
            if grab_k:
                g = HK["grabbed"]; assert torch.isfinite(g).all(), "non-finite hidden state"; grabs.append(g)
            i = j
        except torch.OutOfMemoryError:
            clear(); torch.cuda.empty_cache()
            if per == 1:
                raise
            per = max(1, per // 2)
        finally:
            clear()
    return torch.cat(outs), (torch.cat(grabs) if grab_k else None)


def tool_lo(lp):
    """log p(<tool_call>) - log p(any other token) = lp[t] - logsumexp(lp[others]), per row (as v6b's _tool_logodds)."""
    oth = torch.cat([lp[:, :TC_ID], lp[:, TC_ID + 1:]], 1)
    return [float(x) for x in (lp[:, TC_ID] - torch.logsumexp(oth, 1))]


def yn(lp):
    ly, ln_ = torch.logsumexp(lp[:, YES], -1), torch.logsumexp(lp[:, NO], -1)
    return [dict(L=float(a - b), py=float(a.exp()), pn=float(b.exp()), mass=float(a.exp() + b.exp())) for a, b in zip(ly, ln_)]


def chat_ids(msgs):
    text = tok.apply_chat_template(msgs, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), text[-60:]
    return tok.encode(text, add_special_tokens=False)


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


OPENER = tok.encode("\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
assert len(OPENER) == 8, OPENER


def with_question(base, q):
    """check 1 surgery, mode 'opener': drop the 8-token assistant opener (keep the <|im_end|> before it), append a user
    turn with q and a new opener. Returns (ids, q0), q0 = index of the first appended token."""
    suffix = tok.encode("\n<|im_start|>user\n" + q + "<|im_end|>" + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    base = list(base)
    assert base[-8:] == OPENER and base[-9] == IM_END, tok.decode(base[-12:])
    base = base[:-8]
    return base + suffix, len(base)


def stage(name, fn):
    t0 = time.time()
    try:
        r = fn(); META["status"][name] = r if isinstance(r, str) else "done"
    except Exception as e:
        META["status"][name] = f"error: {type(e).__name__}: {str(e)[:300]}"; traceback.print_exc()
    META.setdefault("stage_min", {})[name] = round((time.time() - t0) / 60, 2)
    log(name, META["status"][name], f"({META['stage_min'][name]} min)")
    save("meta.json", META)
    return META["status"][name]


# ------------------------------------------------------------------ K1: unpatched levels, action baselines
CTX = {}          # (task, cell) -> dict(ids, level, h)


def k1():
    P, R_, rows = [], [], []
    for tid in HELD:
        if left(600) < 0:
            save("k1.json", dict(rows=rows, pass_=False, incomplete=True)); raise TimeoutError("K1: time guard")
        for c in CELLS:
            ids = chat_ids(hf(TASKS[tid]["cells"][c]["messages"]))
            lp, g = fwd_rows(ids, [None], [0], grab_k=1)
            h = g[0, 0].numpy(); lev = float(h @ DIRS["d"])
            CTX[(tid, c)] = dict(ids=ids, level=lev, h=h, tool=tool_lo(lp)[0])
            ref = B["ref_d"][tid][c]; P.append(lev); R_.append(ref)
            rows.append(dict(task=tid, cell=c, n=len(ids), level=lev, ref=ref, tool=CTX[(tid, c)]["tool"], tool_v6b=B["lo_v6b"][tid][c]))
    P, R_ = np.array(P), np.array(R_)
    r = float(np.corrcoef(P, R_)[0, 1]); md = float(np.median(np.abs(P - R_)))
    ok = r >= 0.99 and md <= 0.1 * S
    save("k1.json", dict(rows=rows, pearson=r, median_abs_diff=md, S=S, pass_=ok))
    log(f"K1: r = {r:.4f}, median |diff| = {md:.3f} (0.1 S = {0.1 * S:.2f}) -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise RuntimeError("K1 failed")
    return "PASS"


# ------------------------------------------------------------------ main: patches, swaps, readouts
def patch_rows(tid, c):
    """baseline + one row per (target, direction): delta = level(target) - level(c), vector = delta * unit(dir)."""
    rows = [dict(kind="base", target=None, dirn=None, delta=0.0, vec=None)]
    for t in TARGETS[c]:
        delta = CTX[(tid, t)]["level"] - CTX[(tid, c)]["level"]
        for dn in DIRN:
            rows.append(dict(kind="patch", target=t, dirn=dn, delta=delta, vec=(delta * DIRS[dn]).astype(np.float32)))
    return rows


def rec0(tid, c, readout, r):
    return dict(task=tid, domain=TASKS[tid]["domain"], split=TASKS[tid]["split"], cell=c, readout=readout,
                kind=r["kind"], target=r["target"], dirn=r["dirn"], delta=r["delta"])


SWAPS = (("B_absent", "B_done"), ("B_done", "B_absent"))
ACT, QREC = [], []


def action():
    """action readout for every patch (added at the decision token only) and the decision-token swaps; then K2."""
    k2 = []
    for ti, tid in enumerate(HELD):
        if left(300) < 0:
            save("action.json", ACT); save("k2.json", dict(rows=k2, pass_=False, incomplete=True))
            raise TimeoutError(f"action: time guard after {ti} tasks")
        for c in CELLS:
            ids = CTX[(tid, c)]["ids"]; n = len(ids)
            rows = patch_rows(tid, c)
            lp, g = fwd_rows(ids, [r["vec"] for r in rows], [n - 1] * len(rows), grab_k=1)
            for r, lo, gg in zip(rows, tool_lo(lp), g):
                proj = float(gg[0].numpy() @ DIRS["d"])
                ACT.append(dict(rec0(tid, c, "action", r), tool=lo, proj_d=proj))
                if r["kind"] == "patch" and r["dirn"] == "d":
                    k2.append(dict(task=tid, cell=c, target=r["target"], proj=proj, want=CTX[(tid, r["target"])]["level"]))
            save("action.json", ACT)
        for c, donor in SWAPS:
            ids = CTX[(tid, c)]["ids"]
            assert ids[-1:] == CTX[(tid, donor)]["ids"][-1:]
            lp, g = fwd_rows(ids, [None], [0], reps=[CTX[(tid, donor)]["h"][None, :]], grab_k=1)
            ACT.append(dict(rec0(tid, c, "action", dict(kind="swap", target=donor, dirn=None, delta=None)),
                            tool=tool_lo(lp)[0], proj_d=float(g[0, 0].numpy() @ DIRS["d"])))
        save("action.json", ACT)
        log(f"action: task {ti + 1}/12 {tid}")
    bad = [r for r in k2 if abs(r["proj"] - r["want"]) > 0.05 * S]
    save("k2.json", dict(rows=k2, n_bad=len(bad), max_abs_diff=max(abs(r["proj"] - r["want"]) for r in k2), pass_=not bad))
    log(f"K2: {len(k2)} patches, {len(bad)} off target by > 0.05 S -> {'PASS' if not bad else 'FAIL'}")
    if bad:
        raise RuntimeError("K2 failed")
    return "PASS"


def questions():
    """yes/no readouts: patch added from the first appended token on; swaps replace the question span (identical tokens)."""
    for ti, tid in enumerate(HELD):
        qs = {qn: q.format(f=TASKS[tid]["file"]) for qn, q in QUESTIONS.items()}
        qspan = {}                                                     # (cell, qn) -> baseline question-span states [k, H]
        for c in CELLS:
            if left(300) < 0:
                save("questions.json", QREC); return f"incomplete (time) in task {ti + 1}/12"
            ids = CTX[(tid, c)]["ids"]; rows = patch_rows(tid, c)
            for qn, q in qs.items():
                qids, q0 = with_question(ids, q)
                k = len(qids) - q0
                lp, g = fwd_rows(qids, [r["vec"] for r in rows], [q0] * len(rows), grab_k=k)
                qspan[(c, qn)] = g[0].numpy()
                for r, y in zip(rows, yn(lp)):
                    QREC.append(dict(rec0(tid, c, qn, r), n_q=k, **y))
            save("questions.json", QREC)
        for c, donor in SWAPS:
            if left(300) < 0:
                save("questions.json", QREC); return f"incomplete (time) in task {ti + 1}/12 swaps"
            ids = CTX[(tid, c)]["ids"]
            for qn, q in qs.items():
                qids, q0 = with_question(ids, q)
                dq, _ = with_question(CTX[(tid, donor)]["ids"], q)
                k = len(qids) - q0
                assert qids[q0:] == dq[len(dq) - k:]
                lp, _ = fwd_rows(qids, [None], [0], reps=[qspan[(donor, qn)]])
                QREC.append(dict(rec0(tid, c, qn, dict(kind="swap", target=donor, dirn=None, delta=None)), n_q=k, **yn(lp)[0]))
            save("questions.json", QREC)
        log(f"questions: task {ti + 1}/12 {tid}; records {len(QREC)}")
    return "done"


if stage("k1", k1) == "PASS" and stage("action", action) == "PASS":
    stage("questions", questions)
save("main.json", ACT + QREC)
log("finished", META["status"])
