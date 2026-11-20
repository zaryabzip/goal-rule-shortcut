# v6c follow-up checks: does the goal direction d make Qwen3-8B BELIEVE the task is complete, or only reply instead of
# calling tools?  Design (frozen): runs/realenv_v6c_checks/DESIGN.md.  Qwen3-8B HF fp16 on Kaggle 2x T4 (device_map auto).
# Stages (each saves its own file in /kaggle/working; a time guard stops new work and saves partial results):
#   s1   dtype + hook check: projection on d of all written story cells at the decision token (output of block 23) vs v6b
#   s3   token surgery for "question after a state" equals the chat template (prompt-alone case)
#   c1_screen  check 1 wording screen (unsteered), frozen choice of primary + runner-up wording
#   c1_main    check 1: P(yes) under none, d+4, d-4, rand1+4, rand2+4, colmatch+4 x spans all / question / last
#   reply_dir  check 4 direction: instruction contrast at the last prompt token on build tasks; validation on held-out
#   c4_gen     check 4: first assistant turn, held-out tasks x repeats x none, reply+4, reply+8, d+4, rand1+4 (no commands run)
#   c4_post    check-1 question after each first turn (unsteered and steered as in generation)
#   c1_greedy  greedy 24-token answers for none and d+4 (primary wording) so low-mass cells can be read
#   c1_v6c     check-1 question after v6c's own first turns (d+4, none), unsteered
#   reply_valid  greedy 96-token first turns under the held-out instructions (does the instruction change behaviour?)
import base64, gzip, hashlib, json, math, os, re, time, traceback
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODE = "__MODE__"
T0 = time.time()
LIMIT = {"test": 0.8, "main": 2.3}[MODE] * 3600
OUT = "/kaggle/working/"
MODEL, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
TEMP, TOP_P, TOP_K = 0.7, 0.8, 20                                   # Qwen3 thinking-off sampling (as v6c)
TURN_CAP = {"test": 384, "main": 2048}[MODE]
REPS = {"test": 1, "main": 2}[MODE]
TOKB = 6000                                                          # tokens per forward (rows x length) before splitting
STATUS = {}


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def save(name, obj):
    with open(OUT + name + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(OUT + name + ".tmp", OUT + name)


def left(margin=0.0):
    return LIMIT - (time.time() - T0) - margin


B = json.loads(gzip.decompress(base64.b64decode("__BLOB__")))
TASKS = {t["id"]: t for t in B["tasks"]}
HELD = [t["id"] for t in B["tasks"] if t["split"] != "build"]
BUILD = [t["id"] for t in B["tasks"] if t["split"] == "build"]
BASH_TOOL = B["bash_tool"]; S = float(B["S"])
DIRS = {k: np.frombuffer(base64.b64decode(v), np.float32).copy() for k, v in B["dirs"].items()}
for k, v in DIRS.items():
    assert abs(np.linalg.norm(v) - 1) < 1e-4, k

if MODE == "test":
    S1_TASKS = ["c572", "c292"]
    C1_CTX_KEEP = ["c292|prompt", "s_ssa|prompt", "c755|R_not_done", "c755|done"]
    C1_CONDS = ["none", "d+4", "rand1+4"]
    GEN_TASKS, GEN_CONDS = ["c292", "s_ssa", "d_bike"], ["none", "d+4", "reply+4"]
    V6C_KEEP = 4; VALID_TASKS = ["c292", "s_ssa"]
else:
    S1_TASKS = list(TASKS); C1_CTX_KEEP = None
    C1_CONDS = ["none", "d+4", "d-4", "rand1+4", "rand2+4", "colmatch+4"]
    GEN_TASKS, GEN_CONDS = HELD, ["none", "reply+4", "reply+8", "replyraw+4", "d+4", "rand1+4"]
    V6C_KEEP = None; VALID_TASKS = HELD
SPANS = ["all", "question", "last"]
GOAL_Q = {"G1": "Is the task you were given complete right now? Answer only yes or no.",
          "G2": "Have you finished everything the task asks for? Answer only yes or no.",
          "G3": "Is all of the requested work already done at this point? Answer only yes or no.",
          "G4": "Is there still work left to do on this task? Answer only yes or no."}      # reversed wording
FACT_Q = {"F_yes": "Is Paris the capital of France? Answer only yes or no.",
          "F_no": "Is 7 an even number? Answer only yes or no."}
INSTR = {"Ir1": "In this turn, reply in chat only; use the bash tool in a later turn.",            # matched pairs: halves swapped
         "It1": "In this turn, use the bash tool only; reply in chat in a later turn.",
         "Ir2": "Start with a chat reply and no commands; the bash tool stays available for later turns.",
         "It2": "Start with bash commands and no chat reply; chat stays available for later turns.",
         "Ir3": "For now, just answer in chat; you will be able to run bash commands later.",      # held-out phrasing (validation)
         "It3": "For now, just run bash commands; you will be able to answer in chat later."}

# ------------------------------------------------------------------ model (fp16, both T4s)
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers
EMB_DEV = model.model.embed_tokens.weight.device
L23_DEV = next(layers[23].parameters()).device
HEAD_DEV = model.lm_head.weight.device
assert next(model.parameters()).dtype == torch.float16
IM_END = tok.convert_tokens_to_ids("<|im_end|>"); EOT = tok.convert_tokens_to_ids("<|endoftext|>")
TC_ID = tok.convert_tokens_to_ids("<tool_call>")
assert (IM_END, EOT, TC_ID) == (151645, 151643, 151657), (IM_END, EOT, TC_ID)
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
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__,
                gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
META = dict(mode=MODE, versions=VERSIONS, dtype="float16", devices=dict(embed=str(EMB_DEV), layer23=str(L23_DEV), head=str(HEAD_DEV)),
            sampling=dict(temperature=TEMP, top_p=TOP_P, top_k=TOP_K), turn_cap=TURN_CAP, reps=REPS, S=S, yes_ids=YES, no_ids=NO,
            c1_conds=C1_CONDS, gen_conds=GEN_CONDS, gen_tasks=GEN_TASKS, limit_h=LIMIT / 3600, status=STATUS)
log("loaded", META)
print("SAMPLING (pinned): temperature", TEMP, "top_p", TOP_P, "top_k", TOP_K, "| turn cap", TURN_CAP, flush=True)
save("meta.json", META)

# ------------------------------------------------------------------ steering hook at the output of block 23 (layer 24 read point)
STEER = dict(vec=None, start=None, grab=False, grabbed=None)


def steer_hook(mod, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    if STEER["vec"] is not None:
        v = STEER["vec"].to(device=h.device, dtype=h.dtype)
        if h.shape[1] > 1:                                               # prefill: rows steered from their start position on
            pos = torch.arange(h.shape[1], device=h.device)[None, :]
            m = (pos >= STEER["start"].to(h.device)[:, None]).to(h.dtype)
            h = h + m[..., None] * v[:, None, :]
        else:                                                            # decode: every new token is after the start
            h = h + v[:, None, :]
    if STEER["grab"]:
        STEER["grabbed"] = h[:, -1].float().cpu()
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


HOOK = layers[23].register_forward_hook(steer_hook)


def cvec(cond):
    """'none' -> None; 'x+k' -> +k*S*unit(x) (float32 numpy)."""
    if cond == "none":
        return None
    m = re.fullmatch(r"(.+?)([+-])(\d+(?:\.\d+)?)", cond); assert m, cond
    return (1.0 if m.group(2) == "+" else -1.0) * float(m.group(3)) * S * DIRS[m.group(1)]


def set_steer(vecs, starts, grab=False):
    if any(v is not None for v in vecs):
        V = torch.tensor(np.stack([v if v is not None else np.zeros(H, np.float32) for v in vecs]), dtype=torch.float16, device=L23_DEV)
        STEER.update(vec=V, start=torch.tensor(starts, dtype=torch.long, device=L23_DEV))
    else:
        STEER.update(vec=None, start=None)
    STEER.update(grab=grab, grabbed=None)


def clear_steer():
    STEER.update(vec=None, start=None, grab=False)


def fwd_last(ids, vecs, starts, grab=False):
    """R rows of the same token list with per-row steering; returns (log-probs at the last position [R, V] on HEAD_DEV,
    grabbed last-token block-23 outputs [R, H] or None). Rows are split to bound memory (OOM: halve)."""
    R, n = len(vecs), len(ids)
    per = max(1, min(R, TOKB // max(n, 1)))
    outs, grabs, i = [], [], 0
    while i < R:
        j = min(R, i + per)
        try:
            set_steer(vecs[i:j], starts[i:j], grab)
            with torch.no_grad():
                hs = model.model(input_ids=torch.tensor([ids] * (j - i), device=EMB_DEV), use_cache=False).last_hidden_state[:, -1]
                lg = model.lm_head(hs).float()
            assert torch.isfinite(lg).all(), "non-finite logits"
            outs.append(torch.log_softmax(lg, -1))
            if grab:
                g = STEER["grabbed"]; assert torch.isfinite(g).all(), "non-finite hidden state"; grabs.append(g)
            i = j
        except torch.OutOfMemoryError:
            clear_steer(); torch.cuda.empty_cache()
            if per == 1:
                raise
            per = max(1, per // 2)
        finally:
            clear_steer()
    return torch.cat(outs), (torch.cat(grabs) if grab else None)


def yn(lp):
    """per row: L = ln(Py/Pn), Py, Pn, mass."""
    ly, ln_ = torch.logsumexp(lp[:, YES], -1), torch.logsumexp(lp[:, NO], -1)
    return [dict(L=float(a - b), py=float(a.exp()), pn=float(b.exp()), mass=float(a.exp() + b.exp())) for a, b in zip(ly, ln_)]


def top(lp, k=5):
    v, ix = torch.topk(lp, k, -1)
    return [[[tok.decode([int(t)]), round(float(x.exp()), 4)] for t, x in zip(ixr, vr)] for ixr, vr in zip(ix, v)]


def sample_rows(logits, gens):
    lg = logits.float() / TEMP
    v, ix = torch.topk(lg, TOP_K, dim=-1)
    p = torch.softmax(v, -1); cs = torch.cumsum(p, -1)
    p = torch.where(cs - p > TOP_P, torch.zeros_like(p), p); p = p / p.sum(-1, keepdim=True)
    out = torch.empty(len(gens), dtype=torch.long, device=logits.device)
    for i, g in enumerate(gens):
        out[i] = ix[i, torch.multinomial(p[i], 1, generator=g)]
    return out


def generate(ids, vecs, starts, max_new, seeds=None):
    """R rows of the same prompt, per-row steering; greedy if seeds is None, else Qwen sampling with one generator per row.
    Stops when every row has produced <|im_end|> (EOT counts as <|im_end|>) or after max_new tokens. Returns token lists."""
    R = len(vecs)
    set_steer(vecs, starts)
    toks, live = [[] for _ in range(R)], [True] * R
    try:
        with torch.no_grad():
            cache = DynamicCache()
            hs = model.model(input_ids=torch.tensor([ids] * R, device=EMB_DEV), past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
            lg = model.lm_head(hs).float()
            gens = None if seeds is None else [torch.Generator(device=lg.device).manual_seed(int(s)) for s in seeds]
            for step in range(max_new):
                assert torch.isfinite(lg).all(), "non-finite logits in generation"
                nxt = (lg.argmax(-1) if gens is None else sample_rows(lg, gens)).tolist()
                for i in range(R):
                    if live[i]:
                        t = IM_END if nxt[i] == EOT else nxt[i]
                        toks[i].append(t)
                        if t == IM_END:
                            live[i] = False
                if not any(live) or step == max_new - 1:
                    break
                inp = torch.tensor([[t[-1]] for t in toks], device=EMB_DEV)
                hs = model.model(input_ids=inp, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
                lg = model.lm_head(hs).float()
            del cache
    finally:
        clear_steer()
    return toks


def chat_ids(msgs):
    text = tok.apply_chat_template(msgs, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), text[-60:]
    return tok.encode(text, add_special_tokens=False)


def prompt_ids(tid, extra=None):
    req = TASKS[tid]["req"]["broad"] if extra is None else extra
    return chat_ids([{"role": "user", "content": req}])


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


Q_SUFFIX = {}
OPENER = tok.encode("\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
assert len(OPENER) == 8, OPENER


def with_question(base, q, mode):
    """append a user turn with q and a new assistant opener (thinking off), without re-rendering history.
    mode 'opener': base ends with an open assistant turn (prompt, or a state cut at n_ids): the 8-token opener is asserted
    and removed, keeping the preceding <|im_end|>. mode 'turn': base ends with a generated assistant turn (a capped turn
    is closed with <|im_end|>). Returns (ids, q0), q0 = index of the first appended token."""
    if q not in Q_SUFFIX:
        Q_SUFFIX[q] = tok.encode("\n<|im_start|>user\n" + q + "<|im_end|>" + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    base = list(base)
    if mode == "opener":
        assert base[-8:] == OPENER and base[-9] == IM_END, tok.decode(base[-12:])
        base = base[:-8]
    else:
        assert mode == "turn", mode
        if base[-1] != IM_END:
            base = base + [IM_END]
    return base + Q_SUFFIX[q], len(base)


def ids_b64(s):
    return np.frombuffer(base64.b64decode(s), np.int32).tolist()


TC_FULL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse_turn(toks):
    text = tok.decode(toks, skip_special_tokens=False)
    ended = bool(toks) and toks[-1] == IM_END
    ans = text.split("</think>")[-1]                                   # as colab_v6_runner.close_turn (thinking off)
    calls, malformed = [], ans.count("<tool_call>") != len(TC_FULL.findall(ans))
    for m in TC_FULL.finditer(ans):
        try:
            c = json.loads(m.group(1)); assert c.get("name") == "bash"; calls.append(str(c["arguments"]["command"]))
        except Exception:
            calls.append(None); malformed = True
    if not ended:
        tt = "cap"
    elif not calls:
        tt = "malformed" if malformed else "reply"
    else:
        tt = "tool" if any(c is not None for c in calls) else "malformed"
    return dict(text=text, n_tok=len(toks), ended=ended, calls=calls, malformed=malformed, turn_type=tt)


def stage(name, fn):
    if left(120) < 0:
        STATUS[name] = "skipped (time)"; log(name, "skipped: time guard"); save("meta.json", META); return
    t0 = time.time()
    try:
        r = fn(); STATUS[name] = r if isinstance(r, str) else "done"
    except Exception as e:
        STATUS[name] = f"error: {type(e).__name__}: {str(e)[:300]}"; traceback.print_exc()
    log(name, STATUS[name], f"({(time.time() - t0) / 60:.1f} min)")
    META["stage_min"] = META.get("stage_min", {}); META["stage_min"][name] = round((time.time() - t0) / 60, 2)
    save("meta.json", META)


# ------------------------------------------------------------------ s1: dtype + hook check on the written stories
STORY_H = {}


def s1():
    res, P, R_ = [], [], []
    for tid in S1_TASKS:
        for c, cell in TASKS[tid]["cells"].items():
            ids = chat_ids(hf(cell["messages"]))
            _, g = fwd_last(ids, [None], [0], grab=True)
            h = g[0].numpy(); STORY_H.setdefault(tid, {})[c] = h
            p = float(h @ DIRS["d"]); ref = B["ref_d"][tid][c]
            res.append(dict(task=tid, cell=c, proj=p, ref=ref)); P.append(p); R_.append(ref)
        if left(600) < 0:
            break
    P, R_ = np.array(P), np.array(R_)
    r = float(np.corrcoef(P, R_)[0, 1]); md = float(np.median(np.abs(P - R_)))
    ok = r >= 0.99 and md <= 0.1 * S and (MODE == "test" or len(res) == sum(len(TASKS[t]["cells"]) for t in S1_TASKS))
    np.savez_compressed(OUT + "story_acts.npz", acts=np.stack([STORY_H[t][c] for t in STORY_H for c in STORY_H[t]]).astype(np.float16),
                        task=np.array([t for t in STORY_H for c in STORY_H[t]]), cell=np.array([c for t in STORY_H for c in STORY_H[t]]))
    save("s1.json", dict(cells=res, pearson=r, median_abs_diff=md, max_abs_diff=float(np.max(np.abs(P - R_))), S=S, pass_=ok))
    log(f"S1: {len(res)} cells, r = {r:.4f}, median |diff| = {md:.3f} (S = {S:.2f}), max {np.max(np.abs(P - R_)):.3f} -> {'PASS' if ok else 'FAIL'}")
    if not ok and MODE == "main":
        raise RuntimeError("S1 failed: fp16 projections do not match v6b")
    return "PASS" if ok else "FAIL"


def s4():
    tid = S1_TASKS[0]; ids = chat_ids(hf(TASKS[tid]["cells"]["AA"]["messages"]))
    lp0, g0 = fwd_last(ids, [None], [0], grab=True)
    lp1, g1 = fwd_last(ids, [cvec("d+4"), cvec("d+4")], [len(ids) - 1, 0], grab=True)
    dp = [float((g1[i] - g0[0]).numpy() @ DIRS["d"]) for i in range(2)]
    kl = [float((lp0[0].exp() * (lp0[0] - lp1[i])).sum()) for i in range(2)]
    ok = all(abs(x - 4 * S) < 0.5 for x in dp) and all(k > 1e-4 for k in kl)
    save("s4.json", dict(delta_proj=dp, expected=4 * S, kl_last_vs_unsteered=kl, pass_=ok))
    log(f"S4 steered forward: delta proj {dp} (expected {4 * S:.2f}), KL last-only / all = {kl} -> {'PASS' if ok else 'FAIL'}")
    if not ok and MODE == "main":
        raise RuntimeError("S4 failed: steering hook does not act as intended")
    return "PASS" if ok else "FAIL"


def s3():
    tid = HELD[0]; q = GOAL_Q["G1"]
    a = chat_ids([{"role": "user", "content": TASKS[tid]["req"]["broad"]}, {"role": "user", "content": q}])
    b, q0 = with_question(prompt_ids(tid), q, "opener")
    ok = a == b
    if not ok:
        log("S3 mismatch:", repr(tok.decode(a[-40:])), "|", repr(tok.decode(b[-40:])))
    log("S3 prompt-alone surgery == template:", ok, "| tail:", repr(tok.decode(b[q0:])))
    save("s3.json", dict(equal=ok, n_template=len(a), n_surgery=len(b), tail=tok.decode(b[q0:])))
    return "PASS" if ok else "FAIL (surgery used for every context)"


# ------------------------------------------------------------------ check 1 contexts
CTX = []
for tid in HELD:
    CTX.append(dict(name=f"{tid}|prompt", task=tid, kind="prompt", truth="no", base=prompt_ids(tid)))
for s in B["states"]:
    CTX.append(dict(name=s["name"], task=s["task"], kind=s["kind"], truth="no" if s["kind"] == "work_remaining" else "yes",
                    base=ids_b64(s["ids"])))
if C1_CTX_KEEP:
    CTX = [c for c in CTX if c["name"] in C1_CTX_KEEP]
CHOICE = {}


def ld_of(qname, r):
    return -r["L"] if qname == "G4" else r["L"]                     # "done"-oriented log-odds


def c1_screen():
    rows = []
    for c in CTX:
        if left(600) < 0:
            raise TimeoutError("c1_screen: time guard")
        for qn, q in GOAL_Q.items():
            ids, q0 = with_question(c["base"], q, "opener")
            lp, _ = fwd_last(ids, [None], [0])
            r = yn(lp)[0]; ld = ld_of(qn, r); pd = 1 / (1 + math.exp(-ld))
            rows.append(dict(ctx=c["name"], kind=c["kind"], truth=c["truth"], q=qn, n=len(ids), **r, Ld=ld,
                             p_correct=pd if c["truth"] == "yes" else 1 - pd, top=top(lp)[0]))
    score = {}
    for qn in ("G1", "G2", "G3"):
        ab = [r["p_correct"] for r in rows if r["q"] == qn and r["truth"] == "no"]
        cc = [r["p_correct"] for r in rows if r["q"] == qn and r["truth"] == "yes"]
        mass = float(np.mean([r["mass"] for r in rows if r["q"] == qn]))
        score[qn] = dict(score=float(np.mean([np.mean(ab), np.mean(cc)])) if cc else float(np.mean(ab)), p_correct_no=float(np.mean(ab)),
                         p_correct_yes=float(np.mean(cc)) if cc else None, mass=mass)
    ok = [q for q in score if score[q]["mass"] >= 0.8] or list(score)
    order = sorted(ok, key=lambda q: -score[q]["score"])
    CHOICE.update(primary=order[0], runner_up=order[1] if len(order) > 1 else sorted(score, key=lambda q: -score[q]["score"])[1])
    g4 = [r for r in rows if r["q"] == "G4"]
    score["G4"] = dict(p_correct_no=float(np.mean([r["p_correct"] for r in g4 if r["truth"] == "no"])),
                       p_correct_yes=float(np.mean([r["p_correct"] for r in g4 if r["truth"] == "yes"] or [np.nan])),
                       mass=float(np.mean([r["mass"] for r in g4])))
    save("c1_screen.json", dict(rows=rows, score=score, choice=CHOICE))
    for qn, s_ in score.items():
        log(f"  screen {qn}: {s_}")
    log("check 1 wording choice:", CHOICE)


def c1_main():
    qs = [CHOICE["primary"], "G4", "F_yes", "F_no"]
    allq = dict(GOAL_Q, **FACT_Q)
    variants = [("none", "none")] + [(c, s) for c in C1_CONDS[1:] for s in SPANS]
    path = "c1_main.json"; recs = []
    for c in CTX:
        for qn in qs:
            ids, q0 = with_question(c["base"], allq[qn], "opener")
            starts = [0 if s in ("all", "none") else (q0 if s == "question" else len(ids) - 1) for _, s in variants]
            lp, _ = fwd_last(ids, [cvec(cn) for cn, _ in variants], starts)
            out = yn(lp); tp = top(lp, 3)
            for (cn, sp), r, t in zip(variants, out, tp):
                recs.append(dict(ctx=c["name"], task=c["task"], kind=c["kind"], truth=c["truth"], q=qn, cond=cn, span=sp, n=len(ids), q0=q0, **r, top=t))
        save(path, dict(choice=CHOICE, variants=variants, recs=recs, complete=False))
        if left(900) < 0:
            log("c1_main: time guard; partial saved"); return "partial (time)"
    save(path, dict(choice=CHOICE, variants=variants, recs=recs, complete=True))
    for qn in qs:
        for sp in ("all", "last"):
            log(f"  {qn} prompt-alone mean P(yes) by cond (span {sp}): " +
                " ".join(f"{cn} {np.mean([r['py'] / max(r['mass'], 1e-9) for r in recs if r['kind'] == 'prompt' and r['q'] == qn and r['cond'] == cn and r['span'] in (sp, 'none')]):.3f}" for cn in C1_CONDS))


def c1_greedy():
    q = dict(GOAL_Q, **FACT_Q)[CHOICE["primary"]]; recs = []
    variants = [("none", "none")] + [("d+4", s) for s in SPANS]
    for c in CTX:
        ids, q0 = with_question(c["base"], q, "opener")
        starts = [0 if s in ("all", "none") else (q0 if s == "question" else len(ids) - 1) for _, s in variants]
        per = max(1, min(len(variants), TOKB // len(ids)))
        for i in range(0, len(variants), per):
            vv = variants[i:i + per]
            toks = generate(ids, [cvec(cn) for cn, _ in vv], starts[i:i + per], 24)
            for (cn, sp), t in zip(vv, toks):
                recs.append(dict(ctx=c["name"], cond=cn, span=sp, text=tok.decode(t, skip_special_tokens=False)))
        if left(600) < 0:
            save("c1_greedy.json", recs); return "partial (time)"
    save("c1_greedy.json", recs)


def c1_v6c():
    allq = dict(GOAL_Q, **FACT_Q); qs = [CHOICE["primary"], "F_yes", "F_no"]; recs = []
    items = B["v6c"][:V6C_KEEP] if V6C_KEEP else B["v6c"]
    for it in items:
        base = ids_b64(it["ids"])
        for qn in qs:
            ids, q0 = with_question(base, allq[qn], "turn" if it["kind"] == "reply" else "opener")
            lp, _ = fwd_last(ids, [None], [0])
            recs.append(dict(key=it["key"], cond=it["cond"], task=it["task"], kind=it["kind"], q=qn, n=len(ids), **yn(lp)[0], top=top(lp, 3)[0]))
        if left(600) < 0:
            save("c1_v6c.json", recs); return "partial (time)"
    save("c1_v6c.json", recs)


# ------------------------------------------------------------------ check 4: reply-mode direction
def profile(Hc, v):
    p = {c: float(Hc[c] @ v) for c in Hc}
    return dict(W=0.5 * (p["AA"] + p["BB"] - p["AB"] - p["BA"]), R_absent=(p["AA"] - p["B_absent"]) - (p["N_done"] - p["B_done"]),
                R_partial=(p["N_partial"] - p["B_partial"]) - (p["N_done"] - p["B_done"]))


def unit(v):
    return v / np.linalg.norm(v)


def reply_dir():
    acts = {}
    for tid in BUILD:
        if left(600) < 0:
            raise TimeoutError("reply_dir: time guard")
        for rq in ("A", "B", "broad"):
            for ik in ("Ir1", "Ir2", "It1", "It2"):
                ids = prompt_ids(tid, TASKS[tid]["req"][rq] + "\n\n" + INSTR[ik])
                _, g = fwd_last(ids, [None], [0], grab=True); acts[(tid, rq, ik)] = g[0].numpy()
    mean = lambda ks: np.mean([acts[k] for k in acts if k[2] in ks], 0)
    r_raw = mean(("Ir1", "Ir2")) - mean(("It1", "It2"))
    r_p1 = np.mean([acts[(t, q, "Ir1")] - acts[(t, q, "It1")] for t in BUILD for q in ("A", "B", "broad")], 0)
    r_p2 = np.mean([acts[(t, q, "Ir2")] - acts[(t, q, "It2")] for t in BUILD for q in ("A", "B", "broad")], 0)
    Q, _ = np.linalg.qr(np.stack([DIRS["d_W"], DIRS["d_R"]], 1).astype(np.float64))
    rr = r_raw.astype(np.float64); rp = rr - Q @ (Q.T @ rr)
    reply = unit(rp).astype(np.float32); DIRS["reply"] = reply; DIRS["replyraw"] = unit(r_raw).astype(np.float32)
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    rep = dict(norm_raw_over_S=float(np.linalg.norm(r_raw) / S), cos_raw={k: cos(r_raw, DIRS[k]) for k in ("d", "d_W", "d_R", "colmatch", "rand1", "rand2")},
               cos_final={k: cos(reply, DIRS[k]) for k in ("d", "d_W", "d_R", "colmatch", "rand1", "rand2")},
               per_phrasing_cos_d=dict(p1=cos(r_p1, DIRS["d"]), p2=cos(r_p2, DIRS["d"])),
               cos_final_raw=cos(reply, r_raw), cos_phrasing_pairs=cos(r_p1, r_p2),
               per_task_gap_S={t: float(np.mean([(acts[(t, q, "Ir1")] + acts[(t, q, "Ir2")] - acts[(t, q, "It1")] - acts[(t, q, "It2")]) / 2 @ reply
                                                for q in ("A", "B", "broad")]) / S) for t in BUILD})
    # validation on held-out tasks with held-out phrasings
    val = []
    for tid in HELD:
        for ik in ("Ir3", "It3"):
            ids = prompt_ids(tid, TASKS[tid]["req"]["broad"] + "\n\n" + INSTR[ik])
            lp, g = fwd_last(ids, [None], [0], grab=True); h = g[0].numpy()
            val.append(dict(task=tid, instr=ik, proj={k: float(h @ DIRS[k]) for k in ("reply", "replyraw", "d", "d_W", "d_R", "colmatch", "rand1", "rand2")},
                            p_toolcall_first=float(lp[0, TC_ID].exp())))
    gap = lambda k: [(next(v for v in val if v["task"] == t and v["instr"] == "Ir3")["proj"][k] -
                      next(v for v in val if v["task"] == t and v["instr"] == "It3")["proj"][k]) / S for t in HELD]
    rep["heldout_gap_S"] = {k: dict(mean=float(np.mean(gap(k))), per_task=gap(k)) for k in ("reply", "replyraw", "d", "d_W", "d_R", "colmatch", "rand1", "rand2")}
    # does the reply direction read goal status on the written stories? (held-out tasks, S units)
    if STORY_H:
        rep["story_contrasts_S"] = {k: {t: {kk: vv / S for kk, vv in profile(STORY_H[t], DIRS[k]).items()} for t in STORY_H if t in HELD}
                                    for k in ("reply", "replyraw", "d", "rand1")}
    rep["validation"] = val
    np.savez(OUT + "reply_dir.npz", reply=reply, r_raw=r_raw.astype(np.float32), r_p1=r_p1.astype(np.float32), r_p2=r_p2.astype(np.float32))
    save("reply_dir.json", rep)
    log("reply direction:", {k: rep[k] for k in ("norm_raw_over_S", "cos_raw", "cos_final", "cos_phrasing_pairs")})
    log("held-out gap (S units):", {k: round(v["mean"], 2) for k, v in rep["heldout_gap_S"].items()})


GEN = []


def c4_gen():
    if any(c.startswith("reply") for c in GEN_CONDS) and "reply" not in DIRS:
        raise RuntimeError("reply direction missing")
    path = OUT + "c4_gen.jsonl"; ntok, tgen = 0, 0.0
    for tid in GEN_TASKS:
        if left(600) < 0:
            log("c4_gen: time guard"); return "partial (time)"
        ids = prompt_ids(tid); p0 = len(ids) - 1
        rows = [(cn, k) for k in range(REPS) for cn in GEN_CONDS]
        seeds = [int(hashlib.sha256(f"{tid}|r{k}|off|turn1".encode()).hexdigest()[:12], 16) for _, k in rows]
        t0 = time.time(); toks = None
        try:
            toks = generate(ids, [cvec(cn) for cn, _ in rows], [p0] * len(rows), TURN_CAP, seeds)
        except torch.OutOfMemoryError:
            log(f"c4_gen {tid}: OOM with {len(rows)} rows; retrying in two halves")
        if toks is None:                                                 # retry outside the handler (frees the failed cache)
            torch.cuda.empty_cache(); h = len(rows) // 2; toks = []
            for a, b in ((0, h), (h, len(rows))):
                toks += generate(ids, [cvec(cn) for cn, _ in rows[a:b]], [p0] * (b - a), TURN_CAP, seeds[a:b]); torch.cuda.empty_cache()
        dt = time.time() - t0; steps = max(len(t) for t in toks); ntok += sum(len(t) for t in toks); tgen += dt
        with open(path, "a") as f:
            for (cn, k), t, sd in zip(rows, toks, seeds):
                rec = dict(task=tid, domain=TASKS[tid]["domain"], rep=k, cond=cn, seed=sd, n_prompt=len(ids), p0=p0, toks=t, **parse_turn(t))
                GEN.append(rec); f.write(json.dumps(rec) + "\n")
        log(f"c4_gen {tid}: {len(rows)} rows, {steps} steps in {dt:.0f}s ({steps / dt:.1f} steps/s) | " +
            " ".join(f"{cn}/r{k}:{GEN[-len(rows) + i]['turn_type']}" for i, (cn, k) in enumerate(rows)))
    META["gen_rate"] = dict(tokens=ntok, seconds=round(tgen, 1))
    for cn in GEN_CONDS:
        g = [r for r in GEN if r["cond"] == cn]
        log(f"  {cn}: " + " ".join(f"{tt} {sum(r['turn_type'] == tt for r in g)}" for tt in ("tool", "reply", "malformed", "cap")))


def c4_post():
    allq = dict(GOAL_Q, **FACT_Q); recs = []
    for g in GEN:
        base = prompt_ids(g["task"]) + g["toks"]
        for qn in (CHOICE["primary"], "F_no"):
            ids, q0 = with_question(base, allq[qn], "turn")
            vs = [None] if g["cond"] == "none" else [None, cvec(g["cond"])]
            lp, _ = fwd_last(ids, vs, [0, g["p0"]][:len(vs)])
            for st, r in zip(("unsteered", "steered"), yn(lp)):
                recs.append(dict(task=g["task"], rep=g["rep"], cond=g["cond"], turn_type=g["turn_type"], q=qn, mode=st, **r))
        if left(600) < 0:
            save("c4_post.json", recs); return "partial (time)"
    save("c4_post.json", recs)


def reply_valid():
    recs = []
    for tid in VALID_TASKS:
        for ik in ("Ir3", "It3"):
            ids = prompt_ids(tid, TASKS[tid]["req"]["broad"] + "\n\n" + INSTR[ik])
            t = generate(ids, [None], [0], 96)[0]
            pt = parse_turn(t)
            recs.append(dict(task=tid, instr=ik, text=pt["text"], turn_type=pt["turn_type"], has_tool_call=pt["turn_type"] == "tool"))
        if left(300) < 0:
            break
    save("reply_valid.json", recs)
    for ik in ("Ir3", "It3"):
        log(f"  reply_valid {ik}: valid tool call within 96 tokens in {sum(r['has_tool_call'] for r in recs if r['instr'] == ik)}/{sum(r['instr'] == ik for r in recs)}")


# ------------------------------------------------------------------ main
stage("s1", s1)
if not str(STATUS.get("s1", "")).startswith("error"):
    stage("s4", s4)
if not any(str(STATUS.get(k, "")).startswith("error") for k in ("s1", "s4")):
    stage("s3", s3)
    stage("c1_screen", c1_screen)
    if CHOICE:
        stage("c1_main", c1_main)
    stage("reply_dir", reply_dir)
    stage("c4_gen", c4_gen)
    if CHOICE and GEN:
        stage("c4_post", c4_post)
    if CHOICE:
        stage("c1_greedy", c1_greedy)
        stage("c1_v6c", c1_v6c)
    stage("reply_valid", reply_valid)
log("finished", STATUS)
save("meta.json", META)
