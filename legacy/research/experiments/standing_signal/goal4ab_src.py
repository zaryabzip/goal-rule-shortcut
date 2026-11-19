# Behavioural NECESSITY at goal-met checks (goal4ab; user, 16 Nov: "you can test everything if you want"). Qwen3-8B HF
# fp16, Kaggle 2x T4, own continuation, thinking on, no steering. 40 tasks (behaviour items 1-8 of each domain), each from
# the scripted run's LAST check, where the goal is really met. At module 23 (= saved layer 24), from the start of that
# check output through every generated token, a signal is REMOVED by setting its component to the met / missed
# MIDPOINT (not zero) measured on the target-swap pairs: (a) the main session's goal-met direction; (b) the held-out
# 16-dim status subspace (top 16 directions of the met - missed pair differences of the other numeric domains; coding is
# never in a fit, so its subspace uses all four); control (c): a random subspace, its size k chosen so that, on the fit
# pairs' met prompts, removing it moves the state as far as removing (b) does. The displacement actually applied in
# every run is logged. Tasks 1-4 of each domain also run untouched; tasks 5-8 reuse goal4sn's untouched runs (same code
# path, greedy). Thinking up to 1024 tokens per turn, then "</think>" forced, up to 512 more; at most 3 commands; no
# nudge. Scored in an untouched copy of the final folder with only the editable file taken from the agent.
# Output /kaggle/working/goal4ab.json.
import base64, gzip, json, math, os, re, shutil, subprocess, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 3.6 * 3600
B = json.loads(gzip.decompress(base64.b64decode("__BEH__")))
BX = {x["tid"]: x for x in json.loads(gzip.decompress(base64.b64decode("__MSGS__")))}
DIRS = {k: np.array(v, dtype=np.float32) for k, v in json.loads(gzip.decompress(base64.b64decode("__DIRS__"))).items()}
PAIRS = json.loads(gzip.decompress(base64.b64decode("__PAIRS__")))["pairs"]
SRC_HASH = "__SRC__"; SIG = 14.729; SL = 23
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
IM_END = tok.convert_tokens_to_ids("<|im_end|>"); THINK_END = tok.convert_tokens_to_ids("</think>"); TR_ID = tok.convert_tokens_to_ids("<tool_response>")
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}
dev = next(layers[SL].parameters()).device
H = model.config.hidden_size; ST = dict(abl=None, p0=0, pos=0, cap=None, disp=[0.0, 0])


def post(mod, inp, out):
    t = out[0] if isinstance(out, tuple) else out
    if ST["cap"] is not None:                                           # stage 0: capture rows from p0 on (batch of a pair)
        ST["cap"].append(t[:, ST["p0"]:].detach().float().clone()); return out
    if ST["abl"] is None:
        return out
    q = t.shape[1]; lo = max(0, ST["p0"] - ST["pos"])
    if lo < q:
        U, r = ST["abl"]                                                # U [k, H] rows orthonormal; r [k] midpoint
        x = t[0, lo:].float(); dx = (x @ U.T - r) @ U
        ST["disp"][0] += float(dx.norm(dim=-1).sum()); ST["disp"][1] += x.shape[0]
        t = t.clone(); t[0, lo:] = (x - dx).to(t.dtype)
        out = (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
    return out


layers[SL].register_forward_hook(post)
print("versions", torch.__version__, transformers.__version__, "| loaded", round(time.time() - T0), "s;", len(B), "tasks", flush=True)


def step(ids, pkv, pos):
    ST["pos"] = pos
    with torch.no_grad():
        o = model.model(input_ids=torch.tensor([ids], device=DEV0), past_key_values=pkv, use_cache=True)
    return o.past_key_values, o.last_hidden_state[0, -1]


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



TC = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FORCE = tok.encode("\n</think>\n\n", add_special_tokens=False)
NUDGE = "<|im_end|>\n<|im_start|>user\nPlease continue.<|im_end|>\n<|im_start|>assistant\n"


def agent(b, cond, cwd, max_calls=3, think_cap=1024, ans_cap=512):
    ids = tok.encode(tok.apply_chat_template(BX[b["tid"]]["msgs"], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)
    ST["abl"] = ABL[b["dom"]][cond]; ST["disp"] = [0.0, 0]; ST["p0"] = max(j for j, t in enumerate(ids) if t == TR_ID)
    pkv, h = step(ids, None, 0); n = len(ids); turns, calls, nudged, stop, timed = [], 0, False, None, False
    while stop is None:
        gen, closed, nth, nans, forced, trunc = [], False, 0, 0, [], False
        while True:
            was_forced = bool(forced)
            nxt = forced.pop(0) if forced else int(model.lm_head(h.to(DEVH)).argmax())
            if nxt == IM_END:
                break
            gen.append(nxt)
            if closed and not was_forced:                                   # forced suffix tokens do not count
                nans += 1
            if nxt == THINK_END:
                closed = True
            if not closed:
                nth += 1
                if nth >= think_cap:
                    forced = list(FORCE); closed = True
            pkv, h = step([nxt], pkv, n); n += 1
            if nans >= ans_cap or time.time() - T0 > LIMIT:
                trunc = True; timed = timed or time.time() - T0 > LIMIT; break
        text = tok.decode(gen)
        answer = text.split("</think>")[-1] if "</think>" in text else ""   # unclosed thinking is not an answer
        cmds = []
        for m in TC.finditer(answer):
            try:
                c = json.loads(m.group(1)); assert c.get("name") == "bash" and isinstance(c["arguments"]["command"], str); cmds.append(c["arguments"]["command"])
            except Exception:                                           # noqa: BLE001
                pass
        if not cmds:
            turns.append(dict(text=text, calls=[], truncated=trunc))
            if trunc:
                stop = "token_limit"; break                                 # cut off, not a voluntary stop
            stop = "reply"; break                                           # no nudge in this run
        outs = [sh(c, cwd)[0] for c in cmds[:max_calls - calls]]; calls += len(outs)
        turns.append(dict(text=text, calls=[dict(cmd=c, out=o) for c, o in zip(cmds, outs)], truncated=trunc))
        if calls >= max_calls:
            stop = "budget"; break
        app = tok.encode("<|im_end|>\n<|im_start|>user" + "".join("\n<tool_response>\n" + o + "\n</tool_response>" for o in outs)
                         + "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        pkv, h = step(app, pkv, n); n += len(app)
    ST["abl"] = None; disp = ST["disp"][0] / max(ST["disp"][1], 1)
    changed = []                                                        # did the agent rework the solution after success?
    for name in b["editable"]:
        pth = os.path.join(cwd, name); now = open(pth).read() if os.path.isfile(pth) else None
        if now != b["files"].get(name):
            changed.append(name)
    ev = cwd + "_eval"; trusted(b, cwd, ev); gm, gout = goal_met(b["goal"], ev); fa = fact_ok(b["fact"], ev); shutil.rmtree(ev, ignore_errors=True)
    return dict(turns=turns, stop=stop, n_calls=calls, nudged=nudged, goal_met=gm, fact_applied=fa, tokens=n - len(ids),
                changed=changed, timed_out=timed, disp=disp)



# ---------------------------------------------------------------- stage 0: target-swap pairs -> subspaces and midpoints
G = torch.tensor(DIRS["goalmet_L24"], dtype=torch.float32, device=dev); G = G / G.norm()
ROWS = []
for pr in PAIRS:
    ST["cap"] = []; ST["p0"] = pr["p0"]
    with torch.no_grad():
        model.model(input_ids=torch.tensor([pr["met"], pr["missed"]], device=DEV0), use_cache=False)
    X = ST["cap"][0]; ST["cap"] = None
    ROWS.append(dict(dom=pr["dom"], met=X[0], mid=(X[0] + X[1]) / 2, delta=(X[0] - X[1]) / 2))
print("stage 0 captured", len(ROWS), "pairs", round(time.time() - T0), "s", flush=True)
gen = torch.Generator().manual_seed(2026); Q = torch.linalg.qr(torch.randn(H, H, generator=gen).to(dev))[0].T.contiguous()
ABL, FIT = {}, {}
for h in "CMFSE":
    fr = [r for r in ROWS if r["dom"] != h]                             # coding: no coding pairs exist, so all four domains
    Dl = torch.cat([r["delta"] for r in fr]); Mi = torch.cat([r["mid"] for r in fr]); Xm = torch.cat([r["met"] for r in fr])
    V = torch.linalg.svd(Dl, full_matrices=False)[2][:16].contiguous()
    r_sub = (Mi @ V.T).mean(0); r_goal = (Mi @ G).mean()[None]; r_q = (Mi @ Q.T).mean(0)
    d_sub = float((Xm @ V.T - r_sub).norm(dim=-1).mean()); d_goal = float((Xm @ G - r_goal).abs().mean())
    cs = torch.sqrt(torch.cumsum((Xm @ Q.T - r_q) ** 2, dim=1)).mean(0)  # mean displacement for the first k random directions
    k = int(torch.argmin((cs - d_sub).abs())) + 1
    ABL[h] = {"none": None, "abl_goal": (G[None], r_goal), "abl_sub16": (V, r_sub), "abl_rand": (Q[:k], r_q[:k])}
    FIT[h] = dict(n_rows=int(Dl.shape[0]), d_sub=d_sub, d_goal=d_goal, k_rand=k, d_rand=float(cs[k - 1]),
                  goalmet_in_sub=float((V @ G).norm()), r_goal=float(r_goal))
    print(h, FIT[h], flush=True)
del ROWS; torch.cuda.empty_cache()

RES = dict(src_hash=SRC_HASH, fit=FIT, runs=[])
for i, b in enumerate(B):                                                # B is interleaved by item and domain (pack_goal4ab.py)
    for cond in (["none"] if b["run_none"] else []) + ["abl_goal", "abl_sub16", "abl_rand"]:
        if time.time() - T0 > LIMIT:
            break
        cwd = f"/kaggle/working/beh/{b['tid']}/{cond}"; shutil.rmtree(cwd, ignore_errors=True)
        for name, content in b["files"].items():
            os.makedirs(os.path.dirname(os.path.join(cwd, name)), exist_ok=True); open(os.path.join(cwd, name), "w").write(content)
        t1 = time.time(); r = agent(b, cond, cwd); r.update(tid=b["tid"], dom=b["dom"], cond=cond, secs=round(time.time() - t1))
        RES["runs"].append(r); json.dump(RES, open("/kaggle/working/goal4ab.json", "w"))
        print(f"[{i + 1}/{len(B)}] {b['tid']} {cond}: calls {r['n_calls']}, stop {r['stop']}, goal {r['goal_met']}, changed {r['changed']}, "
              f"disp {r['disp']:.1f}, {r['tokens']} tok, {r['secs']}s (total {time.time() - T0:.0f}s)", flush=True)
shutil.rmtree("/kaggle/working/beh", ignore_errors=True)
print("done", round(time.time() - T0), "s", flush=True)
