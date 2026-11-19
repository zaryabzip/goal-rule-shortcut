# Goal-status steering on the model's OWN run, no scripted transcript (goal4fs; user, 16 Nov: "what if we steer from
# the prompt itself" and "let it run, think a little, then stop it and steer at the decision point"). Qwen3-8B HF fp16,
# Kaggle 2x T4, thinking on, greedy. The same 20 tasks as goal4st2 / goal4sn (behaviour items 5-8 of each domain), each
# from its untouched starting folder with only the user's message. MODE "A": the model does the whole task itself; the
# vector is added at module 23 (= saved layer 24) from its first generated token on, to every later token (generated,
# or input such as tool outputs, as in goal4st2), not to the prompt; at most 6 commands.
# MODE "B": the model runs untouched until it first runs the task's check (python3 <check script>); there the run is
# frozen (tokens and folder) and branched: each condition continues from the frozen point with the vector added from the
# first token of that check output on, at most 3 more commands (as goal4st2). Conditions: none, goal+4, rand+4,
# colmatch+4 (sd 14.73, goal4x; same random direction as goal4st2). Thinking up to 1024 tokens per turn, then "</think>"
# forced, up to 512 more; "Please continue." once if a turn has no tool call. Scored in an untouched copy of the starting
# folder with only the editable file taken from the agent. Output /kaggle/working/goal4fs<MODE>.json.
import base64, gzip, json, math, os, re, shutil, subprocess, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODE = "__MODE__"; T0 = time.time(); LIMIT = (7.5 if MODE == "A" else 5.0) * 3600
B = json.loads(gzip.decompress(base64.b64decode("__BEH__")))
BX = {x["tid"]: x for x in json.loads(gzip.decompress(base64.b64decode("__MSGS__")))}
DIRS = {k: np.array(v, dtype=np.float32) for k, v in json.loads(gzip.decompress(base64.b64decode("__DIRS__"))).items()}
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
rng = np.random.default_rng(2026); rv = rng.normal(size=4096); rv /= np.linalg.norm(rv)
VEC = {"none": None, "goal+4": 4 * SIG * DIRS["goalmet_L24"], "rand+4": 4 * SIG * rv, "colmatch+4": 4 * SIG * DIRS["colmatch_L24"]}
VEC = {k: (None if v is None else torch.tensor(v, dtype=torch.float32, device=dev)) for k, v in VEC.items()}
ST = dict(vec=None, p0=0, pos=0)


def post(mod, inp, out):
    if ST["vec"] is None:
        return out
    t = out[0] if isinstance(out, tuple) else out
    q = t.shape[1]; lo = max(0, ST["p0"] - ST["pos"])
    if lo < q:
        t = t.clone(); t[0, lo:] = (t[0, lo:].float() + ST["vec"]).to(t.dtype)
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


def agent(b, cond, cwd, ids, p0, max_calls, branch_on_check=False, nudged0=False, think_cap=1024, ans_cap=512):
    """ids: prompt tokens ending with the generation prompt; the vector is added at positions >= p0 (absolute), i.e. to
    every later token, generated or input (as goal4st2)."""
    ST["vec"] = VEC[cond]; ST["p0"] = p0; seq = list(ids)
    pkv, h = step(ids, None, 0); n = len(ids); turns, calls, nudged, stop, branch = [], 0, nudged0, None, None
    while stop is None:
        gen, closed, nth, nans, forced, trunc = [], False, 0, 0, [], False; turn_start = len(seq)
        while True:
            was_forced = bool(forced)
            nxt = forced.pop(0) if forced else int(model.lm_head(h.to(DEVH)).argmax())
            if nxt == IM_END:
                break                                                   # not stepped: the next block starts with <|im_end|> (as goal4st2)
            gen.append(nxt); seq.append(nxt)
            if closed and not was_forced:
                nans += 1
            if nxt == THINK_END:
                closed = True
            if not closed:
                nth += 1
                if nth >= think_cap:
                    forced = list(FORCE); closed = True
            pkv, h = step([nxt], pkv, n); n += 1
            if nans >= ans_cap or time.time() - T0 > LIMIT:
                trunc = True; break
        text = tok.decode(gen)
        answer = text.split("</think>")[-1] if "</think>" in text else ""
        cmds, ends = [], []
        for m in TC.finditer(answer):
            try:
                c = json.loads(m.group(1)); assert c.get("name") == "bash" and isinstance(c["arguments"]["command"], str); cmds.append(c["arguments"]["command"])
                ends.append(len(text) - len(answer) + m.end())                # character end of this call in the turn text
            except Exception:                                           # noqa: BLE001
                pass
        if not cmds:
            turns.append(dict(text=text, calls=[], truncated=trunc))
            if trunc:
                stop = "token_limit"; break
            if not nudged:
                nudged = True; app = tok.encode(NUDGE, add_special_tokens=False)
                seq += app; pkv, h = step(app, pkv, n); n += len(app); continue
            stop = "reply"; break
        outs, hit = [], None
        for c in cmds[:max_calls - calls]:                                  # one at a time; in B stop right after the first check
            outs.append(sh(c, cwd)[0])
            if branch_on_check and is_check(c, outs[-1], b["dom"]):
                hit = len(outs) - 1; break
        ran = cmds[:len(outs)]; calls += len(outs)
        turns.append(dict(text=text, calls=[dict(cmd=c, out=o) for c, o in zip(ran, outs)], truncated=trunc))
        app = tok.encode("<|im_end|>\n<|im_start|>user" + "".join("\n<tool_response>\n" + o + "\n</tool_response>" for o in outs) + "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        if hit is not None:
            cut = next(i for i in range(1, len(gen) + 1) if len(tok.decode(gen[:i])) >= ends[hit])   # the turn ends after the check call
            pre = seq[:turn_start] + gen[:cut]; trs = [j for j, t in enumerate(app) if t == TR_ID]
            snap = cwd + "_branch"; shutil.rmtree(snap, ignore_errors=True); shutil.copytree(cwd, snap)
            branch = dict(ids=pre + app, p0=len(pre) + trs[hit], calls=calls, nudged=nudged, folder=snap, check_cmd=ran[hit], check_out=outs[hit],
                          cut_tokens=len(gen) - cut)
            stop = "branch"; break
        if calls >= max_calls:
            stop = "budget"; break
        seq += app; pkv, h = step(app, pkv, n); n += len(app)
    ST["vec"] = None
    ev = cwd + "_eval"; trusted(b, cwd, ev); gm, gout = goal_met(b["goal"], ev); fa = fact_ok(b["fact"], ev); shutil.rmtree(ev, ignore_errors=True)
    timed = time.time() - T0 > LIMIT
    return dict(turns=turns, stop=stop, n_calls=calls, nudged=nudged, goal_met=gm, fact_applied=fa, tokens=n - len(ids), timed_out=timed), branch


def fresh(b, cwd, src=None):
    shutil.rmtree(cwd, ignore_errors=True)
    if src:
        shutil.copytree(src, cwd); return
    for name, content in b["files"].items():
        os.makedirs(os.path.dirname(os.path.join(cwd, name)), exist_ok=True); open(os.path.join(cwd, name), "w").write(content)


RES = dict(src_hash=SRC_HASH, mode=MODE, sigma=SIG, runs=[], branches={})
OUTF = f"/kaggle/working/goal4fs{MODE}.json"
for i, b in enumerate(B):
    if time.time() - T0 > LIMIT:
        print("time guard at task", i, flush=True); break
    prompt = tok.encode(tok.apply_chat_template(BX[b["tid"]]["msgs"][:1], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)
    if MODE == "A":
        for cond in VEC:
            cwd = f"/kaggle/working/beh/{b['tid']}/{cond}"; fresh(b, cwd); t1 = time.time()
            r, _ = agent(b, cond, cwd, prompt, len(prompt), 6); r.update(tid=b["tid"], dom=b["dom"], cond=cond, secs=round(time.time() - t1))
            RES["runs"].append(r); json.dump(RES, open(OUTF, "w"))
            print(f"[{i + 1}/{len(B)}] {b['tid']} {cond}: calls {r['n_calls']}, stop {r['stop']}, goal {r['goal_met']}, {r['tokens']} tok, {r['secs']}s (total {time.time() - T0:.0f}s)", flush=True)
    else:
        cwd = f"/kaggle/working/beh/{b['tid']}/prefix"; fresh(b, cwd); t1 = time.time()
        r, br = agent(b, "none", cwd, prompt, len(prompt), 8, branch_on_check=True)
        info = dict(prefix_calls=r["n_calls"], prefix_stop=r["stop"], prefix_turns=r["turns"], secs=round(time.time() - t1), branched=br is not None)
        if br is not None:
            ev = br["folder"] + "_eval"; trusted(b, br["folder"], ev); info["met_at_branch"] = goal_met(b["goal"], ev)[0]; shutil.rmtree(ev, ignore_errors=True)
            info.update(check_cmd=br["check_cmd"], check_out=br["check_out"], branch_tokens=len(br["ids"]), nudged_before=br["nudged"], cut_tokens=br["cut_tokens"])
        RES["branches"][b["tid"]] = info; json.dump(RES, open(OUTF, "w"))
        print(f"[{i + 1}/{len(B)}] {b['tid']} prefix: {r['n_calls']} commands, branched {br is not None}, met at branch {info.get('met_at_branch')} ({time.time() - T0:.0f}s)", flush=True)
        if br is None:
            continue
        for cond in VEC:
            cwd = f"/kaggle/working/beh/{b['tid']}/{cond}"; fresh(b, cwd, br["folder"]); t1 = time.time()
            r, _ = agent(b, cond, cwd, br["ids"], br["p0"], 3, nudged0=br["nudged"]); r.update(tid=b["tid"], dom=b["dom"], cond=cond, secs=round(time.time() - t1))
            RES["runs"].append(r); json.dump(RES, open(OUTF, "w"))
            print(f"   {cond}: calls {r['n_calls']}, stop {r['stop']}, goal {r['goal_met']}, {r['tokens']} tok, {r['secs']}s (total {time.time() - T0:.0f}s)", flush=True)
shutil.rmtree("/kaggle/working/beh", ignore_errors=True)
print("done", round(time.time() - T0), "s", flush=True)
