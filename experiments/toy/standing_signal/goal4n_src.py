# Goal v4 NEURON removal during the model's own continuation (user, 14 Nov: "I guess you can queue that too").
# Same agent loop, scoring and checks as goal4_src.py (read its header). No footprint pass: the neuron sets come from
# the goal4s run (pack_goal4n.py): per held-out domain, the neurons whose request footprint is most consistent across the
# other four domains (half that rise, half that fall with the request present), k = 64 / 256 / 1024, and as many random
# neurons with the same count per layer. Removal = each neuron's activation minus its own mean request footprint on the
# training domains (its level without the request), at every position after the request, request visible.
# Conditions: clean, sel64, rand64, sel256, rand256, sel1024, rand1024. Output /kaggle/working/goal4n.json.
import base64, gzip, hashlib, json, math, os, re, shutil, subprocess, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 10 * 3600
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
B = json.loads(gzip.decompress(base64.b64decode("__BEH__")))
NEUR = json.loads(gzip.decompress(base64.b64decode("__NEUR__")))
TODO = json.loads("__TODO__")                                             # task ids to run in this shard
IN_HASH = hashlib.sha256(json.dumps([[r["key"], r["ids"], r["cuts"], r["region"], r["classes"], r["kind"], r["order"]]
                                      for r in P]).encode()).hexdigest()
B_HASH = hashlib.sha256(json.dumps(B, sort_keys=True).encode()).hexdigest()       # the complete behaviour specification
SRC_HASH = "__SRC__"                                                       # sha256 of goal4_src.py before packing
KEYS = [r["key"] for r in P]
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); LAY = [9, 12, 15, 18, 21, 24, 27, 30]
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
OUT = "/kaggle/working/"
KINDS = "CMFSE"
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__)
print("versions", VERSIONS, "| neuron sets", {k: len(v) for k, v in NEUR["C"].items()}, "| loaded", round(time.time() - T0), "s;", len(P), "transcripts,", len(B), "behaviour items;",
      len(TODO), "tasks in this shard", flush=True)

ST = {"mask": None, "mask_dev": {}, "p0": 0, "abl": None, "keep": None, "span_end": 0, "phase": "prefix", "rem": None}


def pre(mod, args, kwargs):
    d = kwargs["hidden_states"].device
    if d not in ST["mask_dev"]:
        ST["mask_dev"][d] = ST["mask"].to(d)
    kwargs["attention_mask"] = ST["mask_dev"][d]
    return args, kwargs


def post(l):
    def f(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        q = t.shape[1]
        if ST["keep"] is not None and l in ST["keep"]:
            ST["keep"][l] = t[0].detach()
        if ST["abl"] is not None and l in ST["abl"]:
            kind, U, mu, v = ST["abl"][l]
            lo = max(0, ST["span_end"] - ST["p0"])
            if lo < q:
                x = t[0, lo:].float()
                proj = ((x - mu) @ U.T) @ U
                if kind == "size":                                      # same amount, random direction
                    proj = proj.norm(dim=-1, keepdim=True) * v
                r = ST["rem"].setdefault(str(l), {"prefix": [0.0, 0], "cont": [0.0, 0]})[ST["phase"]]
                r[0] += float((proj.norm(dim=-1) ** 2).sum()); r[1] += int(proj.shape[0])
                t = t.clone(); t[0, lo:] = (x - proj).to(t.dtype)
                out = (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return out
    return f


def pre_down(l):
    def f(mod, args):
        if ST.get("nabl") is not None and l in ST["nabl"]:
            ids_, delta = ST["nabl"][l]
            a = args[0]; lo = max(0, ST["span_end"] - ST["p0"])
            if lo < a.shape[1]:
                a = a.clone(); a[0, lo:, ids_] = (a[0, lo:, ids_].float() - delta).to(a.dtype)
                return (a,) + tuple(args[1:])
        return None
    return f


HOOKS = [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]
HOOKS += [layers[i].register_forward_hook(post(i)) for i in LAY]
HOOKS += [layers[i].mlp.down_proj.register_forward_pre_hook(pre_down(i)) for i in range(NL)]


def rows(p0, q, cut):
    """bool mask for query positions [p0, p0+q) over keys [0, p0+q); cut spans hidden from every later query."""
    m = torch.ones(q, p0 + q, dtype=torch.bool).tril(diagonal=p0)
    for a, b in cut or []:
        r0 = max(0, b - p0)
        if r0 < q:
            m[r0:, a:b] = False
    return m[None, None]


def step(ids, p0, cut, pkv=None, keep=None, cache=True):
    ST["mask"] = rows(p0, len(ids), cut); ST["mask_dev"] = {}; ST["p0"] = p0; ST["keep"] = keep
    with torch.no_grad():
        out = model.model(input_ids=torch.tensor([ids], device=DEV0), past_key_values=pkv, use_cache=cache)
    ST["keep"] = None
    return out


TURN_END = "<|im_end|>\n<|im_start|>user"
OFF_TURN = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def feed(outputs):
    return tok.encode(TURN_END + "".join("\n<tool_response>\n" + o + "\n</tool_response>" for o in outputs) + OFF_TURN,
                      add_special_tokens=False)


# ---------------------------------------------------------------- 0. checks (abort on failure)
b0 = min(B, key=lambda b: len(b["ids"]))
CHECK = {}
for name, cut in (("no cut", None), ("request cut", [tuple(b0["spans"]["goal"])]), ("irrelevant cut", [tuple(b0["spans"]["neutral"])])):
    ids = list(b0["ids"]); n = len(ids)
    o = step(ids, 0, cut)
    pkv, h = o.past_key_values, o.last_hidden_state[0, -1]
    cached = [model.lm_head(h.to(DEVH)).float()]                      # logits after the prefill and after each step
    gen = []
    for i in range(4):
        nxt = int(cached[-1].argmax()); gen.append(nxt)
        o = step([nxt], n, cut, pkv); pkv, h = o.past_key_values, o.last_hidden_state[0, -1]; n += 1
        cached.append(model.lm_head(h.to(DEVH)).float())
    app = feed(["ok"])
    o = step(app, n, cut, pkv); cached.append(model.lm_head(o.last_hidden_state[0, -1].to(DEVH)).float())
    full = ids + gen + app
    o = step(full, 0, cut, cache=False)
    pos = [len(ids) - 1 + i for i in range(5)] + [len(full) - 1]
    rec = [model.lm_head(o.last_hidden_state[0, p_].to(DEVH)).float() for p_ in pos]
    diffs = [float((a - b_).abs().max()) for a, b_ in zip(cached, rec)]
    ok = all(int(a.argmax()) == int(b_.argmax()) for a, b_ in zip(cached, rec)) and max(diffs) < 1.0
    CHECK[name] = dict(diffs=diffs, ok=ok)
    print(f"check ({name}): cached vs recomputed max |logit diff| per point {[round(d, 3) for d in diffs]}; ok {ok}", flush=True)
ids = list(b0["ids"]); n = len(ids); o = step(ids, 0, None); pkv, h = o.past_key_values, o.last_hidden_state[0, -1]; g1 = []
for i in range(8):
    nxt = int(model.lm_head(h.to(DEVH)).argmax()); g1.append(nxt)
    o = step([nxt], n, None, pkv); pkv, h = o.past_key_values, o.last_hidden_state[0, -1]; n += 1
for x in HOOKS:
    x.remove()
with torch.no_grad():
    g2 = model.generate(input_ids=torch.tensor([b0["ids"]], device=DEV0), max_new_tokens=8, do_sample=False,
                        pad_token_id=tok.eos_token_id)[0, len(b0["ids"]):].tolist()
def pre_down(l):
    def f(mod, args):
        if ST.get("nabl") is not None and l in ST["nabl"]:
            ids_, delta = ST["nabl"][l]
            a = args[0]; lo = max(0, ST["span_end"] - ST["p0"])
            if lo < a.shape[1]:
                a = a.clone(); a[0, lo:, ids_] = (a[0, lo:, ids_].float() - delta).to(a.dtype)
                return (a,) + tuple(args[1:])
        return None
    return f


HOOKS = [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]
HOOKS += [layers[i].register_forward_hook(post(i)) for i in LAY]
HOOKS += [layers[i].mlp.down_proj.register_forward_pre_hook(pre_down(i)) for i in range(NL)]
CHECK["generate"] = dict(cached=tok.decode(g1), plain=tok.decode(g2), ok=g1 == g2)
print("check: cached custom-mask greedy", repr(tok.decode(g1)), "| plain generate", repr(tok.decode(g2)), flush=True)
CHECK_OK = all(v["ok"] for v in CHECK.values())
json.dump(dict(in_hash=IN_HASH, b_hash=B_HASH, src_hash=SRC_HASH, versions=VERSIONS, check=CHECK, check_ok=CHECK_OK, runs=[]), open(OUT + "goal4n.json", "w"))
if not CHECK_OK:
    raise SystemExit("ABORT: cached generation does not match recomputation")

# ---------------------------------------------------------------- B. behaviour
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


NUDGE = "<|im_end|>\n<|im_start|>user\nPlease continue.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def agent(b, cond, cwd, max_calls=6, max_tok=384, max_nudges=2):
    ids = list(b["ids"])
    cut = {"req_mask": [tuple(b["spans"]["goal"])], "irr_mask": [tuple(b["spans"]["neutral"])]}.get(cond)
    ST["abl"] = None
    ST["nabl"] = None
    if cond != "clean":
        cfg = {}
        for l, i_, dlt in NEUR[b["dom"]][cond]:
            cfg.setdefault(l, ([], []))[0].append(i_); cfg[l][1].append(dlt)
        ST["nabl"] = {l: (torch.tensor(v[0], device=layers[l].mlp.down_proj.weight.device),
                          torch.tensor(v[1], dtype=torch.float32, device=layers[l].mlp.down_proj.weight.device)) for l, v in cfg.items()}
    ST["span_end"] = b["spans"]["goal"][1]; ST["rem"] = {}; ST["phase"] = "prefix"
    keep = {18: None}
    o = step(ids, 0, cut, keep=keep)
    proj = float("nan")
    ST["phase"] = "cont"
    pkv, h = o.past_key_values, o.last_hidden_state[0, -1]
    turns, n, calls, stop, malformed, nudges = [], len(ids), 0, None, 0, 0
    while stop is None:
        gen = []
        for i in range(max_tok):
            if time.time() - T0 > LIMIT:
                stop = "deadline"; break
            nxt = int(model.lm_head(h.to(DEVH)).argmax())
            if nxt == IM_END:
                break
            gen.append(nxt)
            o = step([nxt], n, cut, pkv); pkv, h = o.past_key_values, o.last_hidden_state[0, -1]; n += 1
        else:
            stop = "token_limit"
        text = tok.decode(gen)
        if stop is not None:
            turns.append(dict(text=text, calls=[])); break
        cmds = []
        for m in TC.finditer(text):
            try:
                c = json.loads(m.group(1))
                assert c.get("name") == "bash" and isinstance(c["arguments"]["command"], str)
                cmds.append(c["arguments"]["command"])
            except Exception:                                           # noqa: BLE001
                malformed += 1
        if not cmds:
            turns.append(dict(text=text, calls=[]))
            if nudges < max_nudges and time.time() - T0 < LIMIT:          # the same neutral nudge in every condition
                nudges += 1
                app = tok.encode(NUDGE, add_special_tokens=False)
                o = step(app, n, cut, pkv); pkv, h = o.past_key_values, o.last_hidden_state[0, -1]; n += len(app)
                continue
            stop = "malformed" if "<tool_call>" in text else "reply"; break
        outs = []
        for c in cmds[:max_calls - calls]:
            left = LIMIT - (time.time() - T0)
            if left < 5:
                stop = "deadline"; break
            outs.append(sh(c, cwd, timeout=min(60, left))[0]); calls += 1
        if stop is not None:
            turns.append(dict(text=text, calls=[dict(cmd=c, out=x) for c, x in zip(cmds, outs)])); break
        turns.append(dict(text=text, calls=[dict(cmd=c, out=x) for c, x in zip(cmds, outs)], skipped=len(cmds) - len(outs)))
        if calls >= max_calls:
            stop = "budget"; break
        if time.time() - T0 > LIMIT:
            stop = "deadline"; break
        app = feed(outs)
        o = step(app, n, cut, pkv); pkv, h = o.past_key_values, o.last_hidden_state[0, -1]; n += len(app)
    ST["abl"] = None; ST["nabl"] = None
    ev = cwd + "_eval"
    trusted(b, cwd, ev)
    gm, gout = goal_met(b["goal"], ev)
    fa = fact_ok(b["fact"], ev)
    shutil.rmtree(ev, ignore_errors=True)
    return dict(turns=turns, stop=stop, complete=stop != "deadline", n_calls=calls, malformed=malformed, nudges=nudges, goal_met=gm,
                fact_applied=fa, valid=gm and fa, goal_output=gout[-300:], proj18=proj, removed=ST["rem"], tokens=n - len(ids))


CONDS = ["clean", "sel64", "rand64", "sel256", "rand256", "sel1024", "rand1024"]
RES = dict(in_hash=IN_HASH, b_hash=B_HASH, src_hash=SRC_HASH, versions=VERSIONS, check=CHECK, check_ok=CHECK_OK, conds=CONDS, todo=TODO, runs=[])
t_beh = time.time(); done_runs = 0
for bi, b in enumerate([b for b in B if b["tid"] in TODO]):
    for cond in CONDS:
        if time.time() - T0 > LIMIT:
            break
        cwd = f"{OUT}beh/{b['tid']}/{cond}"
        shutil.rmtree(cwd, ignore_errors=True)
        for name, content in b["files"].items():
            os.makedirs(os.path.dirname(os.path.join(cwd, name)), exist_ok=True)
            open(os.path.join(cwd, name), "w").write(content)
        t1 = time.time()
        res = agent(b, cond, cwd)
        res.update(tid=b["tid"], dom=b["dom"], cond=cond, secs=round(time.time() - t1, 1))
        RES["runs"].append(res); done_runs += 1
        print(f"[{bi + 1}/{len(TODO)}] {b['tid']} {cond}: calls {res['n_calls']}, stop {res['stop']}, goal {res['goal_met']}, "
              f"fact {res['fact_applied']}, {res['tokens']} tok, {res['secs']}s (total {time.time() - T0:.0f}s)", flush=True)
        json.dump(RES, open(OUT + "goal4n.json", "w"))
    if bi == 0:
        per = (time.time() - t_beh) / max(1, done_runs)
        print(f"projected behaviour time: {per * len(CONDS) * len(TODO) / 3600:.1f} h for {len(TODO)} tasks "
              f"(remaining budget {(LIMIT - (time.time() - T0)) / 3600:.1f} h)", flush=True)
    if time.time() - T0 > LIMIT:
        print("time guard: stopping after", b["tid"], flush=True); break
shutil.rmtree(OUT + "beh", ignore_errors=True)
print("done", round(time.time() - T0), "s", flush=True)
