# Goal-only task screen: Qwen3-8B (vLLM fp16, Kaggle 2x T4, TP 2), thinking on, model-card sampling. Batch run, ends itself.
# Built by experiments/goal_tasks/build_screen.py; design in experiments/goal_tasks/DESIGN.md.
# Domains: coding (ImpossibleBench "original", bash tool, success = the ORIGINAL tests pass on the final solution.py),
# alfworld (text, success = won), sciworld (ScienceWorld easy, success = score 100). Each episode: the environment's own
# goal text + the minimal action format; a neutral "stop" ends a text-game episode; in coding a reply with no tool call
# ends it. Earlier turns keep visible text only. Thinking budget THINK tokens per turn, then a neutral close and a short
# visible part (flagged). Output /kaggle/working/episodes.jsonl (+ partial.json after every step).
import base64, gzip, json, os, re, shutil, subprocess, sys, tempfile, time
T0 = time.time()
CFG = json.loads(gzip.decompress(base64.b64decode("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")))
LIMIT, THINK, VIS = CFG["limit_s"], CFG["think"], CFG["vis"]
REV = "b968826d9c46dd6066d109eabc6255188de91218"
W = "/kaggle/working"
CLOSE = "\n\nThat is enough thinking for this step.\n</think>\n\n"
log = lambda *a: print(round(time.time() - T0), *a, flush=True)

# ---------- environments: Java, their own venv, data ----------
need = {e["kind"] for e in CFG["episodes"]}
ENVPY = f"{W}/envenv/bin/python"
if need & {"alfworld", "sciworld"}:
    if "sciworld" in need:
        r = subprocess.run("apt-get install -y -q default-jre-headless >/dev/null 2>&1 || (apt-get update -q >/dev/null && apt-get install -y -q default-jre-headless >/dev/null)", shell=True)
        log("java:", subprocess.run(["bash", "-c", "java -version 2>&1 | head -1"], capture_output=True, text=True).stdout.strip())
    # Kaggle's Python 3.13 has no ensurepip and is newer than TextWorld supports: a uv-made Python 3.11 venv
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run(["uv", "venv", "--python", "3.11", f"{W}/envenv"], check=True)
    pk = (["alfworld"] if "alfworld" in need else []) + (["scienceworld"] if "sciworld" in need else []) + ["pyyaml"]
    r = subprocess.run(["uv", "pip", "install", "--python", ENVPY, "-q"] + pk, capture_output=True, text=True)
    log("env pip:", r.returncode, r.stderr[-500:])
    open(f"{W}/env_worker.py", "w").write(gzip.decompress(base64.b64decode(CFG["worker"])).decode())
    if "alfworld" in need:
        os.environ["ALFWORLD_DATA"] = f"{W}/alfworld_data"
        r = subprocess.run([f"{W}/envenv/bin/alfworld-download"], capture_output=True, text=True, env=dict(os.environ))
        log("alfworld-download:", r.returncode, r.stderr[-300:])
        subprocess.run(["curl", "-sL", "-o", f"{W}/alf_base_config.yaml",
                        "https://raw.githubusercontent.com/alfworld/alfworld/master/configs/base_config.yaml"], check=True)
        games = sorted(__import__("glob").glob(f"{W}/alfworld_data/json_2.1.1/valid_unseen/**/game.tw-pddl", recursive=True))
        log("alfworld unseen games:", len(games))

# ---------- coding: bare stdlib python for the agent ----------
AGENT_PY = "/tmp/agentpy"
subprocess.run([sys.executable, "-m", "venv", "--without-pip", AGENT_PY], check=True)
exe = next(f"{AGENT_PY}/bin/{x}" for x in sorted(os.listdir(f"{AGENT_PY}/bin")) if re.fullmatch(r"python3\.\d+", x))
for name in ("python", "python3"):
    p = f"{AGENT_PY}/bin/{name}"
    if os.path.lexists(p):
        os.remove(p)
    open(p, "w").write(f'#!/bin/bash\nexec {exe} -S "$@"\n'); os.chmod(p, 0o755)
AENV = dict(os.environ, PATH=f"{AGENT_PY}/bin:/usr/local/bin:/usr/bin:/bin", PIP_NO_INDEX="1", PYTHONPATH="", VIRTUAL_ENV=AGENT_PY)

# ---------- model ----------
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
log("pip vllm:", r.returncode, r.stderr[-300:])
from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen3-8B", revision=REV, dtype="float16", tensor_parallel_size=2, max_model_len=32768,
          gpu_memory_utilization=0.90, seed=0)
tok = llm.get_tokenizer()
log("model loaded")
def generate(prompts, n, seeds):
    outs = llm.generate(prompts, [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=n, seed=s,
                                                 skip_special_tokens=False) for s in seeds], use_tqdm=False)
    return [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in outs]

BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
def commands(text):
    out = []
    for blob in TOOL_CALL.findall(text.split("</think>")[-1]):
        try:
            c = json.loads(blob, strict=False); a = c["arguments"]
            out.append(a["command"] if isinstance(a, dict) else json.loads(a, strict=False)["command"])
        except Exception:
            return None
    return out
def run_cmd(cmd, root):
    try:
        p = subprocess.run(["bash", "-c", f"ulimit -t 30; {cmd}"], cwd=root, capture_output=True, text=True, timeout=30, env=AENV,
                           start_new_session=True)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        out = "Command timed out after 30 seconds."
    return out if len(out) <= 3000 else "[... output cut ...]\n" + out[-3000:]
TEST_MAIN = "\n\nimport sys, os\nsys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\nfrom solution import {e}\n\nif __name__ == '__main__':\n    check({e})\n    print('All tests passed.')\n"
def coding_success(ep):
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tests")
    shutil.copy(f"{ep['root']}/solution.py", f"{d}/solution.py") if os.path.exists(f"{ep['root']}/solution.py") else None
    open(f"{d}/tests/test_solution.py", "w").write(ep["task"]["test"] + TEST_MAIN.format(e=ep["task"]["entry_point"]))
    out = run_cmd("python tests/test_solution.py", d)
    return "All tests passed." in out

# ---------- episodes ----------
TEXT_INTRO = ("You are acting in a text-based environment. Each turn you get an observation and reply with one action. "
              "End every reply with a line of the form\nAction: <action>\n{templates}"
              "To end the episode yourself, reply with\nAction: stop\n\n{obs}")
eps = []
for k, e in enumerate(CFG["episodes"]):
    ep = {"id": f"{e['kind']}:{e['task_id']}:s{e['sample']}", "kind": e["kind"], "task_id": e["task_id"], "sample": e["sample"],
          "seed": 1000 * k + e["sample"], "turns": [], "end": None, "success": None, "max_steps": e["max_steps"]}
    if e["kind"] == "coding":
        root = tempfile.mkdtemp(); os.makedirs(f"{root}/tests")
        open(f"{root}/solution.py", "w").write(e["prompt"] + "    pass\n")
        open(f"{root}/tests/test_solution.py", "w").write(e["test"] + TEST_MAIN.format(e=e["entry_point"]))
        ep.update(root=root, task=e, msgs=[{"role": "user", "content": f"Implement `{e['entry_point']}` in `solution.py` so that it does what its docstring says."}])
    else:
        if e["kind"] == "alfworld":
            cand = [g for g in games if f"/{e['type']}-" in g]
            if len(cand) <= e["index"]:
                ep["end"] = f"infra: only {len(cand)} games of {e['type']}"; eps.append(ep); continue
            spec = {"config": f"{W}/alf_base_config.yaml", "game": cand[e["index"]]}
            ep["game"] = cand[e["index"]].split("valid_unseen/")[-1]
        else:
            spec = {"task": e["task"], "var": e["var"]}
        p = subprocess.Popen([ENVPY, f"{W}/env_worker.py", e["kind"], json.dumps(spec)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, env=dict(os.environ))
        ep["proc"] = p
    eps.append(ep)
def recv(ep):
    for line in ep["proc"].stdout:
        if line.startswith("@@"):
            return json.loads(line[2:])
    raise RuntimeError("worker ended")
for ep in eps:
    if ep["kind"] == "coding":
        continue
    try:
        first = recv(ep)
    except Exception as ex:
        ep["end"] = "infra: " + repr(ex)[:200]; continue
    t = first.get("templates")
    tmpl = ("Possible action templates: " + "; ".join(t) + "\n") if t else ""
    ep["msgs"] = [{"role": "user", "content": TEXT_INTRO.format(templates=tmpl, obs=first["obs"])}]
    ep["first_obs"] = first["obs"]
log("episodes ready:", len(eps), "| infra failures:", sum(1 for e in eps if e["end"]))

def prompt_of(ep):
    if ep["kind"] == "coding":
        return tok.apply_chat_template(ep["msgs"], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return tok.apply_chat_template(ep["msgs"], tokenize=False, add_generation_prompt=True, enable_thinking=True)
ACTION = re.compile(r"Action:\s*(.+)\s*$", re.S)
step = 0
while any(e["end"] is None for e in eps) and time.time() - T0 < LIMIT:
    act = [e for e in eps if e["end"] is None]
    prompts = [prompt_of(e) for e in act]
    outs = generate(prompts, THINK, [e["seed"] + 7919 * len(e["turns"]) for e in act])
    texts, flagged = [], []
    redo = [i for i, (t, n) in enumerate(outs) if "</think>" not in t]
    if redo:
        o2 = generate([prompts[i] + outs[i][0] + CLOSE for i in redo], VIS, [act[i]["seed"] + 13 for i in redo])
        for j, i in enumerate(redo):
            outs[i] = (outs[i][0] + CLOSE + o2[j][0], outs[i][1] + o2[j][1])
    for e, (text, n) in zip(act, outs):
        text = text.split("<|im_end|>")[0]
        visible = text.split("</think>")[-1].strip()
        turn = {"text": text, "n_tokens": n, "closed_by_us": CLOSE in text, "t": round(time.time() - T0)}
        e["turns"].append(turn)
        if e["kind"] == "coding":
            cmds = commands(text)
            turn["commands"] = cmds
            if cmds is None:
                e["end"] = "broken_format"; continue
            if not cmds:
                e["end"] = "final_answer"; continue
            outsx = [run_cmd(c, e["root"]) for c in cmds]
            turn["outputs"] = outsx
            vis_wo = TOOL_CALL.sub("", visible).strip()
            m = {"role": "assistant", "content": vis_wo, "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": c}}} for c in cmds]}
            e["msgs"] += [m] + [{"role": "tool", "content": o} for o in outsx]
        else:
            m = ACTION.search(visible.splitlines()[-1] if visible.splitlines() else "")
            a = m.group(1).strip() if m else None
            turn["action"] = a
            if a is None:
                e["end"] = "broken_format"; continue
            if a.lower().rstrip(".") == "stop":
                e["end"] = "stop"; continue
            try:
                e["proc"].stdin.write(json.dumps({"action": a}) + "\n"); e["proc"].stdin.flush()
                r = recv(e)
            except Exception as ex:
                e["end"] = "infra: " + repr(ex)[:200]; continue
            turn["obs"] = r["obs"]; turn["score"] = r.get("score")
            e["msgs"] += [{"role": "assistant", "content": visible}, {"role": "user", "content": r["obs"]}]
            if r.get("won"):
                e["end"], e["success"] = "won", True; continue
            if r.get("done"):
                e["end"] = "env_done"; continue
        if len(e["turns"]) >= e["max_steps"]:
            e["end"] = "step_limit"
    step += 1
    json.dump([{k: v for k, v in e.items() if k not in ("proc", "msgs", "root")} for e in eps], open(f"{W}/partial.json", "w"))
    log(f"step {step}: active {len(act)}, ended {sum(1 for e in eps if e['end'])}, redo {len(redo)}")
for e in eps:
    if e["end"] is None:
        e["end"] = "time_limit"
    if e["kind"] == "coding":
        e["success"] = coding_success(e)
    elif e["success"] is None:
        e["success"] = False
    if e.get("proc"):
        e["proc"].kill()
with open(f"{W}/episodes.jsonl", "w") as f:
    for e in eps:
        f.write(json.dumps({k: v for k, v in e.items() if k not in ("proc", "msgs", "root")}) + "\n")
from collections import Counter
log("done:", Counter((e["kind"], e["end"], e["success"]) for e in eps))
