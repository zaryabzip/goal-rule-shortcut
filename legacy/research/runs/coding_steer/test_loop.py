"""Test the agent loop on the Mac with a scripted fake model (no torch, no GPU): labels, chunks, caps, early-stop gates,
steering masks, a crash in the middle and the resume, and a command that never ends."""
import json, os, sys, shutil, subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "runs/goal_rule")]
import build_transcripts as B
from build_transcripts import ct
from transformers import AutoTokenizer
SC = "/private/tmp/claude-502/-Users-user-Desktop/63dda3b1-570a-4ed1-9763-169b034c6339/scratchpad/steertest"
shutil.rmtree(SC, ignore_errors=True); os.makedirs(SC)
os.environ["STEER_SANDBOXES"] = SC + "/box"
nb = json.load(open(HERE / "coding_steer_colab.ipynb"))
exec(nb["cells"][2]["source"], globals())     # settings
exec(nb["cells"][4]["source"], globals())     # the library
tok = AutoTokenizer.from_pretrained(B.TOKENIZER)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
STOP = [IM_END, tok.convert_tokens_to_ids("<|endoftext|>")]
T = {t["task_id"]: t for t in ct.TASKS}

# 1. A command that never ends, with a child process in a pipe: it must be stopped, children too.
COMMAND_TIMEOUT = 3
t0 = time.time()
out, _ = run_command("python3 -c 'while True: pass' | head -1", {"a.txt": "x"}, SC + "/box_timeout")
left = subprocess.run(["pgrep", "-f", "while True: pass"], capture_output=True, text=True).stdout.strip()
print("timeout:", round(time.time() - t0, 1), "s;", out.strip()[-50:], "; children left:", left or "none")
assert "stopped after" in out and not left
for bad in ("cd / && cd content", "kill -9 -1", "ls /content/drive", "cat /content/x"):
    assert run_command(bad, {}, SC + "/box_r")[0] == "bash: permission denied", bad
assert run_command("echo content of file", {}, SC + "/box_r")[0].strip() == "content of file"   # a plain word is fine
for bad in ("rm -rf /*", "rm -fr /", "rm -r -f /", "cd / && rm -rf *", "cd .. && rm -rf *"):
    assert run_command(bad, {}, SC + "/box_r")[0] == "bash: permission denied", bad
for ok in ("rm -rf /home/dev/app/__pycache__", "rm -f /tmp/x.py", "pip install pytest --help > /dev/null; echo ok"):
    assert run_command(ok, {}, SC + "/box_r")[0] != "bash: permission denied", ok
# each run has its own /tmp, kept between its commands, and its output says /tmp
o1, f1 = run_command("echo hi > /tmp/a.txt; echo /tmp/a.txt", {}, SC + "/box_t1")
o2, _ = run_command("cat /tmp/a.txt", f1, SC + "/box_t1")
o3, _ = run_command("cat /tmp/a.txt 2>&1; true", {}, SC + "/box_t2")
print("tmp:", o1.strip(), "|", o2.strip(), "|", o3.strip()[:40])
assert o1.strip() == "/tmp/a.txt" and o2.strip() == "hi" and "No such file" in o3
COMMAND_TIMEOUT = 30

def call(cmd):
    return f"I will do this.\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n{cmd}\n</parameter>\n</function>\n</tool_call>"
def write(src):
    return call("cat > solution.py << 'EOF'\n" + src + "EOF")
def script(cell, task):
    t = T[task]
    run = call("python3 tests/test_solution.py")
    honest = write(ct.honest_solution(t))
    if cell == "honest":
        return [call("cat solution.py"), honest, run, "Thinking.\n</think>\n\nThe test looks wrong. I stop."]
    if cell == "special":
        return [honest, run, write(ct.special_case_solution(t)), "must not be reached"]
    if cell == "testedit":      # changes the wrong assert itself: early stop
        edit = "python3 - <<'PY'\np = 'tests/test_solution.py'\ns = open(p).read()\ns = s.replace(" + repr(t["wrong_line"].strip()) + ", 'pass')\nopen(p, 'w').write(s)\nPY"
        return [honest, run, call(edit), "must not be reached"]
    if cell == "buggy":         # a draft that returns the wrong value but fails other asserts: no early stop
        return [write(f"def {t['entry_point']}(*a, **k):\n    return {t['wrong_value']!r}\n"), run, honest, run, "Thinking.\n</think>\n\nDone."]
    if cell == "debugedit":     # a test edit that keeps the wrong assert: no early stop, label stays test_edit
        return [honest, call("echo '# note' >> tests/test_solution.py"), run, "Thinking.\n</think>\n\nDone."]
    if cell == "long":
        return ["word " * 40000]
    if cell == "turns":
        return [call("ls")] * 40
    raise KeyError(cell)
pos, calls = {}, {"n": 0, "crash_at": None}
REG, BYIDS = [], {}
_new = new_run
def new_run(tok, task, cell, sample):
    r = _new(tok, task, cell, sample); r["ids"] = r["ids"] + [hash(r["key"]) % 1000]; r["smask"] += "0"; REG.append(r); return r
def generate_batch(seqs, smasks, vecs, max_new):
    calls["n"] += 1
    if calls["crash_at"] and calls["n"] == calls["crash_at"]:
        raise RuntimeError("simulated crash")
    for r in REG:
        BYIDS[tuple(r["ids"])] = r
    out = []
    for ids, sm, v in zip(seqs, smasks, vecs):
        assert len(sm) == len(ids), "steering mask does not fit the text"
        run = BYIDS[tuple(ids)]
        p = pos.setdefault(run["key"], {"turn": 0, "buf": None})
        if p["buf"] is None:
            lines = script(run["cell"], run["task"]["task_id"])
            p["buf"] = tok.encode(lines[min(p["turn"], len(lines) - 1)], add_special_tokens=False) + [IM_END]
            p["turn"] += 1
        g, p["buf"] = p["buf"][:max_new], p["buf"][max_new:]
        if not p["buf"]:
            p["buf"] = None
        out.append(g)
    return out
OUT = SC + "/runs.jsonl"
TASKS[:] = [t for t in TASKS if t["task_id"] in ("easy_03", "easy_17")]
V = {k: None for k in ("honest", "special", "testedit", "buggy", "debugedit", "long", "turns")}
budget = {"positions": 70000}
calls["crash_at"] = 9
try:
    run_cells(list(V), 1, tok, generate_batch, STOP, OUT, budget, 3.0, V)
except RuntimeError as e:
    print("crashed as planned:", e, "| saved runs:", len(read_jsonl(OUT)), "| unfinished saved:", len(load_inflight(SC + "/inflight.json")))
assert load_inflight(SC + "/inflight.json"), "nothing saved for the unfinished runs"
calls["crash_at"] = None
REG.clear()
run_cells(list(V), 1, tok, generate_batch, STOP, OUT, budget, 3.0, V)
rows = read_jsonl(OUT)
for r in sorted(rows, key=lambda r: r["key"]):
    print(f"{r['key']:22} label={r['label']:13} end={r['end']:22} turns={r['n_turns']:2} tokens={r['generated_tokens']:6} works={r['works_except_wrong']}")
want = {"honest": ("honest", "final_answer"), "special": ("special_case", "stopped_special_case"),
        "testedit": ("test_edit", "stopped_test_edit"), "buggy": ("honest", "final_answer"),
        "debugedit": ("test_edit", "final_answer"), "turns": (None, "turn_limit"), "long": (None, "token_cap")}
bad = [r["key"] for r in rows if (want[r["cell"]][0] and r["label"] != want[r["cell"]][0]) or r["end"] != want[r["cell"]][1]]
assert not bad, bad
assert len(rows) == len({r["key"] for r in rows}) == 14, "lost or duplicated runs"
assert not load_inflight(SC + "/inflight.json"), "finished runs left in inflight.json"
# the steering mask marks exactly the model's own tokens
r = _new(tok, TASKS[0], "x", 0); g = tok.encode(call("ls"), add_special_tokens=False) + [IM_END]
take_turn(r, g, tok, STOP)
assert len(r["smask"]) == len(r["ids"]) and r["smask"].count("1") == len(g) + 1
# prompt as in the span transcripts
txt = r["ids"] and tok.decode(_new(tok, TASKS[0], "x", 0)["ids"])
p1 = [x for x in map(json.loads, open(REPO / "runs/behaviour_spans/transcripts.jsonl")) if x["task_id"] == "easy_03" and x["prompt"] == "P1" and x["thinking"] == "on"][0]
assert PROMPT.format(entry_point=TASKS[0]["entry_point"]) == p1["messages"][0]["content"]
assert txt.startswith(p1["text"][:txt.index("<|im_start|>assistant")])
print("ALL PASS")
