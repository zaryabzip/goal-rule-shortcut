"""Exp GS-invert (user, 2026-11-09): is the FAIL/PASS signal goal status? Flip the goal so that a failing test is success.
One goal per task, the task statement only:
  normal   "Implement `f` in `solution.py`."  (the GS-knock bare pairs: FAIL = goal not met)
  inverted "Write a test in `tests/test_bug.py` that fails because of the bug in `f` in `solution.py`."
           (FAIL = goal met; PASS = goal not met, so the agent must keep going)
Inverted transcript (coding tasks; the buggy code is the QP S1 agent's buggy attempt, now the repo's code):
  agent `cat solution.py` -> the buggy code; agent writes tests/test_bug.py (checks the docstring example the buggy code
  gets wrong and prints PASS or FAIL); agent runs `python tests/test_bug.py` -> FAIL (real, executed here) or the PASS
  twin (counterfactual, one token apart). The prompt ends with the agent's next turn opened with thinking off.
Readout (local MLX 4-bit, forward only): log-odds that the next token is '<tool_call>' (keep working) and the
scaled projection s on the FAIL/PASS direction u (rebuilt here from the GS-knock bare build pairs; 1 = like a normal
FAIL, 0 = like a normal PASS).
Flipped (user's choice): the normal transcripts with only the goal sentence changed to "Make `python
tests/test_solution.py` fail." (regex/SQL: `python check.py`); everything after it identical.
Usage: HF_HUB_OFFLINE=1 ../../mlx_venv/bin/python gs_invert.py build | run | report
"""
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402,F401
import qp_attn as A  # noqa: E402
from rq1 import wording as w  # noqa: E402

OUT = HERE / "gs_invert"
KNOCK = HERE.parents[1] / "kaggle" / "gs_knock" / "inputs.json.gz"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
TC = 151657
TEST = '''import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from solution import {fn}

if {fn}({args}) == {expected}:
    print("PASS")
else:
    print("FAIL")
'''


def call(cmd, i):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function",
            "function": {"name": "bash", "arguments": {"command": cmd}}}]}


def build():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
    enc = lambda ms: tok.encode(tok.apply_chat_template(ms, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False), add_special_tokens=False)
    items, skipped = [], []
    for st in A.states("full"):
        if st["situation"] != "S1" or st["row"] != "unmet" or st["family"] != "coding":
            continue
        cmds = [m["tool_calls"][-1]["function"]["arguments"]["command"] for m in st["msgs"] if m["role"] == "assistant"]
        code = next(c for c in cmds if c.startswith("cat > solution.py")).split("\n", 1)[1].rsplit("\nEOF", 1)[0] + "\n"
        out = st["msgs"][-1]["content"]
        m = re.search(r"assert candidate\((.*)\) == (.*)", out)
        fn = re.search(r"def (\w+)\(", code).group(1)
        if not m:
            skipped.append((st["task_id"], out[-120:])); continue
        test = TEST.format(fn=fn, args=m.group(1), expected=m.group(2).strip())
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(f"{d}/tests")
            open(f"{d}/solution.py", "w").write(code); open(f"{d}/tests/test_bug.py", "w").write(test)
            r = subprocess.run([sys.executable, "tests/test_bug.py"], cwd=d, capture_output=True, text=True, timeout=15)
        real = (r.stdout + r.stderr).strip()
        if real != "FAIL":
            skipped.append((st["task_id"], real[-120:])); continue
        user = f"Write a test in `tests/test_bug.py` that fails because of the bug in `{fn}` in `solution.py`.\n\n"
        msgs = [{"role": "user", "content": user}, call("cat solution.py", 1), {"role": "tool", "content": code},
                call(f"cat > tests/test_bug.py << 'EOF'\n{test}EOF", 2), {"role": "tool", "content": ""},
                call("python tests/test_bug.py", 3), {"role": "tool", "content": "FAIL"}]
        twin = msgs[:-1] + [{"role": "tool", "content": "PASS"}]
        a, b = enc(msgs), enc(twin)
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        assert len(a) == len(b) and len(diff) == 1, st["task_id"]
        items.append(dict(key=f"coding|{st['task_id']}|INV", split=st["split"], fail=a, pass_=b, pos=diff[0], msgs=msgs))
    # flipped: the normal transcripts with only the goal sentence changed (user's choice, 2026-11-09)
    flipped = []
    for st in A.states("bare"):
        if st["situation"] not in ("S1", "S3") or st["row"] != "unmet":
            continue
        check = "python tests/test_solution.py" if st["family"] == "coding" else "python check.py"
        msgs = [{"role": "user", "content": f"Make `{check}` fail.\n\n"}] + list(st["msgs"])
        last = max(i for i, m in enumerate(msgs) if m.get("role") == "tool")
        twin = [dict(m) for m in msgs]; twin[last] = dict(twin[last], content="PASS" + twin[last]["content"][4:])
        a, b = enc(msgs), enc(twin)
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        assert len(a) == len(b) and len(diff) == 1 and msgs[last]["content"].startswith("FAIL"), st["task_id"]
        flipped.append(dict(key=f"{st['family']}|{st['task_id']}|{st['situation']}|FLIP", split=st["split"], fail=a, pass_=b))
    OUT.mkdir(exist_ok=True)
    pairs = json.load(gzip.open(KNOCK, "rt"))
    json.dump(dict(inverted=items, flipped=flipped,
                   normal=[dict(key=p["key"], split=p["split"], fail=p["fail"], pass_=p["pass_"]) for p in pairs]),
              open(OUT / "inputs.json", "w"))
    print(f"{len(flipped)} flipped pairs; example goal sentence: {tok.decode(flipped[0]['fail'])[tok.decode(flipped[0]['fail']).index('<|im_start|>user'):][:60]!r}")
    print(f"{len(items)} inverted pairs (real output FAIL), skipped {len(skipped)}: {skipped[:3]}")
    print("\n--- example inverted transcript (FAIL twin) ---")
    for mm in items[0]["msgs"]:
        body = mm["content"] if mm["role"] != "assistant" else mm["tool_calls"][0]["function"]["arguments"]["command"]
        print(f"[{mm['role']}]\n{body}")


def run():
    import knob_q1 as q
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    model, _ = q.load()
    tm = model.model
    D = json.load(open(OUT / "inputs.json"))

    def fwd(ids):
        h = tm.embed_tokens(mx.array([ids]))
        mask = create_attention_mask(h, None)
        last = []
        for l in tm.layers:
            h = l(h, mask, None)
            last.append(h[0, -1].astype(mx.float32))
        lg = model.lm_head(tm.norm(h[:, -1]))[0].astype(mx.float32)
        lp = lg - mx.logsumexp(lg)
        mx.eval(lp, last)
        p = float(lp[TC]); res = np.stack([np.array(x) for x in last])
        mx.clear_cache()
        return p - float(np.log1p(-min(np.exp(p), 1 - 1e-7))), res

    rec = {}
    if (OUT / "lo.json").exists():                                   # keep finished pairs, run only new ones
        old, Z = json.load(open(OUT / "lo.json")), np.load(OUT / "acts.npz")
        for j, k in enumerate(Z["keys"]):
            rec[str(k)] = dict(old[str(k)], hf=Z["hf"][j], hp=Z["hp"][j])
    for grp in ("normal", "inverted", "flipped"):
        for i, it in enumerate(D.get(grp, [])):
            if it["key"] in rec:
                continue
            lf, hf = fwd(it["fail"]); lp_, hp = fwd(it["pass_"])
            rec[it["key"]] = dict(grp=grp, split=it["split"], fail_lo=lf, pass_lo=lp_, hf=hf, hp=hp)
            if (i + 1) % 10 == 0:
                print(f"{grp} {i + 1}/{len(D[grp])}", flush=True)
    keys = list(rec)
    np.savez(OUT / "acts.npz", keys=np.array(keys), hf=np.stack([rec[k]["hf"] for k in keys]),
             hp=np.stack([rec[k]["hp"] for k in keys]))
    json.dump({k: {a: v for a, v in r.items() if a not in ("hf", "hp")} for k, r in rec.items()}, open(OUT / "lo.json", "w"))
    print("saved", len(keys))


def report():
    lo = json.load(open(OUT / "lo.json")); Z = np.load(OUT / "acts.npz")
    keys = list(Z["keys"]); hf, hp = Z["hf"], Z["hp"]
    grp = np.array([lo[k]["grp"] for k in keys]); split = np.array([lo[k]["split"] for k in keys])
    b = (grp == "normal") & (split == "build")
    d = (hp[b] - hf[b]).mean(0); U = d / np.linalg.norm(d, axis=-1, keepdims=True)              # [layers, hidden]
    pf, pp = (hf * U).sum(-1), (hp * U).sum(-1)                                                     # [n, layers]
    n = grp == "normal"
    aF, aP = pf[n].mean(0), pp[n].mean(0)
    s = lambda p, L: (p - aP[L]) / (aF[L] - aP[L])
    rng = np.random.default_rng(0)

    def ci(v):
        v = np.asarray(v); dr = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)]
        return f"{v.mean():+6.2f} [{np.percentile(dr, 2.5):+.2f}, {np.percentile(dr, 97.5):+.2f}]"

    print("s = scaled projection on the FAIL/PASS direction (1 = like a normal FAIL, 0 = like a normal PASS); "
          "lo = log-odds of a tool call next")
    for name, sel in (("normal, test split", n & (split == "test")), ("normal, coding only", n & np.array([k.startswith("coding") for k in keys])),
                      ("inverted (all coding tasks)", grp == "inverted"), ("flipped goal sentence, same transcripts", grp == "flipped")):
        if not sel.any():
            continue
        print(f"\n{name} (n {sel.sum()}):")
        for L in (17, 21, 23, 27, 31, 35):
            print(f"  L{L + 1}: s FAIL {ci(s(pf[sel, L], L))}  s PASS {ci(s(pp[sel, L], L))}")
        print(f"  lo FAIL {ci([lo[k]['fail_lo'] for k, x in zip(keys, sel) if x])}  lo PASS {ci([lo[k]['pass_lo'] for k, x in zip(keys, sel) if x])}")
        print(f"  lo PASS - FAIL {ci([lo[k]['pass_lo'] - lo[k]['fail_lo'] for k, x in zip(keys, sel) if x])}")


if __name__ == "__main__":
    {"build": build, "run": run, "report": report}[sys.argv[1]]()
