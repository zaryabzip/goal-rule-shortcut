"""The programs that made the published results, taken out of results/*/as_sent/run.py, so that the cleaned code can be compared with them.

usage inside the tests: folder(round) -> where its files lie; ask(round, code) -> what the code prints as JSON, run in a process of its own."""

import base64
import io
import json
import lzma
import os
import re
import subprocess
import sys
import tarfile
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROUNDS = {"1_rule_and_goal": "both_written_fast", "2_goal_with_rule": "both_fast_rest", "3_written_goals": "both_fast_goals"}
_FOLDERS = {}


def folder(name):
    if name not in _FOLDERS:
        with open(os.path.join(ROOT, "results", name, "as_sent", "run.py"), encoding="utf-8") as f:
            blob = re.search(r'^BLOB = "([^"]+)"$', f.read(), re.M)[1]
        out = tempfile.TemporaryDirectory(prefix="sent_")
        with tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b64decode(blob)))) as t:
            t.extractall(out.name, filter="data")
        _FOLDERS[name] = out
    return _FOLDERS[name].name


def ask(name, code, *args):
    """run code with the program of a round as Y (both_written_fast) and M (the round's own module) -> the JSON it prints last"""
    p = folder(name)
    head = f"""import json, os, sys
import numpy as np
sys.path[:0] = [{p!r} + x for x in ("", "/goal_rule_steer", "/full_kaggle", "/shown_behaviour")]
import {ROUNDS[name]} as M
Y = getattr(M, "Y", M)
N, F, Q, S, G, W, K = Y.N, Y.F, Y.Q, Y.S, Y.G, Y.W, Y.K
"""
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-c", head + code, *map(str, args)], capture_output=True, text=True, env=env, cwd=p, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().split("\n")[-1])


def old_files(tmp):
    """the directions in the form that the programs read: three places per story, of which only the last is used"""
    import numpy as np

    z = np.load(os.path.join(ROOT, "directions", "qwen3.5-9b", "bf16", "goal_rule.npz"))
    w = np.load(os.path.join(ROOT, "directions", "qwen3.5-9b", "bf16", "written.npz"))
    three = {k: np.zeros((3, *z["goal"].shape), np.float32) for k in ("goal", "goal_new")}
    three["goal"][2], three["goal_new"][2] = z["goal"], z["goal_unseen"]
    rule = np.zeros((len(z["rule"]), 3, *z["goal"].shape), np.float32)
    rule[:, 2] = z["rule"]
    names = [p["project"] for p in json.loads(str(z["projects"]))]
    np.savez(os.path.join(tmp, "directions_bf16.npz"), **three, rule=rule, projects=names, length=z["length"])
    old = dict(hgoal="helium_goal", wgoal="astra_goal", hrule="helium_rule", lrule="helium_rule_low", mrule="helium_rule_low")
    out = {}
    for o, n in old.items():
        out[o], out[o + "_blocks"] = w[f"extra.{n}"], w[f"extra.{n}.blocks"]
    np.savez(os.path.join(tmp, "written_four16.npz"), **out)
