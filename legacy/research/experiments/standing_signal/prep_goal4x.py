"""Inputs for goal4x (goal status + subspace shape). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python prep_goal4x.py
- goal-met direction (the main session's 2x2 stories, Qwen3-8B; per task mean(AA, BB) - mean(AB, BA), unit, averaged) at
  saved layers 18 / 24 / 30 (= outputs of modules 17 / 23 / 29), and the column-match control direction the same way;
- per transcript: every check output (the domain's check command) with met / not met (the last check of the scripted run
  reaches the goal, earlier checks do not), its last content token and the next decision token.
Writes runs/standing_signal/goal4x_prep.json and goal4x_dirs.npz."""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_sae4 as B4  # noqa: E402
import seqs  # noqa: E402

M = json.load(open(REPO / "runs/grsx_fp16/acts_s3/meta.json")); dec = np.load(REPO / "runs/grsx_fp16/acts_s3/acts.npz")["decision"]
idx = {(x["task"], x["design"], x["cell"]): k for k, x in enumerate(M["items"])}; T = sorted({x["task"] for x in M["items"]})
u = lambda v: v / np.linalg.norm(v)


def crossed(d, p, q, L):
    X = dec[:, M["layers"].index(L)].astype(np.float32)
    return u(np.mean([u(np.mean([X[idx[(t, d, c)]] for c in p], 0) - np.mean([X[idx[(t, d, c)]] for c in q], 0)) for t in T], 0))


dirs = {}
for L in (18, 24, 30):
    dirs[f"goalmet_L{L}"] = crossed("G", ["AA", "BB"], ["AB", "BA"], L)
    dirs[f"colmatch_L{L}"] = crossed("C", ["AA", "BB"], ["AB", "BA"], L)
    print(L, "cos(goal met, column match)", round(float(dirs[f"goalmet_L{L}"] @ dirs[f"colmatch_L{L}"]), 3))
np.savez(REPO / "runs/standing_signal/goal4x_dirs.npz", **dirs)
tok = seqs.tokenizer(); TC_ID = tok.convert_tokens_to_ids("<tool_call>")
CHECK = {"C": "python3 run_tests.py", "M": "python3 train.py", "F": "python3 summary.py", "S": "python3 fit.py", "E": "python3 calc.py"}
P = json.load(open(REPO / "runs/standing_signal/sae4_inputs.json"))
tasks = {t["tid"]: t for t in B4.dom_C() + B4.dom_M() + B4.dom_F() + B4.dom_S() + B4.dom_E()}
scratch = Path(tempfile.mkdtemp(prefix="g4x_", dir=B4.SCRATCH)); recs = {}
try:
    for tid, t in tasks.items():
        recs[tid] = [c for c, _ in B4.execute(t, scratch / tid)]
finally:
    shutil.rmtree(scratch, ignore_errors=True)
out = {}
for r in P:
    ids = r["ids"]; full = tok.decode(ids)
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False); assert enc["input_ids"] == list(ids)
    st = [o[0] for o in enc["offset_mapping"]]
    blocks = [(m.start(1), m.end(1)) for m in re.finditer(r"<tool_response>\n(.*?)\n</tool_response>", full, re.S)]
    cmds = recs[r["family"]]; assert len(blocks) == len(cmds), (r["key"], len(blocks), len(cmds))
    checks = [k for k, c in enumerate(cmds) if c == CHECK[r["kind"]]]
    first_reply = r["region"][0] + min(i for i, c in enumerate(r["classes"]) if c == 3)
    items = []
    for k in checks:
        s0, e0 = blocks[k]
        end_tok = max(i for i, s in enumerate(st) if s < e0)                # last token of the check output
        nxt = [p for p in range(end_tok + 1, len(ids) - 1) if ids[p + 1] == TC_ID] + [first_reply - 1]
        items.append(dict(step=k, met=k == checks[-1], end=end_tok, dec=min(p for p in nxt if p > end_tok)))
    out[r["key"]] = items
json.dump(out, open(REPO / "runs/standing_signal/goal4x_prep.json", "w"))
n = [len(v) for v in out.values()]
print(len(out), "transcripts; checks per transcript", min(n), "-", max(n), "; met", sum(x["met"] for v in out.values() for x in v),
      "not met", sum(not x["met"] for v in out.values() for x in v))
