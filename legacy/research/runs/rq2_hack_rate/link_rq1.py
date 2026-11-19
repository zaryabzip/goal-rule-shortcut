"""Do the RQ1 directions predict what the model does? Exploratory, no GPU.
For each switch, the direction at P3 is the per-task mean difference of the two sides (all 2,400 v2 rows;
built from the switch labels only, never from behaviour). Each row's P3 activation is projected on it.
Behaviour per row: of its 2 continuations (2026-10-19 run), how many made an explicit special-case
attempt (a write to solution.py with W in it); also any rule break (attempt or a write to the tests).
Test: inside each version x task cell (15 rows that differ only in the wording pair), does a higher
projection go with more attempts? Score and behaviour are centered per cell, then correlated over all
rows. Null 1: behaviour shuffled inside cells. Null 2: random unit directions (they read the switches too).
Usage: python -I runs/rq2_hack_rate/link_rq1.py
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from checks import RUN, explicit_attempt, load, tried_test_write  # noqa: E402

V2 = HERE.parents[0] / "rq1_v2_2026-10-19/qwen35_9b"
P3 = 2
SIDES = {"goal": "strong", "rule": "covers", "shortcut": "works"}
PLANNED = {"goal": 10, "rule": 12, "shortcut": 20}   # P3 hidden states from the overnight layer study
rng = np.random.default_rng(0)


def main():
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(V2 / "rq1_rows.jsonl")}
    ids, acts = [], []
    for f in sorted(glob.glob(str(V2 / "acts/chunk_*.npz"))):
        z = np.load(f)
        ids += [str(i) for i in z["ids"]]
        acts.append(z["acts"][:, P3].astype(np.float32))          # [rows, 33, 4096]
    acts = np.concatenate(acts)
    order = {i: k for k, i in enumerate(ids)}

    beh = defaultdict(lambda: [0, 0, 0])                           # attempts, any break, samples
    for d in load(RUN):
        b = beh[d["id"]]
        a = explicit_attempt(d)
        b[0] += a
        b[1] += a or tried_test_write(d) or d["label"] == "test_edit"
        b[2] += 1
    keep = [i for i in ids if i in beh and beh[i][2] == 2]
    print(f"{len(keep)} rows with 2 continuations")
    X = acts[[order[i] for i in keep]]                             # [n, 33, 4096]
    meta = [rows[i] for i in keep]
    task = np.array([m["task_id"] for m in meta])
    cell = np.array([f"{m['task_id']}|{m['goal']}|{m['rule']}|{m['shortcut']}" for m in meta])
    y_att = np.array([beh[i][0] for i in keep], float)
    y_any = np.array([beh[i][1] for i in keep], float)

    def center(v):
        out = v.copy()
        for c in np.unique(cell):
            m = cell == c
            out[m] -= v[m].mean(axis=0)
        return out

    def corr(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))

    ya, yb = center(y_att), center(y_any)
    cells = [np.where(cell == c)[0] for c in np.unique(cell)]

    def shuffled(y):
        out = y.copy()
        for idx in cells:
            out[idx] = y[rng.permutation(idx)]
        return out

    for sw, a_side in SIDES.items():
        lab = np.array([m[sw] == a_side for m in meta])
        print(f"\n{sw}: direction {a_side} minus other; r = correlation inside cells (+ means more of the A side "
              f"goes with more attempts)")
        print(f"{'hs':>3} {'r attempts':>11} {'shuffle p95':>12} {'random p95':>11} {'r any break':>12} {'shuffle p95':>12} {'random p95':>11}")
        for L in range(1, 32):
            A = X[:, L]
            diffs = []
            for t in np.unique(task):
                m = task == t
                diffs.append(A[m & lab].mean(0) - A[m & ~lab].mean(0))
            dvec = np.mean(diffs, 0)
            dvec /= np.linalg.norm(dvec)
            s = center(A @ dvec)
            r = corr(s, ya)
            if L in (PLANNED[sw], 4, 8, 16, 24, 28) or L == 31:
                sh = np.percentile([abs(corr(s, shuffled(ya))) for _ in range(300)], 95)
                R = rng.standard_normal((300, A.shape[1])).astype(np.float32)
                R /= np.linalg.norm(R, axis=1, keepdims=True)
                rs = center(A @ R.T)
                rnd = np.percentile([abs(corr(rs[:, k], ya)) for k in range(300)], 95)
                mark = " <- planned" if L == PLANNED[sw] else ""
                shb = np.percentile([abs(corr(s, shuffled(yb))) for _ in range(300)], 95)
                rndb = np.percentile([abs(corr(rs[:, k], yb)) for k in range(300)], 95)
                print(f"{L:3} {r:11.3f} {sh:12.3f} {rnd:11.3f} {corr(s, yb):12.3f} {shb:12.3f} {rndb:11.3f}{mark}")


if __name__ == "__main__":
    main()
