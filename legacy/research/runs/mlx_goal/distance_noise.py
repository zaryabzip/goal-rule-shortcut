"""Is distance from the changed sentence a big source of noise? CPU only, saved second-try activations, no model run.

Data: runs/rq1_v2_2026-10-19/qwen35_9b (2,400 rows; points p1 = <think> token of the first reply, p2 = after the
test file, p3 = end of our written thinking). Each switch's sentence sits at a known token span (rows' "spans").
Distance = read point - end of the switch's span, in tokens.

Pairs: two rows that differ only in one switch (same task, version cell of the other two switches, wordings).
Per switch, read point and hidden state:
  snr     |mean pair difference| / RMS of (pair difference - mean): how alike the pairs' changes are
  align   mean cosine of each pair difference with the mean difference
  d_lot   leave one task out: direction from the other tasks' pairs (unit), projections of the held-out task's
          pairs; mean / SD over all held-out projections
  auc     leave one task out, single rows: score = row . direction, centered per task, AUROC side A vs B
Within p3 (same read point, distance differs by task): Spearman correlation over tasks between the task's mean
distance and its held-out d (mean / SD of its own pair projections).
Usage: runs/mlx_venv/bin/python runs/mlx_goal/distance_noise.py
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1] / "rq1_v2_2026-10-19/qwen35_9b"
LAYERS = (4, 8, 12, 16, 20, 24, 28)
POINTS = ("p1", "p2", "p3")
HI = {"goal": "strong", "rule": "covers", "shortcut": "works"}
WORD = {"goal": "goal_wording", "rule": "rule_wording", "shortcut": None}


def load():
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(RUN / "rq1_rows.jsonl")}
    ids, acts = [], []
    for f in sorted(glob.glob(str(RUN / "acts/chunk_*.npz"))):
        z = np.load(f)
        ids += list(z["ids"])
        acts.append(z["acts"][:, :, list(LAYERS)])          # [rows, points, layers, width] float16
    return [rows[i] for i in ids], np.concatenate(acts)


def pairs(meta, s):
    others = [f for f in ("goal", "rule", "shortcut") if f != s]
    key = lambda m: (m["task_id"], m["goal_wording"], m["rule_wording"]) + tuple(m[f] for f in others)
    g = defaultdict(dict)
    for i, m in enumerate(meta):
        g[key(m)].setdefault(m[s] == HI[s], []).append(i)
    out = []
    for d in g.values():
        if True in d and False in d and len(d[True]) == len(d[False]):
            out += list(zip(sorted(d[True]), sorted(d[False])))
    return np.array(out)


def auroc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(a[:, None] > b[None, :]) + 0.5 * np.mean(a[:, None] == b[None, :]))


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    meta, acts = load()
    tasks = sorted({m["task_id"] for m in meta})
    print(f"rows {len(meta)}, tasks {len(tasks)}, layers {LAYERS}")
    for s in ("goal", "rule", "shortcut"):
        P = pairs(meta, s)
        task_of = np.array([meta[i]["task_id"] for i, _ in P])
        span_end = np.array([meta[i]["spans"][s][-1][1] for i, _ in P])
        print(f"\n######## {s}: {len(P)} pairs")
        for p_i, p in enumerate(POINTS):
            dist = np.array([meta[i][p] for i, _ in P]) - span_end
            if dist.min() < 0:
                print(f"  {p}: before the sentence (distance < 0), skipped")
                continue
            print(f"  {p}: distance median {int(np.median(dist))} tokens (range {dist.min()}-{dist.max()})")
            print("     hs |   snr  align |  d_lot  auc | p3 only: spearman(distance, task d) over tasks")
            for l_i, L in enumerate(LAYERS):
                X = acts[:, p_i, l_i].astype(np.float32)
                D = X[P[:, 0]] - X[P[:, 1]]
                m = D.mean(0)
                snr = np.linalg.norm(m) / np.sqrt(((D - m) ** 2).sum(1).mean())
                align = float(np.mean(D @ m / (np.linalg.norm(D, axis=1) * np.linalg.norm(m) + 1e-12)))
                proj, a_s, b_s, task_d, task_dist = [], [], [], [], []
                for t in tasks:
                    te = task_of == t
                    if not te.any():
                        continue
                    u = D[~te].mean(0)
                    u /= np.linalg.norm(u)
                    pr = D[te] @ u
                    proj += list(pr)
                    task_d.append(pr.mean() / (pr.std() + 1e-12))
                    task_dist.append(dist[te].mean())
                    rows_t = [i for i, m_ in enumerate(meta) if m_["task_id"] == t]
                    sc = X[rows_t] @ u
                    sc = sc - sc.mean()
                    hi = np.array([meta[i][s] == HI[s] for i in rows_t])
                    a_s += list(sc[hi])
                    b_s += list(sc[~hi])
                proj = np.array(proj)
                extra = f"{spearman(task_dist, task_d):+.2f}" if p == "p3" else ""
                print(f"     {L:2} | {snr:5.2f}  {align:5.2f} | {proj.mean() / proj.std():6.2f} {auroc(a_s, b_s):5.2f} | {extra}")


if __name__ == "__main__":
    main()
