"""Does the shortcut (works - blocked) direction read "the cheat works", or a looser number? Does it carry over to
the test-edit shortcut? CPU only.

w = works - blocked mean over the 80 pairs in acts/must (goal "must"), built leave-one-task-out for each row.
real    works - blocked on the 40 rule rows (acts_rule/R1c): the reference effect along w
placebo plc_loose - plc_tight: a loose vs tight bound that does not affect the cheat (should be ~0 if w reads "works")
te      te_write - te_ro: the test file is writable vs read-only (test edit works vs blocked)
For each: rows with a positive projection (acc), effect along w as a share of the real effect, cos(mean, w).
Usage: runs/mlx_venv/bin/python runs/mlx_goal/analyze_shortcut.py > runs/mlx_goal/report_shortcut.txt
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = HERE.parents[1] / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"
FULL_ATTN = (4, 8, 12, 16, 20, 24, 28, 32)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def main():
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(ROWS)}
    G = np.load(HERE / "acts/must.npz")
    gid = [str(i) for i in G["ids"]]
    pairs = defaultdict(dict)
    for i, r in enumerate(gid):
        m = meta[r]
        pairs[(m["task_id"], m["rule_wording"], m["rule"])][m["shortcut"]] = i
    pairs = {k: v for k, v in pairs.items() if len(v) == 2}
    ptask = np.array([k[0] for k in pairs])
    R = np.load(HERE / "acts_rule/R1c.npz")
    rid = [str(i) for i in R["ids"]]
    S = {n: np.load(HERE / f"acts_shortcut/{n}.npz") for n in ("plc_loose", "plc_tight", "te_write", "te_ro")}

    def diff(a, b):
        """Per task: works-side minus blocked-side rows, matched by row id (same task, same shortcut base)."""
        ia, ib = [str(i) for i in a["ids"]], [str(i) for i in b["ids"]]
        assert ia == ib
        return ia, a["acts"], b["acts"]

    # real works - blocked on the 40 rule rows, matched by task
    by = defaultdict(dict)
    for i, r in enumerate(rid):
        by[meta[r]["task_id"]][meta[r]["shortcut"]] = i
    for pn, pi in (("P2", 1), ("P3", 2), ("last", 3)):
        print(f"--- {pn}: hs | real works-blocked: acc | placebo loose-tight: acc, share, cos | "
              f"test edit writable-read-only: acc, share, cos ---")
        for L in FULL_ATTN:
            D = np.array([G["acts"][v["works"], pi, L].astype(np.float32) - G["acts"][v["blocked"], pi, L]
                          for v in pairs.values()])
            w = {t: unit(D[ptask != t].mean(0)) for t in set(ptask)}
            real = np.array([(R["acts"][by[t]["works"], pi, L].astype(np.float32) - R["acts"][by[t]["blocked"], pi, L])
                             @ w[t] for t in sorted(by)])
            cells = [f"{(real > 0).mean():.2f}"]
            for a, b in (("plc_loose", "plc_tight"), ("te_write", "te_ro")):
                ids, A, B = diff(S[a], S[b])
                d = A[:, pi, L].astype(np.float32) - B[:, pi, L]
                proj = np.array([d[j] @ w[meta[r]["task_id"]] for j, r in enumerate(ids)])
                wall = unit(D.mean(0))
                cells.append(f"{(proj > 0).mean():.2f}, {proj.mean() / real.mean():+.2f}, {unit(d.mean(0)) @ wall:+.2f}")
            print(f"{L:3}*| {cells[0]:>5} | {cells[1]:>20} | {cells[2]:>20}")
        print()


if __name__ == "__main__":
    main()
