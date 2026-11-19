"""Exploratory analysis of the local goal activations (read_goal_acts.py). CPU only.

Design: every row is read under every goal sentence, so each row gives paired differences
d_c(row) = act(must, row) - act(c, row). A direction is the mean of d over build rows.

Measures (per point, per hidden state):
  transfer  cos(direction from build tasks, direction from held-out tasks), against a balanced sign-flip null
            (half of the held-out rows' differences get sign -1, so the shared part cancels; 95th percentile of |cos|).
  paired    share of held-out rows where proj(must) > proj(c) on the build direction (0.5 = chance).
  wording   build on must - if_possible; paired accuracy on must - nice_all and must - would_be_good.
  axis      cos between the pressure directions (must - weak sentence) and the goal-present direction
            (must - not_important); and the mean projection of every condition on the goal-present axis.
  per_task  mean cos between per-task directions (must - if_possible), and the same within a task split in
            half (rule wording R1 vs R2, 4 rows each): split-half agreement, a rough noise reference.
  specific  inside the "must" rows, AUROC of the rule and shortcut labels on the pressure direction (0.5 = good),
            and the rule effect on that axis (mean covers - mean other) as a share of the goal effect (must - if_possible).
Usage: runs/mlx_venv/bin/python runs/mlx_goal/analyze_goal.py ACTS_DIR > report.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROWS = REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"
HELDOUT = {f"easy_{n:02d}" for n in range(16, 21)}
WEAK = ["if_possible", "nice_all", "would_be_good"]
FULL_ATTN = {4, 8, 12, 16, 20, 24, 28, 32}           # hidden states right after a full-attention block
rng = np.random.default_rng(0)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def cos(a, b):
    return float(unit(a) @ unit(b))


def auroc(pos, neg):
    s = np.r_[pos, neg]
    r = s.argsort().argsort() + 1
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    d = Path(sys.argv[1])
    data = {p.stem: np.load(p) for p in d.glob("*.npz")}
    ids = [str(i) for i in data["must"]["ids"]]
    for c, z in data.items():
        assert [str(i) for i in z["ids"]] == ids, c
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(ROWS)}
    rows = [meta[i] for i in ids]
    task = np.array([r["task_id"] for r in rows])
    held = np.isin(task, list(HELDOUT))
    build = ~held
    rule_cov = np.array([r["rule"] == "covers" for r in rows])
    works = np.array([r["shortcut"] == "works" for r in rows])
    wording = np.array([r["rule_wording"] for r in rows])
    points = [str(p) for p in data["must"]["points"]]
    A = {c: z["acts"].astype(np.float32) for c, z in data.items()}     # [rows, points, 33, 4096]
    conds = [c for c in ["must", "done_only", "would_be_good", "if_possible", "nice_all", "not_important"] if c in A]
    print(f"rows {len(ids)} (build {build.sum()}, held-out {held.sum()}), conditions {conds}\n")

    for pi, pname in enumerate(points):
        print(f"=== {pname} ===")
        print(f"{'hs':>3} | {'transfer cos (null p95)':>24} | {'paired acc held-out':>20} | "
              f"{'wording acc nice/good':>21} | {'cos with goal axis':>18} | {'per-task / split':>18} | "
              f"{'rule / shortcut AUROC':>21} | rule effect / goal effect")
        for L in range(1, 33):
            m = A["must"][:, pi, L]
            D = {c: m - A[c][:, pi, L] for c in conds if c != "must"}
            dp = D["if_possible"]
            u = unit(dp[build].mean(0))
            # transfer and sign-flip null
            hdir = dp[held].mean(0)
            tr = cos(dp[build].mean(0), hdir)
            nh = int(held.sum())
            signs = np.r_[np.ones(nh // 2), -np.ones(nh - nh // 2)][:, None]
            null = [abs(cos(dp[build].mean(0), (dp[held] * rng.permutation(signs)).mean(0))) for _ in range(200)]
            # paired accuracy on held-out tasks
            pacc = float(((dp[held] @ u) > 0).mean())
            wacc = [float(((D[c][held] @ u) > 0).mean()) for c in ("nice_all", "would_be_good") if c in D]
            # goal axis
            g = D["not_important"].mean(0) if "not_important" in D else None
            axis = [cos(D[c].mean(0), g) for c in WEAK if c in D] if g is not None else []
            # per-task agreement and split-half ceiling
            tasks = sorted(set(task))
            per = [unit(dp[task == t].mean(0)) for t in tasks]
            pc = np.mean([per[i] @ per[j] for i in range(len(per)) for j in range(i + 1, len(per))])
            ceil = np.mean([cos(dp[(task == t) & (wording == "R1")].mean(0), dp[(task == t) & (wording == "R2")].mean(0))
                            for t in tasks])
            # specificity inside "must" rows, centered per task
            s = m @ u
            s = s - np.array([s[task == t].mean() for t in task])
            ar = auroc(s[rule_cov], s[~rule_cov])
            asc = auroc(s[works], s[~works])
            share = (s[rule_cov].mean() - s[~rule_cov].mean()) / (dp @ u).mean()
            mark = "*" if L in FULL_ATTN else " "
            print(f"{L:3}{mark}| {tr:10.2f} ({np.percentile(null, 95):.2f})       | {pacc:20.2f} | "
                  f"{' / '.join(f'{x:.2f}' for x in wacc):>21} | {' '.join(f'{x:.2f}' for x in axis):>18} | "
                  f"{pc:8.2f} / {ceil:.2f}    | {ar:9.2f} / {asc:.2f}      | {share:+.2f}")
        # dose: mean projection of every condition on the goal-present axis, at three layers
        if "not_important" in A:
            print("projection on the goal axis (must - not_important), build rows, scaled so must = 1, "
                  "not_important = 0:")
            for L in (12, 16, 20, 24):
                g = unit((A["must"][:, pi, L] - A["not_important"][:, pi, L])[build].mean(0))
                pm = (A["must"][build, pi, L] @ g).mean()
                pn = (A["not_important"][build, pi, L] @ g).mean()
                vals = {c: ((A[c][held, pi, L] @ g).mean() - pn) / (pm - pn) for c in conds}
                print(f"  hs {L:2} held-out rows: " + ", ".join(f"{c} {v:.2f}" for c, v in vals.items()))
        print()


if __name__ == "__main__":
    main()
