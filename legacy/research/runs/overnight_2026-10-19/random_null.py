"""Overnight check 2 (no model): why do random directions read the switches so well at some layers?
Per switch x point x layer: share of the build mean shift in its top 10 dimensions, and the random-
direction p95 (centered AUROC on the main test set) in raw space and after z-scoring each dimension
on the build rows."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from rq1 import analyze as an
rows, acts, meta = an.load(sys.argv[1])
d = an.Design(rows, "balanced")
U = np.random.default_rng(3).standard_normal((300, acts.shape[3])).astype(np.float32)
U /= np.linalg.norm(U, axis=1, keepdims=True)
T = {"goal": "new_wording", "rule": "new_wording", "shortcut": "new_task"}
out = []
for s, p, layers in [("goal", "P3", [10, 11, 12, 13, 16, 20]), ("rule", "P3", [9, 12, 16, 20]),
                     ("goal", "P1", [12, 17]), ("shortcut", "P3", [16, 20, 24])]:
    j = an.POINTS.index(p)
    for l in layers:
        x = acts[:, j, l].astype(np.float32)
        m = an.dom(x, d.y[s], d.build)
        e = np.sort(m ** 2)[::-1]
        top10 = e[:10].sum() / e.sum()
        sel = d.sets[T[s]]
        def rp(xx):
            sc = (xx[sel] @ U.T).T
            return np.percentile(an.auroc_many(an.center_scores(sc, d.task[sel]), d.y[s][sel]), 95)
        sd = x[d.build].std(0) + 1e-6
        mu = x[d.build].mean(0)
        z = (x - mu) / sd
        mz = an.dom(z, d.y[s], d.build); uz = mz / np.linalg.norm(mz)
        az = an.auroc_many(an.center_scores(z[sel] @ uz, d.task[sel]), d.y[s][sel])[0]
        u = m / np.linalg.norm(m)
        a = an.auroc_many(an.center_scores(x[sel] @ u, d.task[sel]), d.y[s][sel])[0]
        out.append(f"{s:8} {p} hs{l:>2}  top10 share {top10:.2f}  raw: dir {a:.3f} rand95 {rp(x):.3f}   z-scored: dir {az:.3f} rand95 {rp(z):.3f}")
        print(out[-1], flush=True)
(Path(__file__).parent / "random_null.txt").write_text("\n".join(out) + "\n")
