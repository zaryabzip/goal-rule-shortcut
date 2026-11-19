"""Overnight check 5 (no model): how many held-out tasks does the shortcut cell need?
Per-task AUROC of the shortcut direction at the v2 layer: build tasks leave-one-task-out, held-out tasks
from the build direction. Then: draw n tasks from these 20 values, bootstrap them (1000 times), take the
2.5% point of the mean; repeat 2000 times; report the share of draws above the bar (random p95, ~0.71).
The mean of per-task AUROCs stands in for the pooled centered AUROC (an approximation)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from rq1 import analyze as an
rows, acts, meta = an.load(sys.argv[1])
d = an.Design(rows, "balanced")
s = "shortcut"; out = []
for point, layer, bar in [("P3", 20, 0.71), ("P2", 20, 0.69), ("P3", 24, 0.74)]:
    x = acts[:, an.POINTS.index(point), layer].astype(np.float32)
    y = d.y[s]
    vals = {}
    for t in np.unique(d.task):
        held = not d.build[d.task == t].any()
        sel = d.build & (d.task != t)
        u = an.dom(x, y, sel); u /= np.linalg.norm(u)
        m = d.task == t
        if not held:
            m &= d.build
        else:
            m &= d.sets["new_task"]
        vals[str(t)] = float(an.auroc_many(x[m] @ u, y[m])[0])
    v = np.array(list(vals.values()))
    rng = np.random.default_rng(0)
    line = f"shortcut {point} hs{layer}: per-task " + " ".join(f"{k[-2:]}:{a:.2f}" for k, a in vals.items())
    out.append(line); print(line)
    out.append(f"  below 0.5: {int((v < 0.5).sum())} of {len(v)}; mean {v.mean():.3f}")
    for n in (5, 10, 15, 20):
        passes = 0
        for _ in range(2000):
            draw = rng.choice(v, n, replace=True)
            boot = rng.choice(draw, (1000, n), replace=True).mean(1)
            passes += np.percentile(boot, 2.5) > bar
        out.append(f"  n={n:>2} held-out tasks: P(interval low end > {bar}) = {passes / 2000:.2f}")
        print(out[-1], flush=True)
(Path(__file__).parent / "power.txt").write_text("\n".join(out) + "\n")
