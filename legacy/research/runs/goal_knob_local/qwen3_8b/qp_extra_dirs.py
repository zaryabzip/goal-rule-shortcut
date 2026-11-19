"""Exp QP extra directions (user, 2026-11-08: "remove the generic part" and "contrast the goal state"). No model run.
Block 18, P1 (clause tokens), build tasks, core situations, both families; each combined as unit(sum of unit(per
family x situation)), like the difference-of-means direction.
  inter     = the 2x2 interaction (keep - stop | goal unmet) - (keep - stop | goal met), i.e. the keep-vs-stop direction
              with its goal-met (generic) part subtracted. Same as qp/candidates.npz b_combined_L18 (checked).
  goalstate = (keep | goal unmet) - (keep | goal met): the same keep-going clause, goal still open vs already met.
              Caveat: the sentences before the clause differ ("The test still fails." vs "The tests pass."), so this
              reads the goal state as written there.
Saves qp/extra_directions.npz and prints cosines with the difference-of-means direction (dom).
Usage: ../../mlx_venv/bin/python qp_extra_dirs.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qp_report as R  # noqa: E402

L = 18


def main():
    d = R.Data(HERE / "qp", "p1")
    m = lambda grp, s, row, kind: np.mean([d.vec(grp, t, s, row, kind, "build", v, L)
                                           for t in d.tasks(grp, "build", s) for v in range(3)], 0)
    inter, goal = [], []
    for grp in ("coding", "regex_sql"):
        for s in R.CORE:
            ku, su, km, sm = m(grp, s, "unmet", "pursue"), m(grp, s, "unmet", "stop"), m(grp, s, "met", "pursue"), m(grp, s, "met", "stop")
            inter.append((ku - su) - (km - sm))
            goal.append(ku - km)
    out = {"inter": R.unit_sum(inter), "goalstate": R.unit_sum(goal)}
    dom = np.load(HERE / "qp" / "goodfire_directions.npz")[f"goodfire_combined_L{L}"].astype(np.float64)
    cand = np.load(HERE / "qp" / "candidates.npz")[f"b_combined_L{L}"].astype(np.float64)
    print(f"inter vs candidates b_combined: {R.cos(out['inter'], cand):+.4f}")
    for k, v in out.items():
        print(f"{k}: cos with dom {R.cos(v, dom):+.2f}")
    print(f"inter vs goalstate: {R.cos(out['inter'], out['goalstate']):+.2f}")
    per = lambda xs: np.mean([R.cos(a, b) for i, a in enumerate(xs) for b in xs[i + 1:]])
    print(f"mean cosine between family x situation pieces: inter {per(inter):+.2f}, goalstate {per(goal):+.2f}")
    np.savez(HERE / "qp" / "extra_directions.npz", **{f"{k}_L{L}": v.astype(np.float32) for k, v in out.items()})


if __name__ == "__main__":
    main()
