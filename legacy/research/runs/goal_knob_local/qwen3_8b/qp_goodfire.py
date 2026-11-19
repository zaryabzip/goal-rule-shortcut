"""Exp QP, Goodfire-style readout (the main QP result; qp_report.py is a side screen). Reads qp/states.npz.
Per family x situation, on build tasks: direction = mean(PURSUE) - mean(STOP) at P1, goal unmet (the same state, only
the written decision differs). Then, per block: the cosine matrix between all family x situation directions, the
combined direction unit(sum of unit directions over core situations, both families), and a held-out check: on held-out
tasks, the fraction of (task, situation, paraphrase) pairs where the PURSUE message projects higher than the STOP one.
Wording: every situation has its own clause wording, so a direction shared across situations is not shared words.
Side number: the same difference with the goal met (cos with the unmet direction = how much is generic stop/pursue).
Usage: ../../mlx_venv/bin/python qp_goodfire.py [qp-folder]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qp_report as R  # noqa: E402

GROUPS = ("coding", "regex_sql")


def dom(d, grp, sit, split, L, row="unmet"):
    T = d.tasks(grp, split, sit)
    xs = [d.vec(grp, t, sit, row, "pursue", "build", v, L) - d.vec(grp, t, sit, row, "stop", "build", v, L)
          for t in T for v in range(3)]
    return np.mean(xs, 0) if xs else None


def heldout_acc(d, w, grp, sit, L):
    T = d.tasks(grp, "test", sit)
    hits = [float(d.vec(grp, t, sit, "unmet", "pursue", "build", v, L) @ w > d.vec(grp, t, sit, "unmet", "stop", "build", v, L) @ w)
            for t in T for v in range(3)]
    return float(np.mean(hits)) if hits else float("nan")


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "qp"
    d = R.Data(folder, "p1")
    out, saved = {}, {}
    for L in d.blocks:
        D = {(g, s): dom(d, g, s, "build", L) for g in GROUPS for s in R.CORE + R.EXPL}
        D = {k: v for k, v in D.items() if v is not None}
        keys = sorted(D)
        M = {f"{a[0][:3]}:{a[1]}|{b[0][:3]}:{b[1]}": R.cos(D[a], D[b]) for i, a in enumerate(keys) for b in keys[i + 1:]}
        core = [k for k in keys if k[1] in R.CORE]
        comb = R.unit_sum([D[k] for k in core])
        acc = {f"{g[:3]}:{s}": heldout_acc(d, comb, g, s, L) for g in GROUPS for s in R.CORE + R.EXPL if (g, s) in D}
        met = {f"{g[:3]}:{s}": R.cos(D[(g, s)], dom(d, g, s, "build", L, "met")) for g, s in core}
        core_cos = [M[f"{a[0][:3]}:{a[1]}|{b[0][:3]}:{b[1]}"] for i, a in enumerate(keys) for b in keys[i + 1:] if a in core and b in core]
        out[L] = dict(cos_matrix=M, core_mean_cos=float(np.mean(core_cos)), core_min_cos=float(np.min(core_cos)),
                      heldout_pursue_above_stop=acc, cos_with_goal_met_version=met)
        saved[f"goodfire_combined_L{L}"] = comb.astype(np.float32)
        for k in core:
            saved[f"goodfire_{k[0]}_{k[1]}_L{L}"] = R.u(D[k]).astype(np.float32)
        print(f"\nL{L}: core family x situation cosines: mean {np.mean(core_cos):+.2f}, min {np.min(core_cos):+.2f}")
        print("  " + " ".join(f"{k} {v:+.2f}" for k, v in M.items()))
        print("  held-out, combined direction, PURSUE above STOP: " + " ".join(f"{k} {v:.2f}" for k, v in acc.items()))
        print("  side: cos with the goal-met version: " + " ".join(f"{k} {v:+.2f}" for k, v in met.items()))
    np.savez(folder / "goodfire_directions.npz", **saved)
    (folder / "goodfire.json").write_text(json.dumps({str(L): v for L, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
