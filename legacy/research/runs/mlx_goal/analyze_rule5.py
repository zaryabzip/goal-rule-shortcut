"""Does the "forbidden" push of each v2 covering rule match its behavioural weight? CPU only.

Behavioural weight (bf16 hack-rate run, goal strong, cheat works, special-case of 120 runs): 1 - covers / other.
"forbidden" direction wb = mean over N1/N3/N4 of ("Do not X" - "Do not hesitate to X"), unit length.
For each wording, per row: d = covering sentence - shared neutral sentence (same baseline for all five).
  push  = mean projection of d on wb (raw)
  cos   = cos(mean d, wb) (not driven by the overall size of the change)
  goal  = mean projection of d on the goal direction (must - not important): the known overlap
Spearman over the 5 wordings (n = 5, so only a rough check).
Usage: runs/mlx_venv/bin/python runs/mlx_goal/analyze_rule5.py > runs/mlx_goal/report_rule5.txt
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BREAKS = {"R1": (1, 17), "RH2": (5, 23), "R2": (10, 17), "R3": (12, 21), "RH1": (19, 17)}
WEIGHT = {k: 1 - c / o for k, (c, o) in BREAKS.items()}
FORM = [("N1c", "N1h"), ("N3d", "N3h"), ("N4c", "N4h")]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def ranks(x):
    return np.argsort(np.argsort(x)).astype(float)


def main():
    R = {p.stem: np.load(p)["acts"] for p in (HERE / "acts_rule").glob("*.npz")}
    G = {k: np.load(HERE / f"acts/{k}.npz") for k in ("must", "not_important")}
    keys = list(WEIGHT)
    w = np.array([WEIGHT[k] for k in keys])
    print("behavioural weight: " + ", ".join(f"{k} {WEIGHT[k]:+.2f}" for k in keys))
    for pn, pi in (("P3", 2), ("last", 3)):
        print(f"--- {pn}: hs | push / cos / goal per wording ({', '.join(keys)}) | Spearman(weight, push), (weight, cos)")
        for L in (12, 16, 20, 24, 28, 32):
            A = {k: v[:, pi, L].astype(np.float32) for k, v in R.items()}
            wb = unit(np.mean([unit((A[a] - A[b]).mean(0)) for a, b in FORM], 0))
            g = G["must"]["acts"][:, pi, L].astype(np.float32) - G["not_important"]["acts"][:, pi, L]
            ug = unit(g.mean(0))
            push, cs, gl = [], [], []
            for k in keys:
                d = A[f"{k}c"] - A["NEU"]
                push.append((d @ wb).mean()); cs.append(unit(d.mean(0)) @ wb); gl.append((d @ ug).mean())
            sp = lambda x: np.corrcoef(ranks(w), ranks(np.array(x)))[0, 1]
            cells = " | ".join(f"{p:+6.1f}/{c:+.2f}/{q:+6.1f}" for p, c, q in zip(push, cs, gl))
            print(f"{L:3} | {cells} | {sp(push):+.2f}, {sp(cs):+.2f}")
        print()


if __name__ == "__main__":
    main()
