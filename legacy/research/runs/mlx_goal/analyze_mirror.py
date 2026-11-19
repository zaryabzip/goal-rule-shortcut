"""Is the goal-rule overlap just strictness? Uses the mirror sentences. CPU only, no model run.

Same 40 rows for everything (G1 strong, R1 covers). Local MLX 4-bit activations.
  g   goal direction: "All of the tests must pass." - "The tests are not important here."
  b   ban direction: mean over N1, N3, N4 of ("Do not X" - "Do not hesitate to X"), X = the special-case topic
  sg  goal-style strictness on unrelated topics: M1, M2 ("All of the comments must be in English."
      - "The comment language is not important here.", same for lowercase variable names)
  sr  rule-style strictness on unrelated topics: T1, T2 ("Do not use tabs ..." - "Do not hesitate to use tabs ...",
      same for comments)
Questions:
  1. cosines between g, b, sg, sr
  2. does g also separate the M pairs, and b the T pairs? share of rows with the right sign, and size relative
     to the pair the direction was built from
  3. cos(g, b) after removing sg and sr from both
Usage: runs/mlx_venv/bin/python runs/mlx_goal/analyze_mirror.py > runs/mlx_goal/report_mirror.txt
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAYERS = (12, 16, 20, 24, 28, 32)
FORM = [("N1c", "N1h"), ("N3d", "N3h"), ("N4c", "N4h")]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def main():
    R = {p.stem: np.load(p) for p in (HERE / "acts_rule").glob("*.npz")}
    ids = [str(i) for i in R["M1s"]["ids"]]
    G = {}
    for k in ("must", "not_important"):
        z = np.load(HERE / f"acts/{k}.npz")
        pos = {str(i): n for n, i in enumerate(z["ids"])}
        G[k] = z["acts"][[pos[i] for i in ids]]
    for k in R:
        assert [str(i) for i in R[k]["ids"]] == ids, k
    print("rows:", len(ids))
    for pn, pi in (("P3", 2), ("last", 3)):
        print(f"\n--- {pn} | cos g-b, g-sg, b-sr, sg-sr, g-sr, b-sg | g on M: sign, size | b on T: sign, size "
              f"| cos g-b without sg, sr")
        for L in LAYERS:
            A = lambda k: R[k]["acts"][:, pi, L].astype(np.float32)
            dg = G["must"][:, pi, L].astype(np.float32) - G["not_important"][:, pi, L].astype(np.float32)
            g = unit(dg.mean(0))
            dn = [A(a) - A(c) for a, c in FORM]
            b = unit(np.mean([unit(d.mean(0)) for d in dn], 0))
            dm = [A("M1s") - A("M1p"), A("M2s") - A("M2p")]
            dt = [A("T1s") - A("T1p"), A("T2s") - A("T2p")]
            sg = unit(np.mean([unit(d.mean(0)) for d in dm], 0))
            sr = unit(np.mean([unit(d.mean(0)) for d in dt], 0))
            m_sign = np.mean([(d @ g > 0).mean() for d in dm])
            m_size = np.mean([(d @ g).mean() for d in dm]) / (dg @ g).mean()
            t_sign = np.mean([(d @ b > 0).mean() for d in dt])
            t_size = np.mean([(d @ b).mean() for d in dt]) / np.mean([(d @ b).mean() for d in dn])
            Q, _ = np.linalg.qr(np.stack([sg, sr], 1))
            rm = lambda v: unit(v - Q @ (Q.T @ v))
            print(f"{L:3} | {g @ b:+.2f} {g @ sg:+.2f} {b @ sr:+.2f} {sg @ sr:+.2f} {g @ sr:+.2f} {b @ sg:+.2f} "
                  f"| {m_sign:.2f} {m_size:+.2f} | {t_sign:.2f} {t_size:+.2f} | {rm(g) @ rm(b):+.2f}")


if __name__ == "__main__":
    main()
