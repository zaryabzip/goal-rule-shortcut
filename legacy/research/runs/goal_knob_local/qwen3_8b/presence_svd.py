"""SVD of the goal-presence differences (CPU; goal_trace.py calls it at the end). User: "u can do svd analysis too".
Inputs (qg/presence.npz): per block, h(goal) - h(no goal) averaged over the shared tokens, for
  build   10 coding tasks x G1-G3 (30)     held  10 held-out coding tasks x their GH wording     fam  9 regex/SQL tasks
Per block:
  build SVD (uncentred: the shared part is the signal)  share of energy in PC1 and PC1-3
  transfer   |cos| of each held-out / regex / SQL difference with build PC1, and the share of its energy inside build
             PC1-3 (a random direction gets about 1/4096 and 3/4096)
  sign       how many of them point the same way as build PC1
  all SVD    the same SVD over all 49 together: PC1's share, and each group's mean loading on it
  centred    SVD after removing the 49-difference mean: does what is left split by family (task-specific parts)?
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    Z = np.load(HERE / "qg" / "presence.npz")
    fid = list(Z["fam_ids"])
    rx = [i for i, x in enumerate(fid) if x.startswith("regex")]
    sq = [i for i, x in enumerate(fid) if x.startswith("sql")]
    u = lambda v: v / np.linalg.norm(v)
    print("\nSVD of 'there is a goal' (goal minus no-goal differences)", flush=True)
    print("  block | build PC1 / PC1-3 energy | |cos| with build PC1: held / regex / SQL | in build PC1-3: held / regex / SQL "
          "| same sign: held / regex / SQL | all-49 PC1 energy | centred PC1: regex vs SQL loading", flush=True)
    for L in (12, 18, 21, 24, 27, 30, 33, 36):
        B = Z["per_wd"][:, :, L - 1].reshape(-1, Z["per_wd"].shape[-1])
        H, F = Z["held"][:, L - 1], Z["fam"][:, L - 1]
        _, s, Vt = np.linalg.svd(B, full_matrices=False)
        e = s ** 2 / np.sum(s ** 2)
        pc1 = Vt[0] if Vt[0] @ B.mean(0) >= 0 else -Vt[0]
        top3 = Vt[:3]
        c = lambda X: np.mean([abs(float(u(x) @ pc1)) for x in X])
        inside = lambda X: np.mean([float(np.sum((top3 @ u(x)) ** 2)) for x in X])
        same = lambda X: sum(float(x @ pc1) > 0 for x in X)
        A = np.concatenate([B, H, F])
        _, sa, Va = np.linalg.svd(A, full_matrices=False)
        Ac = A - A.mean(0)
        _, _, Vc = np.linalg.svd(Ac, full_matrices=False)
        load = Ac @ Vc[0]
        fo = len(B) + len(H)
        print(f"  L{L:2}  | {e[0]:.2f} / {e[:3].sum():.2f}               | {c(H):.2f} / {c(F[rx]):.2f} / {c(F[sq]):.2f}"
              f"                     | {inside(H):.2f} / {inside(F[rx]):.2f} / {inside(F[sq]):.2f}"
              f"                   | {same(H)}/{len(H)} / {same(F[rx])}/{len(rx)} / {same(F[sq])}/{len(sq)}"
              f"           | {sa[0] ** 2 / np.sum(sa ** 2):.2f}            | {load[[fo + i for i in rx]].mean():+.2f} vs "
              f"{load[[fo + i for i in sq]].mean():+.2f}", flush=True)


if __name__ == "__main__":
    main()
