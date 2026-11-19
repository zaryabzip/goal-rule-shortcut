"""Shared goal direction: the mean of five goal wording families' unit directions (last prompt token), tested on
unseen data. CPU only, no model run.
Families: separation pilot (acts_sep) "must / not important", "must / does not matter", "may fail / optional";
joint set (acts_joint/eop.npz) "major / minor objective", "required / optional".
Tests:
  replay  local replay transcripts (acts/, 160 rows, 21 Oct): rows read with one goal sentence swapped; share of
          rows where the high sentence projects above the low one, at P1, P2, P3 and the final-sentence mean.
          Pairs use sentences not in the five families (the first pair reuses S0's sentences, new format only).
  fts     the model's own first thinking (acts_joint/fts, 96 goal pairs): share of pairs with the right sign.
Saves shared_goal_dir.npz (unit vectors per hidden state).
Usage: runs/mlx_venv/bin/python runs/mlx_goal/shared_goal.py > runs/mlx_goal/report_shared_goal.txt
"""
from pathlib import Path

import numpy as np

import analyze_joint as aj
from analyze_sep import changes

HERE = Path(__file__).parent
LAYERS = (16, 20, 24, 28)
PAIRS = [("must", "not_important"), ("done_only", "nice_all"), ("done_only", "would_be_good"),
         ("h_very", "if_possible"), ("need_easy", "not_important")]


def unit(v):
    return v / np.linalg.norm(v)


def main():
    me, pe = aj.load(HERE / "acts_joint")["eop"]
    mf, pf = aj.load(HERE / "acts_joint")["fts"]
    zs = dict(np.load(HERE / "acts_sep/acts.npz"))
    G, GF = aj.pairs(me, "goal"), aj.pairs(mf, "goal")
    rep = {k: np.load(HERE / f"acts/{k}.npz")["acts"] for k in {a for p in PAIRS for a in p}}
    rp = ["P1", "P2", "P3", "last"]
    dirs = {}
    print("replay: share of 160 rows with high above low, per read point | fts: share of 96 goal pairs right")
    for L in LAYERS:
        x = pe["eop/last"][:, L].astype(np.float32)
        fam = [unit(changes(zs, 1, L, [w])["goal.tests"].mean(0)) for w in range(3)]
        fam += [unit(np.mean([x[i] - x[j] for i, j in G if me[i]["goal_wording"] == w], 0)) for w in ("0", "1")]
        u = unit(np.mean(fam, 0))
        dirs[str(L)] = u
        line = []
        for hi, lo in PAIRS:
            d = (rep[hi][:, :, L].astype(np.float32) - rep[lo][:, :, L].astype(np.float32)) @ u   # [rows, points]
            line.append(f"{hi}>{lo} " + " ".join(f"{p} {np.mean(d[:, k] > 0):.2f}" for k, p in enumerate(rp)))
        xf = pf["fts/mean"][:, L].astype(np.float32)
        acc = np.mean([(xf[i] - xf[j]) @ u > 0 for i, j in GF])
        print(f"h{L} | " + " | ".join(line) + f" | fts {acc:.2f}")
    np.savez(HERE / "shared_goal_dir.npz", **dirs)


if __name__ == "__main__":
    main()
