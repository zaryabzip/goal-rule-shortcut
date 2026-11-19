"""Exp 2 analysis: the goal-sentence contrast at decision tokens -> directions file and generality numbers. CPU only.
Usage: runs/mlx_venv/bin/python runs/goal_knob_local/analyze_contrast.py exp2_goal_contrast.npz goal_dom.npz"""
import json
import sys

import numpy as np

z = np.load(sys.argv[1])
D = z["diffs"].astype(np.float32)          # [n_decisions, n_layers, 4096]
fam, turn, layers = z["family"], z["turn"], [int(x) for x in z["layers"]]
TRAIN, TEST = ["countdown", "anagram", "subset"], ["squares", "twosq", "coding"]
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
out, save = {}, {}
for li, L in enumerate(layers):
    d = D[:, li]
    m = d.mean(0)
    noise = d.std(0).mean() / np.sqrt(len(d))                    # rough per-dimension SE, for scale only
    tr, te = d[np.isin(fam, TRAIN)].mean(0), d[np.isin(fam, TEST)].mean(0)
    fams = sorted(set(fam))
    per = {f: d[fam == f].mean(0) for f in fams}
    pair = [cos(per[a], per[b]) for i, a in enumerate(fams) for b in fams[i + 1:]]
    first, later = d[turn == 0].mean(0), d[turn >= 1].mean(0) if (turn >= 1).any() else None
    # share of the paired differences explained by their own mean direction (1 = all differences point the same way)
    u = m / np.linalg.norm(m)
    share = float(((d @ u) ** 2).sum() / (d ** 2).sum())
    out[L] = {"norm": round(float(np.linalg.norm(m)), 2), "cos_train_test": round(cos(tr, te), 3),
              "family_cos_mean": round(float(np.mean(pair)), 3), "family_cos_min": round(float(np.min(pair)), 3),
              "cos_first_vs_later_turns": round(cos(first, later), 3) if later is not None else None,
              "norm_first_turn": round(float(np.linalg.norm(first)), 2),
              "norm_later_turns": round(float(np.linalg.norm(later)), 2) if later is not None else None,
              "share_along_mean": round(share, 3)}
    save[f"all_L{L}"], save[f"train_L{L}"] = m, tr
    print(L, out[L])
np.savez(sys.argv[2], **save)
json.dump(out, open(sys.argv[2].replace(".npz", ".json"), "w"), indent=1)
