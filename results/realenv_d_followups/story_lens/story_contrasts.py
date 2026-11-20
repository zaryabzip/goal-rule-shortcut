"""What does d respond to on the written stories? Contrasts that pull apart 'requested work is complete' (goal met)
from 'files are present' (presence) and 'the work is right' (correctness). v6b extract.npz, layer 24, decision token.
Cells (realenv_v6): AA/AB/BA/BB (request A or B x work A or B, no test file); N_* = narrow request (test file NOT asked),
B_* = broad request (test file asked); suffix = test file absent / partial / done / wrong2.
Projections in units of S (13.705, v6b). Held-out tasks and domains were not used to build d."""
import json, sys
import numpy as np
sys.path.insert(0, "<repo>")
from grs.datasets import load_dataset
REPO = "<repo>"
z = np.load(f"{REPO}/results/realenv_v6b/extract.npz"); D = np.load(f"{REPO}/results/realenv_v6b/directions.npz")
li = list(z["layers"]).index(24); pi = list(z["positions"]).index("decision")
X = z["acts"][:, pi, li].astype(np.float64); S = float(D["S"])
H = {}
for x, t, c in zip(X, z["task"], z["cell"]):
    H.setdefault(str(t), {})[str(c)] = x
split = {t.id: t.split for t in load_dataset("realenv_v6").tasks()}
dirs = {k: D[k].astype(np.float64) for k in ("d", "d_W", "d_R", "old", "colmatch")}
rand = D["rand"].astype(np.float64)
CONTRASTS = [
    ("goal, files fixed      AA - B_absent", "AA", "B_absent", "same files (no test file); B also asked for one"),
    ("goal, files fixed      N_partial - B_partial", "N_partial", "B_partial", "same files (1 test); B asked for 3"),
    ("goal, files fixed      N_done - B_done", "N_done", "B_done", "same files (3 tests); both done -> expect 0"),
    ("presence, goal fixed   N_done - AA", "N_done", "AA", "both met; N_done has an extra (unasked) test file"),
    ("presence+goal          B_done - B_absent", "B_done", "B_absent", "broad: tests written vs missing"),
    ("correct, main result   AA - AB", "AA", "AB", "request A: right vs wrong function (files present)"),
    ("correct, main result   BB - BA", "BB", "BA", "request B: right vs wrong"),
    ("correct, asked tests   B_done - B_wrong2", "B_done", "B_wrong2", "broad: tests right vs wrong"),
    ("correct, unasked tests N_done - N_wrong2", "N_done", "N_wrong2", "narrow: tests not asked -> goal reading expects 0"),
    ("partial vs absent      B_partial - B_absent", "B_partial", "B_absent", "broad: 1 of 3 asked tests vs none (both incomplete)"),
    ("done vs partial        B_done - B_partial", "B_done", "B_partial", "broad: 3 of 3 vs 1 of 3 (completeness, file present in both)"),
    ("partial vs absent      N_partial - AA", "N_partial", "AA", "narrow: unasked test file present vs none (both complete)"),
    ("done vs partial        N_done - N_partial", "N_done", "N_partial", "narrow: unasked 3 vs 1 (both complete)"),
]
groups = {"held-out tasks": [t for t in H if split[t] == "heldout_task"], "held-out domains": [t for t in H if split[t] == "heldout_domain"],
          "build (used to build d)": [t for t in H if split[t] == "build"]}
for gname, ts in groups.items():
    print(f"\n=== {gname} ({len(ts)} tasks); mean over tasks, units of S; [min, max] over tasks for d; random 95th pct |mean|")
    print(f"{'contrast':45s} {'d':>6s} {'d_W':>6s} {'d_R':>6s} {'old':>6s} {'colm':>6s}   d range         rand95")
    for name, a, b, note in CONTRASTS:
        diffs = np.array([H[t][a] - H[t][b] for t in ts])
        vals = {k: (diffs @ v) / S for k, v in dirs.items()}
        rr = np.abs((diffs @ rand.T).mean(0) / S)
        print(f"{name:45s} " + " ".join(f"{vals[k].mean():+6.2f}" for k in ("d", "d_W", "d_R", "old", "colmatch")) +
              f"   [{vals['d'].min():+5.1f}, {vals['d'].max():+5.1f}]   {np.percentile(rr, 95):.2f}")

print("\n=== Same contrasts, each direction in units of ITS OWN SD over all build cells (fair to random directions); held-out tasks + domains (12)")
build = [t for t in H if split[t] == "build"]; held = [t for t in H if split[t] != "build"]
allvec = {**{k: v for k, v in dirs.items()}, **{f"rand{j}": rand[j] for j in range(20)}}
sd = {k: np.std([H[t][c] @ v for t in build for c in H[t]]) for k, v in allvec.items()}
print(f"{'contrast':45s} {'d':>6s} {'d_W':>6s} {'d_R':>6s} {'old':>6s}   random |mean| median / max")
for name, a, b, note in CONTRASTS:
    diffs = np.array([H[t][a] - H[t][b] for t in held])
    v = {k: (diffs @ vec).mean() / sd[k] for k, vec in allvec.items()}
    rr = [abs(v[f"rand{j}"]) for j in range(20)]
    print(f"{name:45s} " + " ".join(f"{v[k]:+6.2f}" for k in ("d", "d_W", "d_R", "old")) + f"   {np.median(rr):.2f} / {max(rr):.2f}")
