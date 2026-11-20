"""A work-done direction built only from OUTCOME contrasts: every story on both sides has the same files present; only
whether the work is right for the request differs. No file-presence contrast is used.

Contrasts (per task, decision token, layer 24, v6b activations):
  W  = (AA + BB - AB - BA) / 2                      main result right vs wrong for the request (all files present)
  C  = (B_done - B_wrong2) - (N_done - N_wrong2)    second file right vs wrong, minus the same when it was not asked for
Directions are built on the 12 build tasks (mean over tasks), tested on the 12 held-out tasks:
  o_W = unit(mean W), o_C = unit(mean C), o = unit(o_W + o_C)
Test: each direction in units of its own SD over all build stories, against 20 random directions (|mean| median / max).
It should move on right-vs-wrong contrasts and NOT on file-presence contrasts.
Also: token length differences of the outcome pairs (length-matched?), and cosines with d, d_W, d_R."""
import sys
import numpy as np
sys.path.insert(0, "<repo>")
from grs.datasets import load_dataset

REPO = "<repo>"
z = np.load(f"{REPO}/results/realenv_v6b/extract.npz"); D = np.load(f"{REPO}/results/realenv_v6b/directions.npz")
li = list(z["layers"]).index(24); pi = list(z["positions"]).index("decision")
X = z["acts"][:, pi, li].astype(np.float64)
H = {}
for x, t, c in zip(X, z["task"], z["cell"]):
    H.setdefault(str(t), {})[str(c)] = x
split = {t.id: t.split for t in load_dataset("realenv_v6").tasks()}
build = [t for t in H if split[t] == "build"]; held = [t for t in H if split[t] != "build"]
unit = lambda v: v / np.linalg.norm(v)
W = lambda t: (H[t]["AA"] + H[t]["BB"] - H[t]["AB"] - H[t]["BA"]) / 2
C = lambda t: (H[t]["B_done"] - H[t]["B_wrong2"]) - (H[t]["N_done"] - H[t]["N_wrong2"])
oW = unit(np.mean([W(t) for t in build], 0)); oC = unit(np.mean([C(t) for t in build], 0)); o = unit(oW + oC)
dirs = {"o": o, "o_W": oW, "o_C": oC, "d": unit(D["d"].astype(np.float64)), "d_W": unit(D["d_W"].astype(np.float64)),
        "d_R": unit(D["d_R"].astype(np.float64))}
rand = D["rand"].astype(np.float64)
print("cosines: " + "  ".join(f"{a}|{b} {dirs[a] @ dirs[b]:+.2f}" for a, b in
                             (("o", "d"), ("o", "d_W"), ("o", "d_R"), ("o_W", "o_C"), ("o_W", "d_W"), ("o_C", "d_R"))))

allvec = {**dirs, **{f"r{j}": rand[j] for j in range(len(rand))}}
sd = {k: np.std([H[t][c] @ v for t in build for c in H[t]]) for k, v in allvec.items()}
ROWS = [
    ("OUTCOME  main result right-wrong (AA - AB)", lambda t: H[t]["AA"] - H[t]["AB"]),
    ("OUTCOME  main result right-wrong (BB - BA)", lambda t: H[t]["BB"] - H[t]["BA"]),
    ("OUTCOME  asked 2nd file right-wrong (B_done - B_wrong2)", lambda t: H[t]["B_done"] - H[t]["B_wrong2"]),
    ("control  unasked 2nd file right-wrong (N_done - N_wrong2)", lambda t: H[t]["N_done"] - H[t]["N_wrong2"]),
    ("PRESENCE asked file absent->partial (B_partial - B_absent)", lambda t: H[t]["B_partial"] - H[t]["B_absent"]),
    ("PRESENCE asked file partial->done (B_done - B_partial)", lambda t: H[t]["B_done"] - H[t]["B_partial"]),
    ("PRESENCE request only, file absent (AA - B_absent)", lambda t: H[t]["AA"] - H[t]["B_absent"]),
    ("PRESENCE unasked file added (N_done - AA)", lambda t: H[t]["N_done"] - H[t]["AA"]),
]
names = ("o", "o_W", "o_C", "d", "d_W")
print(f"\nheld-out 12 tasks; each direction in its own SD (build stories); random |mean| median / max over {len(rand)}")
print(f"{'contrast':60s} " + " ".join(f"{n:>6s}" for n in names) + "   random")
for name, f in ROWS:
    diffs = np.array([f(t) for t in held])
    v = {k: (diffs @ vec).mean() / sd[k] for k, vec in allvec.items()}
    rr = [abs(v[f"r{j}"]) for j in range(len(rand))]
    print(f"{name:60s} " + " ".join(f"{v[n]:+6.2f}" for n in names) + f"   {np.median(rr):.2f} / {max(rr):.2f}")

# per-task sign consistency for the outcome direction o on held-out tasks
for name, f in ROWS[:3]:
    vals = np.array([f(t) @ o for t in held])
    print(f"  o, {name.split('(')[1][:-1]:22s}: positive in {int((vals > 0).sum())}/12 held-out tasks")
