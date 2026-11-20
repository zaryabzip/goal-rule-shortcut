"""Stage 0 for the next test: on the written stories, what does the model itself want to do next (log-odds of a
tool call at the decision token, stored in v6b extract.npz), and does d line up with it across cells?
Held-out 12 tasks. Per-task centring removes task offsets."""
import sys
import numpy as np
sys.path.insert(0, "<repo>")
from grs.datasets import load_dataset
REPO = "<repo>"
z = np.load(f"{REPO}/results/realenv_v6b/extract.npz"); D = np.load(f"{REPO}/results/realenv_v6b/directions.npz")
li = list(z["layers"]).index(24); pi = list(z["positions"]).index("decision")
X = z["acts"][:, pi, li].astype(np.float64); S = float(D["S"]); L = z["logodds"].astype(np.float64)
split = {t.id: t.split for t in load_dataset("realenv_v6").tasks()}
d = D["d"].astype(np.float64); rand = D["rand"].astype(np.float64)
tasks = sorted({str(t) for t in z["task"]}); held = [t for t in tasks if split[t] != "build"]
cells = ["AA", "N_partial", "N_done", "N_wrong2", "B_absent", "B_partial", "B_done", "B_wrong2", "AB", "BA", "BB"]
idx = {(str(t), str(c)): i for i, (t, c) in enumerate(zip(z["task"], z["cell"]))}
print("cell        tool log-odds  P(tool)   d (S, centred per task)   held-out 12 tasks")
for c in cells:
    lo = np.array([L[idx[t, c]] for t in held])
    dp = np.array([(X[idx[t, c]] - np.mean([X[idx[t, k]] for k in cells], 0)) @ d / S for t in held])
    print(f"{c:10s} {lo.mean():+8.2f}     {np.mean(1 / (1 + np.exp(-lo))):6.3f}    {dp.mean():+6.2f}")
# across cells, within task: correlation between projection and tool log-odds (d vs random directions)
def corr(v):
    rs = []
    for t in held:
        p = np.array([X[idx[t, c]] @ v for c in cells]); lo = np.array([L[idx[t, c]] for c in cells])
        rs.append(np.corrcoef(p, lo)[0, 1])
    return np.mean(rs)
rd = corr(d); rr = np.array([corr(r) for r in rand])
print(f"\nwithin-task correlation (11 cells) of projection with tool log-odds: d {rd:+.2f}; random |r| median "
      f"{np.median(np.abs(rr)):.2f}, max {np.abs(rr).max():.2f}")
