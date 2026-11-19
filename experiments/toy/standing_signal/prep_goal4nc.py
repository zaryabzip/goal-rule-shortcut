"""Inputs for goal4nc (necessity / proof-of-use tests). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python prep_goal4nc.py
Part B directions (the masking-derived signal, result #3 "subspace shape"): for every held-out domain h, the request
rotated-out subspace at module 17 (top 5 of the other four domains' rotated-out directions, as in the S4 test of
analyze_goal4x.py), made orthogonal to the irrelevant-remark rotated-out subspace of the same four domains (top 5), and
that irrelevant subspace itself. Principal-angle cosines between the two (before orthogonalising) are printed.
Part A pairs: the target-swap pairs (goal4ts_items.json) whose two prompts have the same length and differ only before
the last check output. Writes runs/standing_signal/goal4nc_prep.json."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "runs/standing_signal"
Z = np.load(D / "goal4x_out/goal4x_shape.npz"); P = json.load(open(D / "sae4_inputs.json"))
tasks = sorted({(r["kind"], r["family"]) for r in P}); kind_of = np.array([t[0] for t in tasks]); KINDS = "CMFSE"
tix = {t: [r["key"] for r in P if (r["kind"], r["family"]) == t] for t in tasks}
kpos = {k: i for i, k in enumerate(list(Z["keys"]))}


def rotdirs(c, l):
    return np.stack([np.concatenate([Z[f"rot_{c}_L{l}"][kpos[k]].astype(np.float64) for k in tix[t]]) for t in tasks])


A, N = rotdirs("goal", 17), rotdirs("neutral", 17); dirs = {}
for h in KINDS:
    tr = kind_of != h
    Ua = np.linalg.svd(A[tr].reshape(-1, A.shape[-1]), full_matrices=False)[2][:5]
    Ub = np.linalg.svd(N[tr].reshape(-1, N.shape[-1]), full_matrices=False)[2][:5]
    cos = np.linalg.svd(Ua @ Ub.T, compute_uv=False)
    Ur = Ua - (Ua @ Ub.T) @ Ub                                            # the part not shared with the irrelevant subspace
    Ur = np.linalg.svd(Ur, full_matrices=False)[2][:5]                    # orthonormal rows
    print(h, "principal-angle cosines request vs irrelevant:", np.round(cos, 3), "| max |Ur.Ub|", round(float(np.abs(Ur @ Ub.T).max()), 6))
    dirs[h] = dict(req=Ur.tolist(), irr=Ub.tolist())

I = json.load(open(D / "goal4ts_items.json")); pairs = []
TR_ID = 151665                                                            # <tool_response>
for i in range(0, len(I), 2):
    a, b = I[i], I[i + 1]
    assert a["status"] == "met" and b["status"] == "missed" and a["tid"] == b["tid"] and a["step"] == b["step"]
    if len(a["ids"]) != len(b["ids"]):
        continue
    p0 = max(j for j, t in enumerate(a["ids"]) if t == TR_ID)
    diff = [j for j, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y]
    assert diff and max(diff) < p0 and a["ids"][p0:] == b["ids"][p0:]
    pairs.append(dict(tid=a["tid"], dom=a["dom"], step=a["step"], value=a["value"], last_check=a["last_check"],
                      met=a["ids"], missed=b["ids"], p0=p0))
print(len(pairs), "aligned pairs of", len(I) // 2, "| by domain", {d: sum(p["dom"] == d for p in pairs) for d in "MFSE"})
json.dump(dict(dirs=dirs, pairs=pairs), open(D / "goal4nc_prep.json", "w"))
