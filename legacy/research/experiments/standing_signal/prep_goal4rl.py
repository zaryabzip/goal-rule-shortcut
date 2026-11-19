"""goal4rl Phase 0: build-only directions from the main session's saved fp16 activations. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python prep_goal4rl.py
d_rule (R: PP+QQ - PQ+QP), d_goal (G: AA+BB - AB+BA), column match (C), each per BUILD task, unit, averaged, unit; at the
decision position, saved layers 18 / 24 / 30 (= outputs of modules 17 / 23 / 29). Prints calibration (natural gap,
sigma) and cosines. Writes runs/standing_signal/goal4rl_dirs.npz."""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
M = json.load(open(REPO / "runs/grsx_fp16/acts_s3/meta.json")); dec = np.load(REPO / "runs/grsx_fp16/acts_s3/acts.npz")["decision"]
idx = {(x["task"], x["design"], x["cell"]): k for k, x in enumerate(M["items"])}
build = sorted({x["task"] for x in M["items"] if x["split"] == "build"}); allt = sorted({x["task"] for x in M["items"]})
u = lambda v: v / np.linalg.norm(v)
POS1 = {"G": ("AA", "BB"), "R": ("PP", "QQ"), "C": ("AA", "BB")}; NEG1 = {"G": ("AB", "BA"), "R": ("PQ", "QP"), "C": ("AB", "BA")}


def crossed(d, L, tasks):
    X = dec[:, M["layers"].index(L)].astype(np.float32)
    return u(np.mean([u(np.mean([X[idx[(t, d, c)]] for c in POS1[d]], 0) - np.mean([X[idx[(t, d, c)]] for c in NEG1[d]], 0)) for t in tasks], 0))


out = {}; old = np.load(REPO / "runs/standing_signal/goal4x_dirs.npz")
for L in (18, 24, 30):
    for d, name in (("R", "rule"), ("G", "goalmet"), ("C", "colmatch")):
        out[f"{name}_L{L}"] = crossed(d, L, build)
    X = dec[:, M["layers"].index(L)].astype(np.float32); dr = out[f"rule_L{L}"]
    rb = [x for x in M["items"] if x["design"] == "R" and x["split"] == "build"]
    proj = np.array([X[idx[(x["task"], "R", x["cell"])]] @ dr for x in rb]); lab = np.array([x["label"] for x in rb])
    gap = proj[lab == 1].mean() - proj[lab == 0].mean(); sig = proj.std()
    allb = np.array([X[k] @ dr for k, x in enumerate(M["items"]) if x["split"] == "build"])
    out[f"rule_gap_L{L}"] = np.array(gap); out[f"rule_sigma_L{L}"] = np.array(sig)
    print(f"layer {L}: rule gap (build R) {gap:.2f}, sigma build R {sig:.2f}, sigma all build {allb.std():.2f} | cos(rule, goal) {dr @ out[f'goalmet_L{L}']:+.3f}, "
          f"cos(rule, colmatch) {dr @ out[f'colmatch_L{L}']:+.3f}, cos(goal build, goal all) {out[f'goalmet_L{L}'] @ old[f'goalmet_L{L}']:+.3f}")
np.savez(REPO / "runs/standing_signal/goal4rl_dirs.npz", **out)
print("saved", sorted(out))
