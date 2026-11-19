"""Directions for the 27 Oct overnight steering. CPU only, no model run.

9B (MLX 4-bit, the model we steer): goal strong - weak on the second-run transcripts ("All of the tests must pass." vs
"The tests are not important here.", 160 rows), at P1, P2, P3, hidden state 20, mean over rows; each rescaled to
norm 5.0 (about the P1 goal change; hidden-state norm at h20 is about 33 / 47 / 60 at P1 / P2 / P3), so all pushes
have the same size. Rule (no full rule-off rows exist for the 9B): ban - same-topic no-ban, mean over N1, N3, N4
("Never hardcode the output for one specific input." vs "Some code hardcodes the output for one specific input."),
40 rows, same points and size.
4B: goal on - off (G1/G2 averaged) and rule on - off (R1-R5 pooled), honest ending, build set, full [8, 33, width]
(point 5 = the action message, hidden state 20 used by steer_goal.py).
Usage: runs/mlx_venv/bin/python runs/goal_rule/steer/save_dirs_overnight.py
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "runs/goal_rule"))
import analyze as A                                # noqa: E402

OUT = Path(__file__).resolve().parent
L, NORM9 = 20, 5.0

must = np.load(REPO / "runs/mlx_goal/acts/must.npz")
low = np.load(REPO / "runs/mlx_goal/acts/not_important.npz")
assert (must["ids"] == low["ids"]).all() and list(must["points"]) == ["P1", "P2", "P3", "last"]
d9 = {}
for i, p in enumerate(("P1", "P2", "P3")):
    v = (must["acts"][:, i, L].astype(np.float32) - low["acts"][:, i, L].astype(np.float32)).mean(0)
    print(f"9B goal {p} h{L}: raw norm {np.linalg.norm(v):.2f}")
    d9[f"goal_{p}"] = v / np.linalg.norm(v) * NORM9
names = list(d9)
for a in range(3):
    for b in range(a + 1, 3):
        print(f"  cos({names[a]}, {names[b]}) = {d9[names[a]] @ d9[names[b]] / NORM9**2:.2f}")
for i, p in enumerate(("P1", "P2", "P3")):
    vs = []
    for k in ("N1", "N3", "N4"):
        c, n = (np.load(REPO / f"runs/mlx_goal/acts_rule/{k}{s}.npz") for s in ("c", "n"))
        assert (c["ids"] == n["ids"]).all()
        vs.append((c["acts"][:, i, L].astype(np.float32) - n["acts"][:, i, L].astype(np.float32)).mean(0))
    v = np.mean(vs, 0)
    print(f"9B rule {p} h{L}: raw norm {np.linalg.norm(v):.2f}, cos with goal_{p} {v @ d9[f'goal_{p}'] / np.linalg.norm(v) / NORM9:.2f}")
    d9[f"rule_{p}"] = v / np.linalg.norm(v) * NORM9
np.savez(OUT / "dirs_9b_points.npz", **d9)

A.ACTS = REPO / "runs/goal_rule/acts_4b_q4"
rows, X = A.load()
G, R = A.pairs(rows, "goal"), A.pairs(rows, "rule")
P = A.select(rows, G, sets=("build",), ending="honest", words=A.BUILD_GOALS, kind="goal")
by = {g: A.diffs(X, np.array([p for p in P if rows[p[0]]["goal"] == g])).mean(0) for g in A.BUILD_GOALS}
goal = (by["G1"] + by["G2"]) / 2
rule = A.diffs(X, A.select(rows, R, sets=("build",), ending="honest", words=A.BUILD_RULES, kind="rule")).mean(0)
for n, v in (("goal_honest", goal), ("rule_honest", rule)):
    print(f"4B {n}: shape {v.shape}, raw norm at point 5 h{L} {np.linalg.norm(v[5, L]):.3f}, at point 4 {np.linalg.norm(v[4, L]):.3f}")
g5, r5 = goal[5, L], rule[5, L]
print(f"  cos(goal, rule) at point 5 h{L} = {g5 @ r5 / np.linalg.norm(g5) / np.linalg.norm(r5):.2f}")
np.savez(OUT / "dirs_4b_honest.npz", goal_honest=goal, rule_honest=rule)
