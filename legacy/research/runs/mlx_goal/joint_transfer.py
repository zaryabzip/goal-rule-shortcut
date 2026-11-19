"""Directions built at the end of the prompt (all eop main cases), tested on the fts pairs (paired accuracy).
Writes report_joint_transfer.txt. CPU only.
Usage: runs/mlx_venv/bin/python runs/mlx_goal/joint_transfer.py > runs/mlx_goal/report_joint_transfer.txt
"""
from pathlib import Path

import numpy as np

import analyze_joint as aj

S = aj.load(Path(__file__).parent / "acts_joint")
me, pe = S["eop"]
mf, pf = S["fts"]
print("Directions built at eop (all eop main cases), tested on fts pairs; paired accuracy (share right sign)")
print(" hs | from eop/last -> fts/mean: goal rule short | from eop/think -> fts/mean | eop/last -> fts/last (same token, check)")
for L in (8, 12, 16, 20, 24, 28, 32):
    out = []
    for src, dst in (("eop/last", "fts/mean"), ("eop/think", "fts/mean"), ("eop/last", "fts/last")):
        xe, xf = pe[src][:, L].astype(np.float32), pf[dst][:, L].astype(np.float32)
        r = []
        for f in aj.FACTORS:
            aj.FACTOR = f
            r.append(aj.acc(xf, aj.pairs(mf, f), aj.direction(xe, me, aj.pairs(me, f))))
        out.append(" ".join(f"{v:.2f}" for v in r))
    print(f" {L:2} | {out[0]} | {out[1]} | {out[2]}")
