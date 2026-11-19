"""Pick the Q1 generation setting from the screen (rule fixed before the screen ended): among the goal directions
(dec, avg x block x size), the largest antisymmetric part (% of the swap) that is above every random push of the same
kind, with down > 0 (up is left to the generation test, cut from the screen for time). Prints "kind L k", or "none" if no candidate qualifies."""
import json
from pathlib import Path

import numpy as np

R = json.load(open(Path(__file__).resolve().parent / "q1" / "screen.json"))
s0, w0 = np.mean(R["strong|none"]), np.mean(R["weak|none"])
names = {k.split("|")[1] for k in R if k.count("|") == 2}
stat = {}
for n in names:
    if all(f"{side}|{n}|{sg}" in R for side, sg in (("strong", "-"), ("strong", "+"))):
        stat[n] = dict(down=np.mean(R[f"strong|{n}|-"]) - s0,
                       anti=(np.mean(R[f"strong|{n}|-"]) - np.mean(R[f"strong|{n}|+"])) / 2)
best = None
for n, v in stat.items():
    if n.startswith("rand"):
        continue
    kind = n.split("_")[0]
    rand = [s["anti"] for m, s in stat.items() if m.startswith("rand" + kind)]
    if rand and v["anti"] > max(rand) and v["down"] > 0 and (best is None or v["anti"] > stat[best]["anti"]):
        best = n
if best is None:
    print("none")
else:
    kind, rest = best.split("_", 1)
    L, k = rest[1:].split("x")
    print(kind, L, k)
