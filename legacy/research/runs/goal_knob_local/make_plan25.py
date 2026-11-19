"""Pre-registered choice for Exp 25c: the (layer, method) with the largest held-out margin over the null's 95th percentile;
write steering plans only if that margin is positive. Usage: /opt/homebrew/bin/python3.13 make_plan25.py"""
import json
a = json.load(open("exp25_analysis.json"))
best = max(((L, m, v[m]["held_out_spearman"] - v[m]["null_95"]) for L, v in a["layers"].items() for m in ("reg", "svd")), key=lambda x: x[2])
L, m, margin = best
print("best", L, m, "margin", round(margin, 3))
if margin <= 0:
    print("no positive margin: no steering (rule)")
    raise SystemExit(1)
base = {"vecs": {"gen": f"gen_dirs.npz:persist_{m}_L{L}", "r0": "rand.npz:r0", "r1": "rand.npz:r1", "r2": "rand.npz:r2", "r3": "rand.npz:r3"}}
for name, sign, lab in (("plan25_down.json", "-", "-22"), ("plan25_up.json", "", "+22")):
    conds = [["none", None], [f"gen{lab}", f"rot|{{gen}}:{L}:{sign}22"]] + [[f"r{i}{lab}", f"rot|{{r{i}}}:{L}:{sign}22"] for i in range(4)]
    json.dump(dict(base, conds=conds), open(name, "w"))
print("plans written for layer", L, m)
