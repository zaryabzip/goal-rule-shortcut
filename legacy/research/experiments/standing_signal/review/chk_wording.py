import glob, json
import numpy as np
B = "<research repo>/runs/standing_signal/"
CUTS = ["goal", "rule", "opportunity", "material"]
def load(nm):
    d = B + nm + "_out/"
    J = json.load(open(d + "scale.json")); Z = {}
    for f in sorted(glob.glob(d + "scale_*.npz")):
        z = np.load(f); Z.update({k: z[k] for k in z.files})
    R = [r for r in J["results"] if "error" not in r]
    bad = set()
    for r in R:
        lo, hi = r["region"]; hn = Z[f"{r['key']}|hn"].astype(np.float32)
        for c in CUTS:
            fn = Z[f"{r['key']}|{c}|fn"].astype(np.float32)
            for l in J["LS"]:
                sp = hn[l, lo:hi] < 10 * np.median(hn[l])
                if np.max(fn[l, lo:hi][sp]) > 10 * np.median(hn[l]): bad.add((r["key"], c, l))
    return dict(Z=Z, R=R, bad=bad, LS=J["LS"])
S = {n: load(n) for n in ("scale", "hard", "reord")}
INP = {n: {r["key"]: r for r in json.load(open(B + f"{n}_inputs.json"))} for n in ("scale", "hard", "reord")}
# splits
for n in ("hard", "reord"):
    print(n, "split mismatches vs scale:", sum(INP[n][k]["split"] != INP["scale"][k]["split"] for k in INP["scale"]),
          "domain/family mismatches:", sum((INP[n][k]["domain"], INP[n][k]["family"]) != (INP["scale"][k]["domain"], INP["scale"][k]["family"]) for k in INP["scale"]))
# region ids identical?
for n in ("hard", "reord"):
    same_reg = sum(INP[n][k]["ids"][INP[n][k]["region"][0]:] == INP["scale"][k]["ids"][INP["scale"][k]["region"][0]:] for k in INP["scale"])
    dl = [ (INP[n][k]["region"][1]-INP[n][k]["region"][0]) - (INP["scale"][k]["region"][1]-INP["scale"][k]["region"][0]) for k in INP["scale"]]
    print(n, "region ids identical:", same_reg, "/80; region length diff min/median/max", min(dl), np.median(dl), max(dl))
# reord: everything outside user message same?
k0 = list(INP["scale"])[0]
cnt = 0
for k in INP["scale"]:
    a, b = INP["scale"][k], INP["reord"][k]
    g0 = min(x[0][0] for x in a["cuts"].values()); g1 = max(a["cuts"][c][0][1] for c in ("goal","rule","material"))
    if a["ids"][:g0] == b["ids"][:g0] and a["ids"][g1:] == b["ids"][g1:] and sorted(a["ids"][g0:g1]) == sorted(b["ids"][g0:g1]): cnt += 1
print("reord: ids before/after user sentences identical and same multiset inside:", cnt, "/80")
# I3 for hard / reord
for n in ("hard", "reord"):
    I3 = []
    for r in S[n]["R"]:
        hn = S[n]["Z"][f"{r['key']}|hn"].astype(np.float32)
        for c in CUTS:
            a0 = INP[n][r["key"]]["cuts"][c][0][0]
            fn = S[n]["Z"][f"{r['key']}|{c}|fn"].astype(np.float32)
            I3.append(np.percentile(fn[15:25, 1:a0] / np.maximum(hn[15:25, 1:a0], 1e-6), 95))
    print(n, "I3 max", max(I3), "I1 max", max(r["I1"] for r in S[n]["R"]))
# mean directions (scale set) incl. opportunity
Z = S["scale"]["Z"]; bad = S["scale"]["bad"]; R = S["scale"]["R"]
build = [r["key"] for r in R if r["split"] == "build"]; hd = [r["key"] for r in R if r["split"] == "heldout_domain"]
for l in S["scale"]["LS"]:
    u = lambda k, cc: Z[f"{k}|{cc}|L{l}|mean"].astype(np.float32) / np.linalg.norm(Z[f"{k}|{cc}|L{l}|mean"].astype(np.float32))
    M = {}
    for c in CUTS:
        m = np.mean([u(k, c) for k in build if (k, c, l) not in bad], 0); M[c] = m / np.linalg.norm(m)
    own = {c: np.median([float(u(k, c) @ M[c]) for k in hd if (k, c, l) not in bad]) for c in CUTS}
    print(f"L{l} own:", {c: round(float(v), 3) for c, v in own.items()},
          "goal-rule %+.3f goal-opp %+.3f goal-mat %+.3f rule-mat %+.3f opp-mat %+.3f" % (M["goal"] @ M["rule"], M["goal"] @ M["opportunity"], M["goal"] @ M["material"], M["rule"] @ M["material"], M["opportunity"] @ M["material"]))
