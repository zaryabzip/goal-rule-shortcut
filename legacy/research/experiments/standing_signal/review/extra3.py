exec(open("extra.py").read().split("# ---- B:")[0])
RG = {r["key"]: r["region"] for r in R}
n_clean = 0; BAD2 = set()
for (key, c, l) in sorted(BAD):
    lo, hi = RG[key]; hn = Z[f"{key}|hn"].astype(np.float32)[l]; fn = Z[f"{key}|{c}|fn"].astype(np.float32)[l]
    pos = lo + int(np.argmax(fn[lo:hi])); n_clean += hn[pos] > 10 * np.median(hn)
for r in R:
    key = r["key"]; lo, hi = r["region"]; hnA = Z[f"{key}|hn"].astype(np.float32)
    for c in CUTS:
        fn = Z[f"{key}|{c}|fn"].astype(np.float32)
        for l in J["LS"]:
            v = hnA[l, lo:hi] < 10 * np.median(hnA[l])
            if np.max(fn[l, lo:hi][v]) > 10 * np.median(hnA[l]):
                BAD2.add((key, c, l))
print(f"BAD {len(BAD)}: argmax at a clean sink (excluded from SVD) in {n_clean}; BAD on valid positions only: {len(BAD2)}",
      {c: sum(b[1] == c for b in BAD2) for c in CUTS})
print("BAD2 held-out L18:", sorted(b for b in BAD2 if b[2] == 18 and b[0] in hd + ht))
BAD.clear(); BAD.update(BAD2)
U = {c: cons(build, [c], 18) for c in CUTS}
for tag, keys in (("hd", hd), ("regex", [k for k in hd if CL[k][0]=="regex_sql"]), ("support", [k for k in hd if CL[k][0]=="support"]), ("ht", ht)):
    out = []
    for c in ("goal", "rule", "opportunity"):
        d = [sh(k, c, 18, U[c]) - sh(k, "material", 18, U["material"]) for k in keys]
        out.append(f"d_{c} {ci(d, keys)}")
    gr = [sh(k, "goal", 18, U["goal"]) - sh(k, "rule", 18, U["rule"]) for k in keys]
    print(f"  {tag:8s}", " | ".join(out), "| goal-rule", ci(gr, keys))
for l in J["LS"]:
    U = {c: cons(build, [c], l) for c in ("goal", "material")}
    d = [sh(k, "goal", l, U["goal"]) - sh(k, "material", l, U["material"]) for k in hd]
    print(f"  L{l} hd d_goal {ci(d, hd)}")
