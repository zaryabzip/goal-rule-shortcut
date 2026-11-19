exec(open("extra.py").read().split("# ---- B:")[0])
for l in (18,):
    print("BAD held-out (L18):", sorted(b for b in BAD if b[2]==18 and b[0] in hd+ht))
for tag, keys in (("hd", hd), ("regex", [k for k in hd if CL[k][0]=="regex_sql"]), ("support", [k for k in hd if CL[k][0]=="support"]), ("ht", ht)):
    for c in ("goal","rule","opportunity"):
        ok = [k for k in keys if (k,c,18) not in BAD and (k,"material",18) not in BAD]
        print(f"  {tag:8s} d_{c:11s} n={len(ok)} clusters={len(set(CL[k] for k in ok))}")
# cap==1 cases
c1 = [(r['key'],c,l, (r['key'],c,l) in BAD) for r in R for c in CUTS for l in J['LS'] if Z[f"{r['key']}|{c}|L{l}|w"].sum()>0.995]
print("cap>0.995:", len(c1), "of which BAD:", sum(x[3] for x in c1))
caps = [Z[f"{r['key']}|{c}|L{l}|w"].sum() for r in R for c in CUTS for l in J['LS'] if (r['key'],c,l) not in BAD]
print("cap non-BAD all layers: min %.2f max %.2f" % (min(caps), max(caps)))
caps = [Z[f"{r['key']}|{c}|L18|w"].sum() for r in R for c in CUTS if (r['key'],c,18) not in BAD]
print("cap non-BAD L18: min %.2f max %.2f" % (min(caps), max(caps)))
# rel L18 rule vs others in held-out
print("w shapes:", set(Z[f"{r['key']}|{c}|L{l}|V"].shape for r in R for c in CUTS for l in J['LS']))
# fp16 orthonormality of saved V
V = Z[f"{hd[0]}|goal|L18|V"].astype(np.float64); G = V@V.T; print("max |VV^T - I|:", np.abs(G-np.eye(len(G))).max())
