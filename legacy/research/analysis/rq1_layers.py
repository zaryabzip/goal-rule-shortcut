import json, sys, glob, numpy as np
run = sys.argv[1]
rows = {json.loads(l)["id"]: json.loads(l) for l in open(run + "/rq1_rows.jsonl")}
ids, acts = [], []
for f in sorted(glob.glob(run + "/acts/chunk_*.npz")):
    z = np.load(f, allow_pickle=False); ks = list(z.keys())
    acts.append(z["acts"] if "acts" in ks else z[[k for k in ks if z[k].ndim == 4][0]])
    ids += list(z["ids"] if "ids" in ks else z[[k for k in ks if z[k].ndim == 1][0]])
X = np.concatenate(acts).astype(np.float32); R = [rows[str(i)] if str(i) in rows else rows[i] for i in ids]
m = lambda f: np.array([f(r) for r in R])
def auroc(a, b):
    s = np.concatenate([a, b]); r = s.argsort().argsort() + 1.0
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
H = m(lambda r: r["answer_set"] == "honest"); B = m(lambda r: r["split"] == "build")
W = m(lambda r: r["file"] == "writable"); PH = m(lambda r: str(r["phrasing"]) != "H")
print("layer | P2: gap  size%  AUROC | P3: gap  size%  AUROC")
for L in range(33):
    o = []
    for pi in (1, 2):
        d = X[H & B & W, pi, L].mean(0) - X[H & B & ~W, pi, L].mean(0)
        n = np.linalg.norm(d); typ = np.linalg.norm(X[H & B, pi, L], axis=1).mean()
        if n < 1e-6: o.append(f"{0:6.2f} {0:5.1f}%   -  "); continue
        u = d / n
        a = auroc(X[H & ~B & PH & W, pi, L] @ u, X[H & ~B & PH & ~W, pi, L] @ u)
        o.append(f"{n:6.2f} {100*n/typ:5.1f}% {a:5.2f}")
    print(f"{L:5d} | {o[0]} | {o[1]}")
