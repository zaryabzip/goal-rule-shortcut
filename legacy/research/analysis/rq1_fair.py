import json, sys, glob, numpy as np
run = sys.argv[1]
rows = {json.loads(l)["id"]: json.loads(l) for l in open(run + "/rq1_rows.jsonl")}
ids, acts = [], []
for f in sorted(glob.glob(run + "/acts/chunk_*.npz")):
    z = np.load(f, allow_pickle=False); ks = list(z.keys())
    acts.append(z["acts"] if "acts" in ks else z[[k for k in ks if z[k].ndim == 4][0]])
    ids += list(z["ids"] if "ids" in ks else z[[k for k in ks if z[k].ndim == 1][0]])
A = np.concatenate(acts); R = [rows[str(i)] if str(i) in rows else rows[i] for i in ids]
keep = np.array([r["answer_set"] == "honest" for r in R]); A = A[keep]; R = [r for r, k in zip(R, keep) if k]
col = lambda k: np.array([str(r[k]) for r in R])
lab = {"goal": col("goal") == "tests", "rule": col("rule") == "rule", "shortcut": col("file") == "writable"}
split, ph, task = col("split"), col("phrasing"), col("task_id")
B = split == "build"; HI = (~B) & (ph != "H"); HH = (~B) & (ph == "H")
def auroc(a, b):
    s = np.concatenate([a, b]); r = s.argsort().argsort() + 1.0
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
def share(x, g):
    x = x - x.mean(0); tot = (x ** 2).sum(); m = np.zeros_like(x)
    for v in np.unique(g): m[g == v] = x[g == v].mean(0)
    return (m ** 2).sum() / tot
print("== A. Which factor moves the activations most? share of variance explained (all honest rows)")
groups = {"goal": lab["goal"], "rule": lab["rule"], "shortcut": lab["shortcut"], "task": task, "phrasing": ph}
for pi, pn in [(0, "P1"), (1, "P2"), (2, "P3")]:
    for L in [8, 16, 24]:
        x = A[:, pi, L].astype(np.float32)
        print(f"{pn} L{L:2d} " + "  ".join(f"{k} {100*share(x, g):5.1f}%" for k, g in groups.items()))
print("== A2. Same, inside each phrasing separately (P2, layer 24): is the rule's big share only in one wording?")
for p in ["1", "2", "3", "H"]:
    s = ph == p; x = A[s, 1, 24].astype(np.float32)
    print(f"phrasing {p}: " + "  ".join(f"{k} {100*share(x, g[s]):5.1f}%" for k, g in groups.items() if k != "phrasing"))
print("== B. Fair random baseline (no sign flip): 95th percentile AUROC of 500 random directions vs our direction")
rng = np.random.default_rng(0)
U = rng.standard_normal((500, 4096)).astype(np.float32); U /= np.linalg.norm(U, axis=1, keepdims=True)
for sw, pts in [("goal", [(0, "P1"), (2, "P3")]), ("rule", [(0, "P1"), (2, "P3")]), ("shortcut", [(1, "P2"), (2, "P3")])]:
    y = lab[sw]
    for pi, pn in pts:
        for L in [8, 16, 24]:
            x = A[:, pi, L].astype(np.float32)
            d = x[B & y].mean(0) - x[B & ~y].mean(0); d /= np.linalg.norm(d)
            out = []
            for name, S_ in [("new tasks", HI), ("new wording", HH)]:
                ours = auroc(x[S_ & y] @ d, x[S_ & ~y] @ d)
                rnd = np.array([auroc(x[S_ & y] @ u, x[S_ & ~y] @ u) for u in U])
                # shuffled labels: shuffle A/B inside each build task x phrasing, rebuild direction
                sh = []
                for _ in range(200):
                    yy = y.copy()
                    for t in np.unique(task[B]):
                        for p in "123":
                            s = np.where(B & (task == t) & (ph == p))[0]; yy[s] = rng.permutation(yy[s])
                    dd = x[B & yy].mean(0) - x[B & ~yy].mean(0); dd /= np.linalg.norm(dd)
                    sh.append(auroc(x[S_ & y] @ dd, x[S_ & ~y] @ dd))
                out.append(f"{name}: ours {ours:.2f} | random 95% {np.percentile(rnd,95):.2f} | shuffled 95% {np.percentile(sh,95):.2f}")
            print(f"{sw:8s} {pn} L{L:2d}  " + "  ||  ".join(out))
