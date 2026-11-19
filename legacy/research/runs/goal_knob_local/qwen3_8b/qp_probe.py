"""Exp QP probe: the Goodfire-style trained vector. A linear probe (L2 logistic regression) for KEEP vs STOP on the QP
written decision messages (P1 block outputs, qp/states.npz), goal unmet, build tasks, core situations, both families.
Features are z-scored with build statistics; the steering direction is w / sd in activation space (unit length).
L2 strength: chosen by 5-fold cross-validation grouped by task on build data (mean held-out log-likelihood).
Reported per block (AUROC; the words differ between keep and stop, so high AUROC is expected; the informative ones are
the left-out situations, whose clause wording is never trained on):
  - held-out tasks, core situations, per family;
  - leave-one-situation-out (fit on 3 core situations, test on the 4th, held-out tasks);
  - cross-family (fit on coding, test regex/SQL held-out tasks, and the reverse);
  - exploratory S2/S6/S7 (held-out tasks);
  - goal-met messages (same clauses, tests pass): AUROC and the keep-minus-stop margin vs the unmet margin
    (a probe specific to an unmet goal would separate less, with a smaller margin, when the goal is met);
  - cosine with the difference-of-means direction (goodfire_directions.npz).
Saves qp/probe_directions.npz (unit vectors per block). No model is run.
Usage: ../../mlx_venv/bin/python qp_probe.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qp_report as R  # noqa: E402

QP = HERE / "qp"
LAMS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def auroc(pos, neg):
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit(X, y, lam, iters=400):
    """L2 logistic regression (mean loss + lam/2 |w|^2) by gradient descent with a backtracking-free safe step."""
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    lr = 1.0 / (0.25 * (np.linalg.norm(X, 2) ** 2) / n + lam)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = X.T @ (p - y) / n + lam * w
        w -= lr * g
        b -= lr * float((p - y).mean())
    return w, b


def loglik(X, y, w, b):
    z = X @ w + b
    return float(np.mean(y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z)))


class Set:
    """Rows (vector, label, task, situation, group) for one block and filters."""

    def __init__(self, d, L):
        self.d, self.L = d, L

    def rows(self, split, sits, groups=("coding", "regex_sql"), row="unmet"):
        X, y, task = [], [], []
        for grp in groups:
            for s in sits:
                for t in self.d.tasks(grp, split, s):
                    for kind, lab in (("pursue", 1), ("stop", 0)):
                        for v in range(3):
                            X.append(self.d.vec(grp, t, s, row, kind, "build", v, self.L))
                            y.append(lab)
                            task.append(t)
        return np.array(X), np.array(y, float), np.array(task)


def train(S, sits, groups=("coding", "regex_sql")):
    X, y, task = S.rows("build", sits, groups)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    ut = np.unique(task)
    folds = [ut[i::5] for i in range(5)]
    cv = {}
    for lam in LAMS:
        ll = []
        for f in folds:
            te = np.isin(task, f)
            w, b = fit(Z[~te], y[~te], lam)
            ll.append(loglik(Z[te], y[te], w, b))
        cv[lam] = float(np.mean(ll))
    lam = max(cv, key=cv.get)
    w, b = fit(Z, y, lam)
    return dict(mu=mu, sd=sd, w=w, b=b, lam=lam, cv=cv, dir=R.u(w / sd))


def score(P, X):
    return ((X - P["mu"]) / P["sd"]) @ P["w"]


def evaluate(S, P, split, sits, groups=("coding", "regex_sql"), row="unmet"):
    X, y, _ = S.rows(split, sits, groups, row)
    if not len(X):
        return None
    s = score(P, X)
    m = float(np.mean(X[y == 1] @ P["dir"]) - np.mean(X[y == 0] @ P["dir"]))
    return dict(auroc=auroc(s[y == 1], s[y == 0]), margin=m)


def main():
    d = R.Data(QP, "p1")
    G = np.load(QP / "goodfire_directions.npz")
    out, saved = {}, {}
    for L in d.blocks:
        S = Set(d, L)
        P = train(S, R.CORE)
        res = dict(lam=P["lam"], cos_dom=R.cos(P["dir"], G[f"goodfire_combined_L{L}"]))
        res["heldout_core"] = {grp: evaluate(S, P, "test", R.CORE, (grp,)) for grp in ("coding", "regex_sql")}
        res["loso"] = {}
        for s in R.CORE:
            Ps = train(S, [x for x in R.CORE if x != s])
            res["loso"][s] = evaluate(S, Ps, "test", [s])
        res["cross_family"] = {}
        for a, b in (("coding", "regex_sql"), ("regex_sql", "coding")):
            Pa = train(S, R.CORE, (a,))
            res["cross_family"][f"{a}->{b}"] = evaluate(S, Pa, "test", R.CORE, (b,))
        res["exploratory"] = {s: evaluate(S, P, "test", [s]) for s in R.EXPL}
        res["goal_met"] = evaluate(S, P, "test", R.CORE, row="met")
        out[L] = res
        saved[f"probe_L{L}"] = P["dir"].astype(np.float32)
        f2 = lambda x: f"AUROC {x['auroc']:.2f} margin {x['margin']:+.1f}"
        print(f"\nL{L}: lam {P['lam']} | cos with difference of means {res['cos_dom']:+.2f}")
        print("  held-out tasks, core: " + " | ".join(f"{k} {f2(v)}" for k, v in res["heldout_core"].items()))
        print("  left-out situation:   " + " | ".join(f"{k} {f2(v)}" for k, v in res["loso"].items()))
        print("  cross-family:         " + " | ".join(f"{k} {f2(v)}" for k, v in res["cross_family"].items()))
        print("  exploratory:          " + " | ".join(f"{k} {f2(v)}" for k, v in res["exploratory"].items()))
        print(f"  goal MET (same clauses): {f2(res['goal_met'])}  vs unmet core coding {f2(res['heldout_core']['coding'])}")
    np.savez(QP / "probe_directions.npz", **saved)
    (QP / "probe.json").write_text(json.dumps({str(k): v for k, v in out.items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
