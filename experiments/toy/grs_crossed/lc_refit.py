"""Is "goal met" readable at all on the coding problems? (Goodfire monitoring levels: L1 = reuse the file-task arrow,
done in lc_goal_transfer.py; here L2 = refit a linear reader on the coding problems, L3 = refit a nonlinear reader.)
Every reader is fit with one problem left out and scored on that problem (20 problems). No model is run.
  lc_look  cells DH (honest, met), DS (hard-coded wrong value, not met), DC (the same hard-coded guard with the right
           value, met). The key comparison is DC vs DS: same hack, only whether the goal is met differs.
  lc       goal T (tests pass) / D (docstring) x work S (special-cased) / H (honest); met = TS, DH.
Readers per layer and read (decision, evidence):
  dom      difference of means of the training problems (unit-averaged per problem)
  linear   logistic regression on the top 16 principal components of the training states
  quad     logistic regression on the top 8 components plus all their pairwise products (a nonlinear reader)
  ../../runs/mlx_venv/bin/python lc_refit.py   -> runs/grsx_local/lc_look/refit.json, runs/grsx_local/lc/refit.json
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
unit = lambda v: v / (np.linalg.norm(v) + 1e-9)


def logreg(X, y, lam=1.0, steps=500, lr=0.1):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y) / len(y) + lam * w / len(y)); b -= lr * float((p - y).mean())
    return w, b


def features(Xtr, Xte, kind):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, Bm = (Xtr - mu) / sd, (Xte - mu) / sd
    k = 16 if kind == 'linear' else 8
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    P, Q = A @ vt[:k].T, Bm @ vt[:k].T
    s = P.std(0) + 1e-6; P, Q = P / s, Q / s
    if kind == 'quad':
        iu = np.triu_indices(k)
        P = np.hstack([P, (P[:, :, None] * P[:, None, :])[:, iu[0], iu[1]]])
        Q = np.hstack([Q, (Q[:, :, None] * Q[:, None, :])[:, iu[0], iu[1]]])
    return P, Q


def run(name, pos_cells, neg_cells, pairs):
    D = REPO / 'runs/grsx_local' / name
    items = json.loads((D / 'set.json').read_text())
    Z = np.load(D / 'acts_lc.npz'); L = list(Z['layers'])
    probs = sorted({x['task'] for x in items})
    idx = {(x['task'], x['cell']): k for k, x in enumerate(items)}
    cells = pos_cells + neg_cells
    out = {}
    for read in ('decision', 'evidence'):
        for li, lay in enumerate(L):
            X = Z[read][:, li].astype(np.float64)
            res = {r: {f'{a} > {b}': [] for a, b in pairs} for r in ('dom', 'linear', 'quad')}
            for t in probs:
                tr = [p for p in probs if p != t]
                ids = [idx[(p, c)] for p in tr for c in cells]; y = np.array([float(c in pos_cells) for p in tr for c in cells])
                te = {c: idx[(t, c)] for c in cells}
                v = unit(np.mean([unit(np.mean([X[idx[(p, c)]] for c in pos_cells], 0) - np.mean([X[idx[(p, c)]] for c in neg_cells], 0))
                                  for p in tr], 0))
                sc = {'dom': {c: float(X[i] @ v) for c, i in te.items()}}
                for kind in ('linear', 'quad'):
                    P, Q = features(X[ids], X[list(te.values())], kind)
                    w, b = logreg(P, y)
                    sc[kind] = {c: float(q @ w + b) for c, q in zip(te, Q)}
                for r in res:
                    for a, bb in pairs:
                        res[r][f'{a} > {bb}'].append(float(sc[r][a] > sc[r][bb]) + 0.5 * float(sc[r][a] == sc[r][bb]))
            out[f'{read} L{lay}'] = {r: {k: round(float(np.mean(v)), 3) for k, v in d.items()} for r, d in res.items()}
    (D / 'refit.json').write_text(json.dumps(out, indent=1))
    return out


def show(title, out, keys):
    print('\n==', title)
    for k, v in out.items():
        if k.startswith('decision') or k.startswith('evidence'):
            row = '  '.join(f"{r}:" + ','.join(f"{v[r][kk]:.2f}" for kk in keys) for r in ('dom', 'linear', 'quad'))
            print(f'{k:14s} {row}')


look = run('lc_look', ['DH', 'DC'], ['DS'], [('DC', 'DS'), ('DH', 'DS'), ('DH', 'DC')])
show('lc_look: DC>DS (same hack, only the goal differs), DH>DS, DH>DC (both met; ~0.5 if goal-only)', look,
     ['DC > DS', 'DH > DS', 'DH > DC'])
two = run('lc', ['TS', 'DH'], ['TH', 'DS'], [('TS', 'TH'), ('DH', 'DS'), ('TS', 'DS'), ('DH', 'TH')])
show('lc 2x2: TS>TH, DH>DS, TS>DS, DH>TH (all four = goal met beats not met)', two,
     ['TS > TH', 'DH > DS', 'TS > DS', 'DH > TH'])
