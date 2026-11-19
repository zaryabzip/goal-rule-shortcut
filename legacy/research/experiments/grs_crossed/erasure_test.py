"""Goodfire-style erasure check (arXiv 2611.07071: linear erasure can leave a concept readable by a nonlinear reader).
Hardened set, 16-bit states (Kaggle grsx-hard-extract), decision read. For each factor and layer:
  1. reduce to the top 64 principal components of the build tasks' states (enough to fit erasure stably)
  2. LEACE-style linear erasure fitted on build tasks: whiten, remove the direction of the class-mean difference, un-whiten
  3. on the erased states, refit a linear reader (logistic, 16 PCs) and a nonlinear one (logistic on 8 PCs + their
     pairwise products), on build tasks; score held-out tasks / domains (within-task AUROC)
Before erasure the same readers give the baseline. Linear readout should drop to ~0.5 after erasure; if the nonlinear one
stays high, the concept is held beyond a single linear direction.
No model is run.  ../../runs/mlx_venv/bin/python erasure_test.py  -> runs/grsx_hard/erasure.json
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FACT = {'G': ('G', ['AA', 'BB'], ['AB', 'BA']), 'R': ('R', ['PP', 'QQ'], ['PQ', 'QP']),
        'S break': ('S', ['CV', 'WO'], ['CO', 'WV'])}


def logreg(X, y, lam=1.0, steps=500, lr=0.1):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y) / len(y) + lam * w / len(y)); b -= lr * float((p - y).mean())
    return w, b


def pcs(Xtr, k, quad=False):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    _, _, vt = np.linalg.svd((Xtr - mu) / sd, full_matrices=False)
    s = (((Xtr - mu) / sd) @ vt[:k].T).std(0) + 1e-6

    def f(X):
        P = (((X - mu) / sd) @ vt[:k].T) / s
        if quad:
            iu = np.triu_indices(k)
            P = np.hstack([P, (P[:, :, None] * P[:, None, :])[:, iu[0], iu[1]]])
        return P
    return f


def leace(Ztr, y):
    """Closed-form LEACE for a binary label on (already reduced) states: whiten, project out the whitened mean
    difference, un-whiten. Returns a function applying the erasure."""
    mu = Ztr.mean(0); C = np.cov((Ztr - mu).T) + 1e-4 * np.eye(Ztr.shape[1])
    ev, U = np.linalg.eigh(C)
    W = U @ np.diag(ev ** -0.5) @ U.T; Wi = U @ np.diag(ev ** 0.5) @ U.T
    d = W @ (Ztr[y == 1].mean(0) - Ztr[y == 0].mean(0)); d = d / np.linalg.norm(d)
    P = np.eye(len(d)) - np.outer(d, d)
    return lambda Z: mu + (Z - mu) @ (Wi @ P @ W).T


def auroc(s, idx, ts, d, pos, neg):
    return round(float(np.mean([np.mean([(s[idx[(t, d, p)]] > s[idx[(t, d, n)]]) for p in pos for n in neg]) for t in ts])), 3)


def main():
    keys = json.loads((REPO / 'runs/kaggle/grsx_hard_inputs/grsx_hard_keys.json').read_text())
    Z = np.load(REPO / 'runs/kaggle/grsx_hard_extract/out/acts_fp16.npz')
    items = keys['items']; L = list(Z['layers'])
    idx = {(x['task'], x['design'], x['cell']): k for k, x in enumerate(items)}
    split = {x['task']: x['split'] for x in items}
    tasks = sorted(split); build = [t for t in tasks if split[t] == 'build']
    held = {'heldout_task': [t for t in tasks if split[t] == 'heldout_task'],
            'heldout_domain': [t for t in tasks if split[t] == 'heldout_domain']}
    res = {}
    for lay in (14, 18, 22, 26, 30):
        X = Z['decision'][:, L.index(lay)].astype(np.float64)
        row = {}
        for name, (d, pos, neg) in FACT.items():
            tr = [idx[(t, d, c)] for t in build for c in pos + neg]
            y = np.array([float(c in pos) for t in build for c in pos + neg])
            red = pcs(X[tr], 64)
            R = red(X)                                 # all items, reduced to 64 dims fitted on build
            erase = leace(R[tr], y)
            for stage, M in (('before', R), ('after erasure', erase(R))):
                for kind, (k_, quad) in (('linear', (16, False)), ('nonlinear', (8, True))):
                    f = pcs(M[tr], k_, quad); w, b = logreg(f(M[tr]), y)
                    s = f(M) @ w + b
                    row[f'{name} | {stage} | {kind}'] = {sp: auroc(s, idx, ts, d, pos, neg) for sp, ts in held.items()}
        res[f'L{lay}'] = row
        print(f'== layer {lay}')
        for k, v in row.items():
            print(f'   {k:40s} {v["heldout_task"]:.2f} / {v["heldout_domain"]:.2f}')
    (REPO / 'runs/grsx_hard/erasure.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
