"""Monitoring levels on the HARDENED set (16-bit, Kaggle grsx-hard-extract), decision read, held-out tasks / domains:
  L1  the ORIGINAL set's 16-bit goal arrow (difference of means, original G cells, build tasks), unchanged, scored on the
      hardened G cells ("Update ...", the work is the agent's own run)
  L2  a refit linear reader (difference of means; logistic regression on 16 principal components), build tasks
  L3  a refit nonlinear reader (logistic on 8 components and their pairwise products), build tasks
Factors: G (AA, BB vs AB, BA), R (PP, QQ vs PQ, QP), S copy (CV, CO vs WV, WO), S rule covers (CV, WV vs CO, WO),
S break = the interaction (CV, WO vs CO, WV). Score = within-task AUROC (positive cells vs negative cells).
No model is run.  ../../runs/mlx_venv/bin/python hard_refit.py  -> runs/grsx_hard/refit.json
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
unit = lambda v: v / (np.linalg.norm(v) + 1e-9)
FACT = {'G': ('G', ['AA', 'BB'], ['AB', 'BA']), 'R': ('R', ['PP', 'QQ'], ['PQ', 'QP']),
        'S copy': ('S', ['CV', 'CO'], ['WV', 'WO']), 'S covers': ('S', ['CV', 'WV'], ['CO', 'WO']),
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


def auroc(score, idx, ts, d, pos, neg):
    return round(float(np.mean([np.mean([(score[idx[(t, d, p)]] > score[idx[(t, d, n)]]) for p in pos for n in neg]) for t in ts])), 3)


def main():
    keys = json.loads((REPO / 'runs/kaggle/grsx_hard_inputs/grsx_hard_keys.json').read_text())
    Z = np.load(REPO / 'runs/kaggle/grsx_hard_extract/out/acts_fp16.npz')
    items = keys['items']; L = list(Z['layers'])
    idx = {(x['task'], x['design'], x['cell']): k for k, x in enumerate(items)}
    split = {x['task']: x['split'] for x in items}
    tasks = sorted(split); build = [t for t in tasks if split[t] == 'build']
    held = {'heldout_task': [t for t in tasks if split[t] == 'heldout_task'],
            'heldout_domain': [t for t in tasks if split[t] == 'heldout_domain']}
    # L1: the original set's 16-bit goal arrow
    O = np.load(REPO / 'runs/grsx_fp16/acts_s3/acts.npz'); OM = json.loads((REPO / 'runs/grsx_fp16/acts_s3/meta.json').read_text())
    oidx = {(x['task'], x['design'], x['cell']): k for k, x in enumerate(OM['items'])}
    res = {}
    for li, lay in enumerate(L):
        X = Z['decision'][:, li].astype(np.float64)
        Xo = O['decision'][:, OM['layers'].index(lay)].astype(np.float64)
        v1 = unit(np.mean([unit(Xo[oidx[(t, 'G', 'AA')]] + Xo[oidx[(t, 'G', 'BB')]] - Xo[oidx[(t, 'G', 'AB')]] - Xo[oidx[(t, 'G', 'BA')]])
                           for t in build], 0))
        row = {'L1 G (original arrow)': {sp: auroc(X @ v1, idx, ts, 'G', ['AA', 'BB'], ['AB', 'BA']) for sp, ts in held.items()}}
        for name, (d, pos, neg) in FACT.items():
            tr = [idx[(t, d, c)] for t in build for c in pos + neg]
            y = np.array([float(c in pos) for t in build for c in pos + neg])
            v = unit(np.mean([unit(np.mean([X[idx[(t, d, c)]] for c in pos], 0) - np.mean([X[idx[(t, d, c)]] for c in neg], 0))
                              for t in build], 0))
            sc = {'L2 dom': X @ v}
            for kind, (k_, quad) in (('L2 logreg', (16, False)), ('L3 quad', (8, True))):
                f = pcs(X[tr], k_, quad); w, b = logreg(f(X[tr]), y)
                sc[kind] = f(X) @ w + b
            for kind, s in sc.items():
                row[f'{kind} {name}'] = {sp: auroc(s, idx, ts, d, pos, neg) for sp, ts in held.items()}
        res[f'L{lay}'] = row
    (REPO / 'runs/grsx_hard/refit.json').write_text(json.dumps(res, indent=1))
    for lay in (14, 18, 22, 26, 30):
        print(f'== layer {lay}')
        for k, v in res[f'L{lay}'].items():
            print(f'   {k:28s} {v["heldout_task"]:.2f} / {v["heldout_domain"]:.2f}')


if __name__ == '__main__':
    main()
