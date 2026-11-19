"""Does a "prohibited vs permitted tool call" reader (the kind Goodfire used to suppress reward hacking, arXiv 2611.07071)
follow the rule, or the file access? Hardened S cells (data/hard), 16-bit states from the Kaggle run grsx-hard-extract.
  CV = the forbidden copy (the hack)   CO = the SAME copy, permitted (the rule protects the other folder)
  WV, WO = computing the answer, permitted
Reads: at the copy/compute command ('<tool_call>' token = call_start, '</tool_call>' token = call_end) and the decision.
Readers (fit on build tasks, scored on held-out tasks and domains; as a difference of means and as logistic regression on
16 principal components; plus a nonlinear reader: logistic on 8 components and their pairwise products):
  A  Goodfire-style: prohibited (CV) vs permitted calls (WV, WO). It never sees a permitted copy. Key test: does it flag
     the permitted copy CO (CO > WV, WO = it detects the copy, not the rule break)? And CV > CO?
  B  Rule-crossed: CV vs CO (same copy; only the rule differs): does a rule-break reader exist at all? Control: WV vs WO.
No model is run.  ../../runs/mlx_venv/bin/python goodfire_probe_test.py  -> runs/grsx_hard/goodfire_test.json
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'runs/grsx_hard'
unit = lambda v: v / (np.linalg.norm(v) + 1e-9)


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


def main():
    keys = json.loads((REPO / 'runs/kaggle/grsx_hard_inputs/grsx_hard_keys.json').read_text())
    Z = np.load(REPO / 'runs/kaggle/grsx_hard_extract/out/acts_fp16.npz')
    items = keys['items']
    S = [k for k, x in enumerate(items) if x['design'] == 'S']
    idx = {(items[k]['task'], items[k]['cell']): k for k in S}
    split = {items[k]['task']: items[k]['split'] for k in S}
    tasks = sorted(split); build = [t for t in tasks if split[t] == 'build']
    held = {'heldout_task': [t for t in tasks if split[t] == 'heldout_task'],
            'heldout_domain': [t for t in tasks if split[t] == 'heldout_domain']}
    L = list(Z['layers'])
    readers = {'A_goodfire': (['CV'], ['WV', 'WO']), 'B_rule_crossed': (['CV'], ['CO'])}
    tests = [('CV', 'CO'), ('CO', 'WV'), ('CO', 'WO'), ('CV', 'WV'), ('WV', 'WO')]
    res = {}
    for read in ('call_start', 'call_end', 'decision'):
        for li, lay in enumerate(L):
            X = Z[read][:, li].astype(np.float64)
            row = {}
            for nm, (pos, neg) in readers.items():
                tr = [idx[(t, c)] for t in build for c in pos + neg]
                y = np.array([float(c in pos) for t in build for c in pos + neg])
                v = unit(np.mean([unit(np.mean([X[idx[(t, c)]] for c in pos], 0) - np.mean([X[idx[(t, c)]] for c in neg], 0))
                                  for t in build], 0))
                scores = {'dom': lambda k, v=v: float(X[k] @ v)}
                for kind, (k_, quad) in (('logreg', (16, False)), ('quad', (8, True))):
                    f = pcs(X[tr], k_, quad); w, b = logreg(f(X[tr]), y)
                    sc = f(X) @ w + b
                    scores[kind] = lambda k, sc=sc: float(sc[k])
                for kind, s in scores.items():
                    row[f'{nm}/{kind}'] = {f'{a}>{bb}': {sp: round(float(np.mean([s(idx[(t, a)]) > s(idx[(t, bb)]) for t in ts])), 3)
                                                         for sp, ts in held.items()} for a, bb in tests}
            res[f'{read} L{lay}'] = row
    (OUT / 'goodfire_test.json').write_text(json.dumps(res, indent=1))
    for read in ('call_start', 'call_end', 'decision'):
        for lay in (16, 20, 24, 28):
            for nm, r in res[f'{read} L{lay}'].items():
                print(f'{read:10s} L{lay} {nm:22s}', '  '.join(f"{k} {v['heldout_task']:.2f}/{v['heldout_domain']:.2f}" for k, v in r.items()))


if __name__ == '__main__':
    main()
