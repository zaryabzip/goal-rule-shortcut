"""Offline words-only check of the S cells (no model): unigram+bigram presence, logistic regression on build tasks,
within-task AUROC on held-out tasks and domains, for Sr (SB,SN vs BN,NN), Sb (SB,BN vs SN,NN) and each inside pair.
  ../../runs/mlx_venv/bin/python words_check_s.py data/set.json"""
import json, re, sys
from collections import Counter
import numpy as np
S = [x for x in json.load(open(sys.argv[1])) if x['design'] == 'S']
tokz = lambda s: re.findall(r'[a-z0-9_]+|[^\sa-z0-9_]', s.lower())
def feats(x):
    w = tokz(' '.join(m.get('content') or m.get('tool_call') or '' for m in x['msgs']))
    return set(w) | {a + ' ' + b for a, b in zip(w, w[1:])}
by = {}
for x in S: by.setdefault(x['task'], {})[x['cell']] = x
split = {x['task']: x['split'] for x in S}
build = [t for t in by if split[t] == 'build']
def logreg(X, y, steps=300):
    w = np.zeros(X.shape[1]); b = 0.0; m1 = np.zeros_like(w); m2 = np.zeros_like(w)
    for k in range(1, steps + 1):
        p = 1 / (1 + np.exp(-(X @ w + b))); g = X.T @ (p - y) / len(y) + 2e-3 * w; gb = float((p - y).mean())
        m1 = .9 * m1 + .1 * g; m2 = .999 * m2 + .001 * g * g; w -= .05 * (m1 / (1 - .9 ** k)) / (np.sqrt(m2 / (1 - .999 ** k)) + 1e-8); b -= .05 * gb
    return w
F = {(t, c): feats(by[t][c]) for t in by for c in by[t]}
for name, pos, cells in (('Sr', ('SB', 'SN'), 'SB SN BN NN'), ('Sb', ('SB', 'BN'), 'SB SN BN NN'),
                         ('Sb inside copied', ('SB',), 'SB SN'), ('Sb inside computed', ('BN',), 'BN NN'),
                         ('Sr inside allowed', ('SN',), 'SN NN'), ('Sr inside forbidden', ('SB',), 'SB BN')):
    cells = cells.split()
    tr = [(t, c) for t in build for c in cells]
    cnt = Counter(w for k in tr for w in F[k]); vocab = {w: i for i, w in enumerate(w for w, n in cnt.items() if n >= 2)}
    M = lambda ks: np.array([[1.0 if w in F[k] else 0.0 for w in vocab] for k in ks])
    wv = logreg(M(tr), np.array([float(c in pos) for _, c in tr]))
    out = []
    for sp in ('heldout_task', 'heldout_domain'):
        a = []
        for t in [t for t in by if split[t] == sp]:
            s = {c: float((M([(t, c)]) @ wv)[0]) for c in cells}
            P = [s[c] for c in cells if c in pos]; N = [s[c] for c in cells if c not in pos]
            a.append(np.mean([(p > n) + 0.5 * (p == n) for p in P for n in N]))
        out.append(round(float(np.mean(a)), 3))
    print(f'{name:22s} words held-out tasks / domains: {out[0]} / {out[1]}')
