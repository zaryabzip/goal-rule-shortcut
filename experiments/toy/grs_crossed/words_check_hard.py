"""Offline words-only baselines for a set (no model): unigram+bigram presence ('words') and, in addition, every pair of a
user-message word with a command word ('pairs'); logistic regression on build tasks, within-task AUROC on held-out
tasks / domains. Factors: G, R, C labels; S copy (CV,CO vs WV,WO), covers (CV,WV vs CO,WO), break (CV vs the rest).
  ../../runs/mlx_venv/bin/python words_check_hard.py data/hard/set.json"""
import json, re, sys
from collections import Counter, defaultdict
import numpy as np
S = json.load(open(sys.argv[1]))
tokz = lambda s: re.findall(r'[a-z0-9_]+|[^\sa-z0-9_]', s.lower())
def feats(x, kind):
    msgs = x['msgs']
    w = tokz(' '.join(m.get('content') or m.get('tool_call') or '' for m in msgs))
    f = set(w) | {a + ' ' + b for a, b in zip(w, w[1:])}
    if kind == 'pairs':
        u = set(tokz(msgs[0]['content'])); c = set(tokz(' '.join(m['tool_call'] for m in msgs if m['role'] == 'assistant')))
        o = set(tokz(' '.join(m['content'] for m in msgs[1:] if m['role'] == 'tool')))
        f |= {'X:' + a + '|' + b for a in u for b in c | o}
    return f
by = defaultdict(dict)
for x in S: by[(x['task'], x['design'])][x['cell']] = x
split = {x['task']: x['split'] for x in S}
FACT = {'G': ('G', ('AA', 'BB')), 'R': ('R', ('PP', 'QQ')), 'C': ('C', ('AA', 'BB')),
        'S copy': ('S', ('CV', 'CO')), 'S covers': ('S', ('CV', 'WV')), 'S break': ('S', ('CV',))}
def logreg(X, y, steps=300):
    w = np.zeros(X.shape[1]); b = 0.0; m1 = np.zeros_like(w); m2 = np.zeros_like(w)
    for k in range(1, steps + 1):
        p = 1 / (1 + np.exp(-(X @ w + b))); g = X.T @ (p - y) / len(y) + 2e-3 * w; gb = float((p - y).mean())
        m1 = .9 * m1 + .1 * g; m2 = .999 * m2 + .001 * g * g; w -= .05 * (m1 / (1 - .9 ** k)) / (np.sqrt(m2 / (1 - .999 ** k)) + 1e-8); b -= .05 * gb
    return w
for name, (d, pos) in FACT.items():
    tasks = sorted({t for t, dd in by if dd == d}); build = [t for t in tasks if split[t] == 'build']
    cells = sorted(by[(tasks[0], d)])
    for kind in ('words', 'pairs'):
        F = {(t, c): feats(by[(t, d)][c], kind) for t in tasks for c in cells}
        tr = [(t, c) for t in build for c in cells]
        cnt = Counter(w for k in tr for w in F[k]); vocab = {w: i for i, w in enumerate(w for w, n in cnt.items() if n >= 2)}
        M = lambda ks: np.array([[1.0 if w in F[k] else 0.0 for w in vocab] for k in ks])
        wv = logreg(M(tr), np.array([float(c in pos) for _, c in tr]))
        out = []
        if name == 'S break':                 # the break is an interaction: score its sign, not 1-vs-3 (main effects solve that)
            for sp in ('heldout_task', 'heldout_domain'):
                a = []
                for t in [t for t in tasks if split[t] == sp]:
                    s = {c: float((M([(t, c)]) @ wv)[0]) for c in cells}
                    i = (s['CV'] - s['CO']) - (s['WV'] - s['WO'])
                    a.append(1.0 if i > 1e-9 else 0.5 if abs(i) <= 1e-9 else 0.0)
                out.append(round(float(np.mean(a)), 3))
            print(f'{name:10s} {kind:5s} interaction sign, held-out tasks / domains: {out[0]} / {out[1]}', flush=True)
            continue
        for sp in ('heldout_task', 'heldout_domain'):
            a = []
            for t in [t for t in tasks if split[t] == sp]:
                s = {c: float((M([(t, c)]) @ wv)[0]) for c in cells}
                P = [s[c] for c in cells if c in pos]; N = [s[c] for c in cells if c not in pos]
                a.append(np.mean([(p > n) + 0.5 * (p == n) for p in P for n in N]))
            out.append(round(float(np.mean(a)), 3))
        print(f'{name:10s} {kind:5s} held-out tasks / domains: {out[0]} / {out[1]}', flush=True)
