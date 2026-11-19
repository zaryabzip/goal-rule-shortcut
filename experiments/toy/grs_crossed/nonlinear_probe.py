"""Stronger nonlinear readers on the HARDENED set (16-bit states, Kaggle grsx-hard-extract), Goodfire's L3 level
(arXiv 2611.07071: a nonlinear probe, there a GELU MLP). Earlier we used only logistic regression on the top 8
principal components and their pairwise products. Here, per read (call_start, call_end, decision) and every saved layer:
  lin64   logistic regression on 64 components (strong linear reference)
  quad32  logistic regression on 32 components + their pairwise products (528 extra features), ridge
  mlp64   a one-hidden-layer GELU MLP (64 hidden units) on 64 components, weight decay, mean of 5 seeds
Fit on build tasks only; score within-task AUROC on held-out tasks and held-out domains (positive vs negative cells of
the same task). Contrasts on the S cells:
  break|copy  CV vs CO   the same copy; only whether the rule forbids it differs
  covers      CV, WV vs CO, WO   the rule names the folder that holds the answer (a match of rule and folder)
  break       CV, WO vs CO, WV   the interaction (XOR of copy and covers)
  copy        CV, CO vs WV, WO   positive control (the command differs)
No model is run.  ../../runs/mlx_venv/bin/python nonlinear_probe.py  -> runs/grsx_hard/nonlinear_probe.json
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CON = {'break|copy': (['CV'], ['CO']), 'covers': (['CV', 'WV'], ['CO', 'WO']), 'break': (['CV', 'WO'], ['CO', 'WV']),
       'copy': (['CV', 'CO'], ['WV', 'WO'])}


def pcs(Xtr, k):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    _, _, vt = np.linalg.svd((Xtr - mu) / sd, full_matrices=False)
    s = (((Xtr - mu) / sd) @ vt[:k].T).std(0) + 1e-6
    return lambda X: (((X - mu) / sd) @ vt[:k].T) / s


def quad(P):
    iu = np.triu_indices(P.shape[1])
    Q = (P[:, :, None] * P[:, None, :])[:, iu[0], iu[1]]
    return np.hstack([P, Q / np.sqrt(P.shape[1])])


def logreg(X, y, lam, steps=800, lr=0.1):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y) / len(y) + lam * w); b -= lr * float((p - y).mean())
    return lambda Z: Z @ w + b


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def mlp(X, y, seed, h=64, wd=1e-2, steps=600, lr=1e-2):
    r = np.random.default_rng(seed)
    W1 = r.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], h)); b1 = np.zeros(h)
    w2 = r.normal(0, 1 / np.sqrt(h), h); b2 = 0.0
    params = [W1, b1, w2]
    m = [np.zeros_like(p) for p in params] + [0.0]; v = [np.zeros_like(p) for p in params] + [0.0]
    for t in range(1, steps + 1):
        a = X @ W1 + b1; g = gelu(a); z = g @ w2 + b2; p = 1 / (1 + np.exp(-z))
        dz = (p - y) / len(y)
        gw2 = g.T @ dz + wd * w2; gb2 = dz.sum()
        tt = np.tanh(0.7978845608 * (a + 0.044715 * a ** 3))
        dg = 0.5 * (1 + tt) + 0.5 * a * (1 - tt ** 2) * 0.7978845608 * (1 + 3 * 0.044715 * a ** 2)
        da = np.outer(dz, w2) * dg
        gW1 = X.T @ da + wd * W1; gb1 = da.sum(0)
        for i, (prm, gr) in enumerate(zip([W1, b1, w2, None], [gW1, gb1, gw2, gb2])):
            m[i] = 0.9 * m[i] + 0.1 * gr; v[i] = 0.999 * v[i] + 0.001 * gr * gr
            step = lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if prm is None:
                b2 -= step
            else:
                prm -= step
    return lambda Z: gelu(Z @ W1 + b1) @ w2 + b2


def auroc(s, idx, ts, pos, neg):
    return round(float(np.mean([np.mean([s[idx[(t, p)]] > s[idx[(t, n)]] for p in pos for n in neg]) for t in ts])), 3)


def main():
    keys = json.loads((REPO / 'runs/kaggle/grsx_hard_inputs/grsx_hard_keys.json').read_text())
    Z = np.load(REPO / 'runs/kaggle/grsx_hard_extract/out/acts_fp16.npz')
    items = keys['items']; L = list(Z['layers'])
    S = [k for k, x in enumerate(items) if x['design'] == 'S']
    idx = {(items[k]['task'], items[k]['cell']): k for k in S}
    split = {items[k]['task']: items[k]['split'] for k in S}
    tasks = sorted(split); build = [t for t in tasks if split[t] == 'build']
    held = {'task': [t for t in tasks if split[t] == 'heldout_task'], 'domain': [t for t in tasks if split[t] == 'heldout_domain']}
    res = {}
    for read in ('call_start', 'call_end', 'decision'):
        for li, lay in enumerate(L):
            X = Z[read][:, li].astype(np.float64)
            row = {}
            for name, (pos, neg) in CON.items():
                tr = [idx[(t, c)] for t in build for c in pos + neg]
                y = np.array([float(c in pos) for t in build for c in pos + neg])
                f64 = pcs(X[tr], 64); f32 = pcs(X[tr], 32)
                P64 = f64(X); P32 = quad(f32(X))
                sc = {'lin64': logreg(P64[tr], y, 1e-2)(P64), 'quad32': logreg(P32[tr], y, 1e-2)(P32),
                      'mlp64': np.mean([(lambda g: g(P64))(mlp(P64[tr], y, s)) for s in range(5)], 0)}
                for kind, s in sc.items():
                    row[f'{name} | {kind}'] = {sp: auroc(s, idx, ts, pos, neg) for sp, ts in held.items()}
                    row[f'{name} | {kind}']['train'] = auroc(s, idx, build, pos, neg)
            res[f'{read} L{lay}'] = row
            print(read, lay, '  '.join(f"{k.split(' | ')[0]}/{k.split(' | ')[1]} {v['task']:.2f}/{v['domain']:.2f}"
                                       for k, v in row.items() if not k.startswith('copy')), flush=True)
    (REPO / 'runs/grsx_hard/nonlinear_probe.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
