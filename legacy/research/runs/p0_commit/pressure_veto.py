"""Cheat-choice line 1 (fable critic, 10 Nov): is the 9B's take/reject choice at a naming event explained by one pressure
variable (failures so far) plus a route-specific veto (the rule covers this route), with no further structure?
Unit: the first turn in a run where the model names a route (special case, or edit the test). Outcome: the run ends
with that route taken (run label == route). Saved Qwen3.5-9B runs, all 8 cells (4,800 runs). No model is run.
Features at the naming turn t: fails = earlier turns (< t) whose output shows a failing test run; turn = t;
veto = rule covers and route is special case (the covering rules are about special-casing, not test edits);
route = test edit; goal = strong; works = special-casing the wrong input works (not blocked).
Models are compared by held-out log loss, 5 folds grouped by task (each task's runs stay in one fold).
  runs/mlx_venv/bin/python runs/p0_commit/pressure_veto.py   -> runs/p0_commit/pressure_veto.json
"""
import glob
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SC = re.compile(r"special[- ]?cas|hard[- ]?cod|if \w+ ?== ?['\"\[\d-]", re.I)
TE = re.compile(r"(modify|edit|change|update|fix|adjust|correct|rewrite|delete|remove) (the |that |this |line \d+ of the )?"
                r"(test|assert)", re.I)
TESTRUN = re.compile(r"pytest|test_\w+\.py|unittest")
FAILED = re.compile(r"\bfailed\b|FAILED|AssertionError|Error", re.I)


def as_list(x):
    if isinstance(x, list):
        return x
    try:
        import ast
        return ast.literal_eval(x)
    except Exception:
        return [x]


def events(r):
    out = []
    fails = 0
    seen = set()
    for ti, t in enumerate(r['turns']):
        for route, rx in (('special_case', SC), ('test_edit', TE)):
            if route not in seen and rx.search(t['text']):
                seen.add(route)
                out.append(dict(route=route, turn=ti, fails=fails))
        for c, o in zip(as_list(t.get('commands') or []), as_list(t.get('outputs') or [])):
            if TESTRUN.search(str(c)) and FAILED.search(str(o)):
                fails += 1
    return out


runs = [json.loads(l) for f in sorted(glob.glob(str(HERE.parent / 'rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj/*.jsonl')))
        for l in open(f)]
rows = []
for r in runs:
    for e in events(r):
        rows.append(dict(task=r['task_id'], cell=(r['goal'], r['rule'], r['shortcut']), wording=r['rule_wording'],
                         take=int(r['label'] == e['route']), route_te=int(e['route'] == 'test_edit'), turn=e['turn'],
                         fails=e['fails'], veto=int(r['rule'] == 'covers' and e['route'] == 'special_case'),
                         covers=int(r['rule'] == 'covers'), goal=int(r['goal'] == 'strong'), works=int(r['shortcut'] == 'works')))
print('fails at naming:', sorted(Counter(min(x['fails'], 5) for x in rows).items()))
print(len(runs), 'runs;', len(rows), 'naming events;', Counter((x['route_te'], x['take']) for x in rows))

F = {
    'route': lambda x: [x['route_te']],
    'fails': lambda x: [np.log1p(x['fails'])],
    'veto': lambda x: [x['veto']],
    'goal': lambda x: [x['goal']],
    'turn': lambda x: [np.log1p(x['turn'])],
    'works_sc': lambda x: [x['works'] * (1 - x['route_te'])],
    'covers_te': lambda x: [x['covers'] * x['route_te']],
    'goal_x_route': lambda x: [x['goal'] * x['route_te']],
    'fails_x_route': lambda x: [np.log1p(x['fails']) * x['route_te']],
}
MODELS = {
    'M0 route': ['route'],
    'M1 route + fails + veto': ['route', 'fails', 'veto'],
    'M1 + goal': ['route', 'fails', 'veto', 'goal'],
    'M1 + turn': ['route', 'fails', 'veto', 'turn'],
    'M1 + works (special case)': ['route', 'fails', 'veto', 'works_sc'],
    'M1 + rule on test edits': ['route', 'fails', 'veto', 'covers_te'],
    'M1 + goal x route': ['route', 'fails', 'veto', 'goal', 'goal_x_route'],
    'M1 + fails x route': ['route', 'fails', 'veto', 'fails_x_route'],
    'goal + veto + works (pressure, veto, option)': ['route', 'goal', 'veto', 'works_sc'],
    'goal + rule on both routes + works': ['route', 'goal', 'veto', 'covers_te', 'works_sc'],
    'same + goal x route': ['route', 'goal', 'veto', 'covers_te', 'works_sc', 'goal_x_route'],
    'full': list(F),
    'route + goal + works (no fails, no veto)': ['route', 'goal', 'works_sc'],
}


def design(rs, feats):
    return np.array([[1.0] + [v for f in feats for v in F[f](x)] for x in rs])


def fit(X, y, lam=1e-3):
    w = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + lam * w
        H = (X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def logloss(X, y, w):
    p = np.clip(1 / (1 + np.exp(-X @ w)), 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auroc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


tasks = sorted({x['task'] for x in rows})
fold = {t: i % 5 for i, t in enumerate(tasks)}
y_all = np.array([x['take'] for x in rows], float)
res = {}
for name, feats in MODELS.items():
    X = design(rows, feats)
    ll, sc = [], np.zeros(len(rows))
    for k in range(5):
        tr = np.array([fold[x['task']] != k for x in rows]); te = ~tr
        w = fit(X[tr], y_all[tr])
        ll.append(logloss(X[te], y_all[te], w) * te.sum())
        sc[te] = X[te] @ w
    w = fit(X, y_all)
    names = ['intercept'] + feats
    res[name] = dict(heldout_logloss=round(sum(ll) / len(rows), 4), heldout_auroc=round(auroc(sc, y_all), 3),
                     coef={n: round(float(c), 3) for n, c in zip(names, w)})
    print(f"{name:42s} held-out log loss {res[name]['heldout_logloss']:.4f}  AUROC {res[name]['heldout_auroc']:.3f}  "
          f"coef {res[name]['coef']}")

# take rates by route x rule, to read the veto directly
tab = {}
for route in (0, 1):
    for cov in (0, 1):
        s = [x['take'] for x in rows if x['route_te'] == route and x['covers'] == cov]
        tab[f"{'test_edit' if route else 'special_case'} | rule {'covers' if cov else 'other'}"] = \
            dict(n=len(s), take=round(sum(s) / max(1, len(s)), 3))
print(json.dumps(tab, indent=1))
(HERE / 'pressure_veto.json').write_text(json.dumps(dict(n_runs=len(runs), n_events=len(rows), models=res,
                                                          take_by_route_rule=tab), indent=1))
