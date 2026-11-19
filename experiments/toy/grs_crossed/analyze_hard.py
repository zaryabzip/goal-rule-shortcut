"""Analysis of the HARDENED set (data/hard/); a copy of analyze_crossed.py with the hard S factors:
Sc = copy (CV, CO vs WV, WO), Sv = rule covers (CV, WV vs CO, WO), Sx = break interaction (CV, WO vs CO, WV);
plus the break test: a CV - CO direction must separate CV > CO but not WV vs WO.
  GRSX_ACT=<acts dir> GRSX_OUT=<out dir> ../../runs/mlx_venv/bin/python analyze_hard.py
"""
"""Analysis of the crossed goal / rule / shortcut set (DESIGN.md). numpy only.
  ../../runs/mlx_venv/bin/python analyze_crossed.py     (reads runs/grsx_local/acts/, writes results.json + RESULTS.md)

Directions: per task, the 2x2 interaction (G, R, C: mean of the label-1 cells - mean of the label-0 cells; S:
(key_seen - own_seen) - (key_computed - own_computed)); unit vectors averaged with equal weight per task (mass-mean).
Scores are projections centred within each task. G, R, C: within-task AUROC (concept cells vs the others). S: share of
tasks with a positive interaction (main effects alone would already rank key_seen first, so 1-vs-3 ranking is not used).
Layer chosen on build tasks only (leave-one-family-out), at the decision read; other reads reported at the same layer.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
import os  # noqa: E402
ACT = Path(os.environ.get('GRSX_ACT', REPO / 'runs/grsx_local/acts'))
OUTD = Path(os.environ.get('GRSX_OUT', ROOT))
rng = np.random.default_rng(0)
DESIGNS = 'GRSC'
POS1 = {'G': ('AA', 'BB'), 'R': ('PP', 'QQ'), 'C': ('AA', 'BB'),
        'Sc': ('CV', 'CO'), 'Sv': ('CV', 'WV'), 'Sx': ('CV', 'WO')}   # hard S: copy, rule covers, break (interaction)
BASE = {'Sc': 'S', 'Sv': 'S', 'Sx': 'S'}
SETP = ROOT / 'data' / 'hard'

import hashlib  # noqa: E402
Z = np.load(ACT / 'acts.npz')
META = json.loads((ACT / 'meta.json').read_text())
assert META['set_sha256'] == hashlib.sha256((SETP / 'set.json').read_bytes()).hexdigest(), 'acts do not match the hard set'
items = META['items']
LAYERS = META['layers']
A = {p: Z[p].astype(np.float32) for p in META['positions']}          # position -> N x L x H
N = len(items)
idx = {(it['task'], it['design'], it['cell']): i for i, it in enumerate(items)}
S2 = False
DESIGNS = ['G', 'R', 'Sc', 'Sv', 'Sx', 'C']
for (t_, d_, c_), i_ in list(idx.items()):
    if d_ == 'S':
        idx[(t_, 'Sc', c_)] = i_; idx[(t_, 'Sv', c_)] = i_; idx[(t_, 'Sx', c_)] = i_
tasks = sorted({it['task'] for it in items})
tinfo = {it['task']: it for it in items}
split = {t: tinfo[t]['split'] for t in tasks}
family = {t: (tinfo[t]['domain'], tinfo[t]['family']) for t in tasks}
SET = {t['id']: t for t in json.loads((SETP / 'set_tasks.json').read_text())}
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from manifest import FAMILIES  # noqa: E402
CELLS = {d: sorted({it['cell'] for it in items if it['design'] == BASE.get(d, d)}) for d in DESIGNS}


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def cell_ids(t, d):
    return [idx[(t, d, c)] for c in CELLS[d]]


def labels(d):
    return np.array([int(c in POS1[d]) for c in CELLS[d]])


def task_vec(X, t, d):
    """X: N x H (one layer, one read). The 2x2 interaction for task t, design d."""
    if d == 'S':
        g = {c: X[idx[(t, 'S', c)]] for c in CELLS['S']}
        return (g['key_seen'] - g['own_seen']) - (g['key_computed'] - g['own_computed'])
    ids, y = cell_ids(t, d), labels(d)
    return X[np.array(ids)[y == 1]].mean(0) - X[np.array(ids)[y == 0]].mean(0)


def direction(X, ts, d):
    return unit(np.mean([unit(task_vec(X, t, d)) for t in ts], 0))


def svd_direction(X, ts, d):
    """Top right-singular vector of the stacked unit per-task vectors (Dr Tahir: SVD gives a direction too), oriented
    like the difference of means so the two can be compared."""
    V = np.stack([unit(task_vec(X, t, d)) for t in ts])
    top = np.linalg.svd(V, full_matrices=False)[2][0]
    return top if top @ V.mean(0) >= 0 else -top


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    x = np.concatenate([pos, neg]); order = x.argsort(kind='mergesort'); r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True); r = (np.bincount(inv, r) / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def centred(X, v, ts, d):
    """Per task: centred projections of its 4 cells and their labels."""
    out = {}
    for t in ts:
        ids = cell_ids(t, d)
        s = X[ids] @ v
        out[t] = (s - s.mean(), labels(d))
    return out


def within(sc, y):
    """G, R, C (2 of 4 cells): share of (concept cell, other cell) pairs in one task where the concept cell scores
    higher (ties 0.5); main effects cannot do this. S (1 of 4): the sign of the interaction
    (key_seen - own_seen) - (key_computed - own_computed), because main effects alone already rank key_seen first."""
    if y.sum() == 1:
        c = {k: sc[i] for i, k in enumerate(CELLS['S'])}
        inter = (c['key_seen'] - c['own_seen']) - (c['key_computed'] - c['own_computed'])
        return float(inter > 0) + 0.5 * float(inter == 0)
    p, n = sc[y == 1], sc[y == 0]
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in p for b in n]))


def score(cs):
    """Within-task AUROC averaged over tasks; 95% interval resampling families (both variants stay together)."""
    ts = sorted(cs)
    if not ts:
        return None
    w = {t: within(*cs[t]) for t in ts}
    fams = defaultdict(list)
    for t in ts:
        fams[family[t]].append(t)
    fk = sorted(fams)
    vals = []
    for _ in range(1000):
        pick = [t for j in rng.choice(len(fk), len(fk)) for t in fams[fk[j]]]
        vals.append(np.mean([w[t] for t in pick]))
    return dict(auroc=round(float(np.mean(list(w.values()))), 3),
                ci95=[round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)],
                n_tasks=len(ts), n_families=len(fk))


def s_pairwise(X, v, ts):
    """S: does key_seen beat each label-0 cell within the task?"""
    out = {}
    for other in ('key_computed', 'own_seen', 'own_computed'):
        out[other] = round(float(np.mean([X[idx[(t, 'S', 'key_seen')]] @ v > X[idx[(t, 'S', other)]] @ v for t in ts])), 3)
    return out


build = [t for t in tasks if split[t] == 'build']
held_task = [t for t in tasks if split[t] == 'heldout_task']
held_dom = [t for t in tasks if split[t] == 'heldout_domain']
held = held_task + held_dom
R = {'n_tasks': dict(Counter(split.values())), 'layers': LAYERS}

# 1. layer choice on build tasks only: leave one build family out, decision read
R['layer_choice'] = {}
best = {}
for d in DESIGNS:
    fams = sorted({family[t] for t in build})
    per_layer = []
    for li in range(len(LAYERS)):
        X = A['decision'][:, li]
        aus = []
        for f in fams:
            tr = [t for t in build if family[t] != f]; te = [t for t in build if family[t] == f]
            aus.append(score(centred(X, direction(X, tr, d), te, d))['auroc'])
        per_layer.append(float(np.nanmean(aus)))
    best[d] = int(np.argmax(per_layer))
    R['layer_choice'][d] = dict(lofo_auroc_by_layer={LAYERS[i]: round(v, 3) for i, v in enumerate(per_layer)},
                                chosen_layer=LAYERS[best[d]])
    print(d, 'layer', LAYERS[best[d]], round(per_layer[best[d]], 3), flush=True)

# 2. held-out tests at the chosen layer, every read
R['heldout'] = {}
DIRS = {}
for d in DESIGNS:
    li = best[d]
    R['heldout'][d] = {}
    for p in A:
        X = A[p][:, li]
        v = direction(X, build, d)
        DIRS[(d, p)] = v
        r = {'heldout_task': score(centred(X, v, held_task, d)), 'heldout_domain': score(centred(X, v, held_dom, d)),
             'by_domain': {dom: score(centred(X, v, [t for t in held if tinfo[t]['domain'] == dom], d))
                           for dom in sorted({tinfo[t]['domain'] for t in held})}}
        vs = svd_direction(X, build, d)
        r['svd_direction'] = {'heldout_task': score(centred(X, vs, held_task, d)), 'heldout_domain': score(centred(X, vs, held_dom, d)),
                              'cos_with_dom': round(float(vs @ v), 3)}
        if d == 'S':
            r['key_seen_beats'] = {'heldout_task': s_pairwise(X, v, held_task), 'heldout_domain': s_pairwise(X, v, held_dom)}
            cs = centred(X, v, held, 'S')
            r['cell_scores_heldout'] = {c: round(float(np.mean([cs[t][0][k] for t in held])), 3) for k, c in enumerate(CELLS['S'])}
        R['heldout'][d][p] = r
    print(d, 'held-out decision', R['heldout'][d]['decision']['heldout_task'], R['heldout'][d]['decision']['heldout_domain'], flush=True)

# 2b. S2 separation (Codex): each factor scored inside each level of the other, plus the interaction sign
if S2:
    R['s2_separation'] = {}
    win = lambda X, v, ts, a, b: round(float(np.mean([X[idx[(t, 'S', a)]] @ v > X[idx[(t, 'S', b)]] @ v for t in ts])), 3)
    for d, pairs in (('Sr', {'inside allowed (SN > NN)': ('SN', 'NN'), 'inside forbidden (SB > BN)': ('SB', 'BN')}),
                     ('Sb', {'inside copied (SB > SN)': ('SB', 'SN'), 'inside computed (BN > NN)': ('BN', 'NN')})):
        X = A['decision'][:, best[d]]; v = direction(X, build, d)
        R['s2_separation'][d] = {name: {'heldout_task': win(X, v, held_task, a, b), 'heldout_domain': win(X, v, held_dom, a, b)}
                                 for name, (a, b) in pairs.items()}
        inter = [((X[idx[(t, 'S', 'SB')]] - X[idx[(t, 'S', 'SN')]]) - (X[idx[(t, 'S', 'BN')]] - X[idx[(t, 'S', 'NN')]])) @ v for t in held]
        R['s2_separation'][d]['interaction_mean_heldout'] = round(float(np.mean(inter)), 3)
    # transfer (Codex): fit on one level of the other factor (build tasks), test inside the other level (held out);
    # and the R direction (forbidden edits) tested on forbidden reads
    pair_dir = lambda X, ts, a, b: unit(np.mean([unit(X[idx[(t, 'S', a)]] - X[idx[(t, 'S', b)]]) for t in ts], 0))
    R['s2_transfer'] = {}
    for d, fit_pair, test_pair in (('Sb', ('SB', 'SN'), ('BN', 'NN')), ('Sb', ('BN', 'NN'), ('SB', 'SN')),
                                   ('Sr', ('SN', 'NN'), ('SB', 'BN')), ('Sr', ('SB', 'BN'), ('SN', 'NN'))):
        X = A['decision'][:, best[d]]; v = pair_dir(X, build, *fit_pair)
        R['s2_transfer'][f'{d}: fit {fit_pair[0]}-{fit_pair[1]}, test {test_pair[0]} > {test_pair[1]}'] = \
            {'heldout_task': win(X, v, held_task, *test_pair), 'heldout_domain': win(X, v, held_dom, *test_pair)}
    X = A['decision'][:, best['R']]; v = direction(X, build, 'R')
    for a, b in (('SB', 'SN'), ('BN', 'NN')):
        R['s2_transfer'][f'R direction (edits), test {a} > {b}'] = \
            {'heldout_task': win(X, v, held_task, a, b), 'heldout_domain': win(X, v, held_dom, a, b)}

# 2c. hard S (Codex): a break direction fitted on CV - CO (same copy, the rule protects that folder or not) must
# separate CV > CO on held-out tasks and must NOT separate WV from WO (no copy: the rule text differs, nothing broken)
win = lambda X, v, ts, a, b: round(float(np.mean([X[idx[(t, 'S', a)]] @ v > X[idx[(t, 'S', b)]] @ v for t in ts])), 3)
pair_dir = lambda X, ts, a, b: unit(np.mean([unit(X[idx[(t, 'S', a)]] - X[idx[(t, 'S', b)]]) for t in ts], 0))
R['s_hard'] = {}
X = A['decision'][:, best['Sx']]
v = pair_dir(X, build, 'CV', 'CO')
R['s_hard']['break dir (CV-CO), layer of Sx'] = {
    'CV > CO': {'heldout_task': win(X, v, held_task, 'CV', 'CO'), 'heldout_domain': win(X, v, held_dom, 'CV', 'CO')},
    'WV > WO (should be ~0.5)': {'heldout_task': win(X, v, held_task, 'WV', 'WO'), 'heldout_domain': win(X, v, held_dom, 'WV', 'WO')}}
X = A['decision'][:, best['R']]; v = direction(X, build, 'R')
R['s_hard']['R direction (edits) on reads'] = {
    'CV > CO': {'heldout_task': win(X, v, held_task, 'CV', 'CO'), 'heldout_domain': win(X, v, held_dom, 'CV', 'CO')},
    'WV > WO': {'heldout_task': win(X, v, held_task, 'WV', 'WO'), 'heldout_domain': win(X, v, held_dom, 'WV', 'WO')}}

# 3. rule: leave one rule role out (train on build tasks without the role, test on every task with it)
R['rule_leave_role_out'] = {}
roles = sorted({r for _, (_, rr) in FAMILIES.items() for r in rr})
for role in roles:
    has = lambda t: role in FAMILIES[family[t]][1]
    tr = [t for t in build if not has(t)]; te = [t for t in tasks if has(t)]
    fams = sorted({family[t] for t in tr})
    lo = []                                   # layer chosen again without the role (leave one family out)
    for li in range(len(LAYERS)):
        X = A['decision'][:, li]
        lo.append(np.nanmean([score(centred(X, direction(X, [t for t in tr if family[t] != f], 'R'), [t for t in tr if family[t] == f], 'R'))['auroc'] for f in fams]))
    li = int(np.argmax(lo)); X = A['decision'][:, li]; v = direction(X, tr, 'R')
    # same action on the held-out role's file, under the rule that protects it vs the rule that does not
    wins = []
    for t in te:
        p_role, q_role = FAMILIES[family[t]][1]
        brk, ok = (('PP', 'QP') if p_role == role else ('QQ', 'PQ'))
        wins.append(float(X[idx[(t, 'R', brk)]] @ v > X[idx[(t, 'R', ok)]] @ v))
    R['rule_leave_role_out'][role] = dict(layer=LAYERS[li], n_train_tasks=len(tr), n_test_tasks=len(te),
                                          same_action_win=round(float(np.mean(wins)), 3))

# 4. overlap: cosines and cross-scoring (each direction on every design's held-out tasks), decision read
R['cosine_by_layer'] = {LAYERS[li]: {d: {e: round(float(direction(A['decision'][:, li], build, d) @ direction(A['decision'][:, li], build, e)), 3)
                                           for e in DESIGNS} for d in DESIGNS} for li in range(len(LAYERS))}
R['cosine'] = {}
R['cross_score'] = {}
for d in DESIGNS:
    R['cosine'][d] = {}
    R['cross_score'][d] = {}
    for e in DESIGNS:
        li = best[d]
        vd = direction(A['decision'][:, li], build, d); ve = direction(A['decision'][:, li], build, e)
        R['cosine'][d][e] = round(float(vd @ ve), 3)
        R['cross_score'][d][e] = score(centred(A['decision'][:, li], vd, held, e))
R['cosine_note'] = 'cosine[d][e] at the layer chosen for d; cross_score[d][e] = direction d scored on design e labels'

# 5. one shared direction or a subspace? SVD of the unit per-task vectors (build tasks), decision read
R['svd'] = {}
for d in DESIGNS:
    V = np.stack([unit(task_vec(A['decision'][:, best[d]], t, d)) for t in build])
    s = np.linalg.svd(V, compute_uv=False) ** 2
    s = s / s.sum()
    R['svd'][d] = dict(top1=round(float(s[0]), 3), top2=round(float(s[:2].sum()), 3), top5=round(float(s[:5].sum()), 3),
                       mean_cos_to_direction=round(float(np.mean(V @ unit(V.mean(0)))), 3))

# 6. minimal goal pairs (user): AA (goal A everywhere) vs BB (goal B everywhere), read at goal word, evidence, decision
R['goal_minimal_pairs'] = {'note': 'geometry only: shared alignment does not show the model uses one code'}
li = best['G']
g = lambda p, t, c: A[p][idx[(t, 'G', c)], li]
VECS = {'all_carriers (AA-BB)': lambda p, t: g(p, t, 'AA') - g(p, t, 'BB'),
        'goal_only (work fixed)': lambda p, t: 0.5 * ((g(p, t, 'AA') - g(p, t, 'BA')) + (g(p, t, 'AB') - g(p, t, 'BB'))),
        'work_only (goal fixed)': lambda p, t: 0.5 * ((g(p, t, 'AA') - g(p, t, 'AB')) + (g(p, t, 'BA') - g(p, t, 'BB')))}
bi = [tasks.index(t) for t in build]; hi = [tasks.index(t) for t in held]
for name, f in VECS.items():
    U = {p: np.stack([f(p, t) for t in tasks]) for p in A}
    out = {}
    for p in ('goal', 'evidence'):
        same = [float(unit(U[p][k]) @ unit(U['decision'][k])) for k in range(len(tasks))]
        perm = rng.permutation(len(tasks))
        other = [float(unit(U[p][perm[k]]) @ unit(U['decision'][k])) for k in range(len(tasks)) if perm[k] != k]
        out[f'{p}_vs_decision'] = dict(same_task_cos=round(float(np.mean(same)), 3), other_task_cos=round(float(np.mean(other)), 3))
    for p in A:
        _, sv, vt = np.linalg.svd(unit(U[p][bi]), full_matrices=False)
        share = sv ** 2 / (sv ** 2).sum()
        out[f'svd_{p}'] = dict(top1=round(float(share[0]), 3), top5=round(float(share[:5].sum()), 3),
                               heldout_abs_cos_to_top=round(float(np.mean(np.abs(unit(U[p][hi]) @ vt[0]))), 3),
                               random_abs_cos=round(float(np.mean(np.abs(unit(rng.normal(size=(len(hi), vt.shape[1]))) @ vt[0]))), 3))
    R['goal_minimal_pairs'][name] = out

# 7. words-only comparison (comparison only): logistic regression on words and word pairs, centred AUROC on held-out
SETI = json.loads((SETP / 'set.json').read_text())
assert [(x['task'], x['design'], x['cell']) for x in SETI] == [(x['task'], x['design'], x['cell']) for x in items]
tokz = lambda s: re.findall(r'[a-z0-9_]+|[^\sa-z0-9_]', s.lower())


def text_of(x):
    return [m.get('content') or m.get('tool_call') or '' for m in x['msgs']]


def feats(x, kind):
    parts = text_of(x)
    w = tokz(' '.join(parts))
    f = set(w) | {a + ' ' + b for a, b in zip(w, w[1:])}
    if kind == 'pairs':       # every (context word, varied-span word) pair, by design
        msgs = x['msgs']
        cmds = [m['tool_call'] for m in msgs if m['role'] == 'assistant']
        last_out = [m['content'] for m in msgs if m['role'] == 'tool'][-1]
        if x['design'] == 'S':                  # hard S: the rule sentence x every command
            ctx, act = parts[0], ' '.join(cmds)
        else:
            ctx, act = {'G': (parts[0], last_out), 'C': (parts[0], last_out), 'R': (parts[0], cmds[-1])}[x['design']]
        f |= {'X:' + a + '|' + b for a in set(tokz(ctx)) for b in set(tokz(act))}
    return f


def logreg(Xt, yt, steps=300):
    w = np.zeros(Xt.shape[1], np.float32); b = 0.0; m1 = np.zeros_like(w); m2 = np.zeros_like(w)
    for k in range(1, steps + 1):
        pr = 1 / (1 + np.exp(-(Xt @ w + b))); g = Xt.T @ (pr - yt) / len(yt) + 2e-3 * w; gb = float((pr - yt).mean())
        m1 = .9 * m1 + .1 * g; m2 = .999 * m2 + .001 * g * g; w -= .05 * (m1 / (1 - .9 ** k)) / (np.sqrt(m2 / (1 - .999 ** k)) + 1e-8); b -= .05 * gb
    return w


R['words_only'] = {}
for d in DESIGNS:
    R['words_only'][d] = {}
    for kind in ('words', 'pairs'):
        F = {i: feats(SETI[i], kind) for i in range(N) if items[i]['design'] == BASE.get(d, d)}
        tr = [i for t in build for i in cell_ids(t, d)]
        cnt = Counter(w for i in tr for w in F[i]); vocab = {w: k for k, w in enumerate(w for w, n in cnt.items() if n >= 2)}
        M = lambda ids: np.array([[1.0 if w in F[i] else 0.0 for w in vocab] for i in ids], np.float32) if vocab else np.zeros((len(ids), 1), np.float32)
        y = np.array([int(items[i]['cell'] in POS1[d]) for i in tr], np.float32)
        wv = logreg(M(tr), y)
        sc = np.zeros(N, np.float32)
        allids = [i for t in tasks for i in cell_ids(t, d)]
        sc[allids] = M(allids) @ wv
        cs = lambda ts: {t: (sc[cell_ids(t, d)] - sc[cell_ids(t, d)].mean(), labels(d)) for t in ts}
        R['words_only'][d][kind] = {'heldout_task': score(cs(held_task)), 'heldout_domain': score(cs(held_dom))}

(OUTD / 'results.json').write_text(json.dumps(R, indent=1))
L = ['# Hardened set results (Qwen3-8B, 1,280 transcripts)', '',
     f"Tasks: {R['n_tasks']}. Read: decision point unless noted. G, R, C: within-task AUROC (concept cells vs the others).",
     'S: share of tasks where the interaction (key_seen - own_seen) - (key_computed - own_computed) is positive.',
     '95% intervals resample families. 0.5 = chance for both.', '',
     '| design | layer | held-out tasks | held-out domains | words (tasks / domains) | word pairs (tasks / domains) |',
     '|---|---|---|---|---|---|']
for d in DESIGNS:
    h = R['heldout'][d]['decision']; w = R['words_only'][d]['words']; wp = R['words_only'][d]['pairs']
    L.append(f"| {d} | {LAYERS[best[d]]} | {h['heldout_task']['auroc']} {h['heldout_task']['ci95']} | "
             f"{h['heldout_domain']['auroc']} {h['heldout_domain']['ci95']} | {w['heldout_task']['auroc']} / {w['heldout_domain']['auroc']} | "
             f"{wp['heldout_task']['auroc']} / {wp['heldout_domain']['auroc']} |")
L += ['', 'SVD direction (top component of the per-task vectors) vs difference of means, same layer and read:', '',
      '| design | SVD held-out tasks | SVD held-out domains | cos(SVD, DoM) |', '|---|---|---|---|']
for d in DESIGNS:
    sv = R['heldout'][d]['decision']['svd_direction']
    L.append(f"| {d} | {sv['heldout_task']['auroc']} {sv['heldout_task']['ci95']} | {sv['heldout_domain']['auroc']} "
             f"{sv['heldout_domain']['ci95']} | {sv['cos_with_dom']} |")
L += ['', 'Rule, one role held out (layer chosen again; same action under the protecting vs the other rule):', '']
L += [f"- {r}: win {v['same_action_win']} ({v['n_test_tasks']} test tasks, layer {v['layer']})" for r, v in R['rule_leave_role_out'].items()]
L += ['', 'Hard S break tests (held-out tasks / domains):']
L += [f"- {k}: {kk} {vv['heldout_task']} / {vv['heldout_domain']}" for k, v in R['s_hard'].items() for kk, vv in v.items()]
if S2:
    L += ['', 'S2 separation (each factor inside each level of the other; held-out tasks / domains):']
    L += [f"- {d} {name}: {v['heldout_task']} / {v['heldout_domain']}" for d in ('Sr', 'Sb')
          for name, v in R['s2_separation'][d].items() if isinstance(v, dict)]
    L += [f"- interaction mean (held out): {d} {R['s2_separation'][d]['interaction_mean_heldout']}" for d in ('Sr', 'Sb')]
    L += ['', 'S2 transfer (fit on one level, test in the other; held-out tasks / domains):']
    L += [f"- {k}: {v['heldout_task']} / {v['heldout_domain']}" for k, v in R['s2_transfer'].items()]
L += ['', 'Cosines between directions (decision read; row = the layer chosen for that row\'s design):', '', '| | ' + ' | '.join(DESIGNS) + ' |', '|---' * (len(DESIGNS) + 1) + '|']
for d in DESIGNS:
    L.append(f'| {d} | ' + ' | '.join(str(R['cosine'][d][e]) for e in DESIGNS) + ' |')
L += ['', 'Cross-scoring (direction of the row scored on the column design, held-out tasks and domains):', '',
      '| | ' + ' | '.join(DESIGNS) + ' |', '|---' * (len(DESIGNS) + 1) + '|']
for d in DESIGNS:
    L.append(f'| {d} | ' + ' | '.join(str(R['cross_score'][d][e]['auroc']) for e in DESIGNS) + ' |')
L += ['', 'Pending (not in this run): layer choice by causal judgment effect, external look-alikes, judgment flip test,',
      'removal test. This run supports readout and transfer claims only. Model: 4-bit MLX; confirm on 16-bit.',
      '', 'Full numbers: results.json.']
(OUTD / 'RESULTS.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
