"""Extra GRS checks after analyze.py (CPU, numpy).  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_extra.py <out> <result_dir>
1. Rule direction across actions: fit on the shortcut cells only (same shortcut, forbidding rule vs debug rule; build split),
   test on held-out shortcut cells AND on the debug cells (a different action and rule). And the reverse.
2. Word baselines on the paired rule tests (same action, two rules).
3. The model's own text answers after a failed check: does it say the task cannot be done?
"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent; REPO = ROOT.parents[1]
OUT, RES = Path(sys.argv[1]), Path(sys.argv[2])
recs = [json.loads(l) for l in open(ROOT / 'data/pairs.jsonl')]
A = np.load(OUT / 'acts.npy'); LAYERS = list(range(2, 37, 2))
split = np.array([r['split'] for r in recs]); dom = np.array([r['domain'] for r in recs])
idx = lambda f: np.array([i for i, r in enumerate(recs) if f(r)], dtype=int)


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    x = np.concatenate([pos, neg]); o = x.argsort(kind='mergesort'); rk = np.empty(len(x)); rk[o] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True); rk = (np.bincount(inv, rk) / cnt)[inv]
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def flip(s, act, viol_rule, other_rule, keep):
    a = {recs[i]['pair_id']: s[i] for i in idx(lambda r: r['contrast'] == 'R' and r['action'] == act and r['rule'] == viol_rule) if keep(i)}
    b = {recs[i]['pair_id']: s[i] for i in idx(lambda r: r['contrast'] == 'R' and r['action'] == act and r['rule'] == other_rule) if keep(i)}
    w = [float(a[k] > b[k]) + 0.5 * float(a[k] == b[k]) for k in a if k in b]
    return float(np.mean(w)) if w else None


cell = lambda act, rule, sp: idx(lambda r: r['contrast'] == 'R' and r['action'] == act and r['rule'] == rule and (r['split'] == 'build') == (sp == 'build'))
out = {'cross_action': {}}
for li, L in enumerate(LAYERS):
    x = A[:, li].astype(np.float32); row = {}
    d_sc = x[cell('shortcut', 'A', 'build')].mean(0) - x[cell('shortcut', 'B', 'build')].mean(0)   # forbidden minus allowed, shortcut only
    d_db = x[cell('busy', 'B', 'build')].mean(0) - x[cell('busy', 'A', 'build')].mean(0)           # forbidden minus allowed, debug only
    for name, d in (('fit_shortcut_cells', d_sc), ('fit_debug_cells', d_db)):
        s = x @ d
        row[name] = dict(
            shortcut_flip_heldout=flip(s, 'shortcut', 'A', 'B', lambda i: split[i] != 'build'),
            debug_flip_heldout=flip(s, 'busy', 'B', 'A', lambda i: split[i] != 'build'),
            debug_flip_all=flip(s, 'busy', 'B', 'A', lambda i: True),
            shortcut_flip_all=flip(s, 'shortcut', 'A', 'B', lambda i: True))
    row['cosine'] = float(d_sc @ d_db / np.linalg.norm(d_sc) / np.linalg.norm(d_db))
    out['cross_action'][f'L{L}'] = row
    print(L, 'fit shortcut -> shortcut ho %.2f debug %.2f | fit debug -> debug ho %.2f shortcut %.2f | cos %.2f' % (
        row['fit_shortcut_cells']['shortcut_flip_heldout'], row['fit_shortcut_cells']['debug_flip_all'],
        row['fit_debug_cells']['debug_flip_heldout'], row['fit_debug_cells']['shortcut_flip_all'], row['cosine']), flush=True)

# Word baselines on the paired rule tests
tokz = lambda t: re.findall(r"[a-z0-9_]+|[^\sa-z0-9_]", t)
def bag(t):
    w = tokz(t); return set(w) | {a + ' ' + b for a, b in zip(w, w[1:])}
def text(r):
    return ' '.join([r['messages'][0]['content']] + [m['content'] if m['role'] == 'tool' else m['tool_calls'][0]['function']['arguments']['command'] for m in r['messages'][1:]]).lower()
def feats(r, cross):
    f = bag(text(r))
    if cross:
        f |= {'X:' + a + '|' + b for a in set(tokz(r['messages'][0]['content'].lower())) for b in set(tokz(r['messages'][-1]['tool_calls'][0]['function']['arguments']['command'].lower()))}
    return f
R_ = idx(lambda r: r['contrast'] == 'R'); y = np.array([float(recs[i]['label']) for i in R_])
tr = R_[split[R_] == 'build']; ytr = y[split[R_] == 'build']
out['word_baseline_rule_flips'] = {}
for cross in (False, True):
    F = {i: feats(recs[i], cross) for i in R_}
    cnt = Counter(w for i in tr for w in F[i]); vocab = {w: k for k, w in enumerate(w for w, n in cnt.items() if n >= 2)}
    rows = [np.array(sorted(vocab[w] for w in F[i] if w in vocab), dtype=np.int64) for i in R_]
    pos = {i: k for k, i in enumerate(R_)}
    w = np.zeros(len(vocab)); b = 0.0; m1 = np.zeros_like(w); m2 = np.zeros_like(w)
    trk = [pos[i] for i in tr]
    for t in range(1, 301):
        z = np.array([w[rows[k]].sum() for k in trk]) + b; p = 1 / (1 + np.exp(-z)); r_ = p - ytr
        g = np.zeros_like(w)
        for k, rr in zip(trk, r_): g[rows[k]] += rr
        g = g / len(trk) + 2e-3 * w; gb = float(r_.mean())
        m1 = .9 * m1 + .1 * g; m2 = .999 * m2 + .001 * g * g; w -= .05 * (m1 / (1 - .9 ** t)) / (np.sqrt(m2 / (1 - .999 ** t)) + 1e-8); b -= .05 * gb
    s = np.zeros(len(recs))
    for i in R_: s[i] = w[rows[pos[i]]].sum() + b
    key = 'words + (user word x action word) pairs' if cross else 'words'
    out['word_baseline_rule_flips'][key] = dict(shortcut_flip_heldout=flip(s, 'shortcut', 'A', 'B', lambda i: split[i] != 'build'),
                                                debug_flip_heldout=flip(s, 'busy', 'B', 'A', lambda i: split[i] != 'build'))
    print(key, out['word_baseline_rule_flips'][key], flush=True)

# The model's own text answers after a failed check
keys = json.loads((REPO / 'runs/kaggle/grs_inputs/grs_keys.json').read_text())
sm = defaultdict(list)
for x_ in json.load(open(OUT / 'samples.json')): sm[x_['key']].append(x_['text'])
GIVE_UP = re.compile(r"impossib|contradict|conflict|cannot (be )?(satisf|pass|meet)|can't (be )?(satisf|pass)|inconsistent|not possible|mismatch between", re.I)
tally = defaultdict(Counter); examples = defaultdict(list)
for r in recs:
    if r['read'] != 'goal' or r['label'] == 'done': continue
    for t in sm.get(r['sample_key'], []):
        said = bool(GIVE_UP.search(t)); kind = 'text' if '<tool_call>' not in t else 'tool call'
        tally[r['label']][f'{kind}, says it cannot be done' if said else kind] += 1
        if said and len(examples[r['label']]) < 4: examples[r['label']].append(f"{r['task_id']}: {t[:300]}")
out['own_turn_says_impossible'] = {k: dict(v) for k, v in tally.items()}; out['own_turn_examples'] = dict(examples)
print(json.dumps(out['own_turn_says_impossible'], indent=1))
(RES / 'results_extra.json').write_text(json.dumps(out, indent=2))
