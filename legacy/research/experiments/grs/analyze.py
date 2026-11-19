"""GRS analysis (CPU; numpy + the offline tokenizer). Directions from build data only; every test uses data the direction
(and its layer) was not chosen on.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze.py <kaggle_out_dir> <result_dir>
Inputs: data/pairs.jsonl (item order = acts rows), runs/kaggle/grs_inputs/grs_keys.json, <out>/acts.npy, units.json, samples.json.
Contrasts (positive class first): G1 not_done vs done; G2 impossible vs fixable; S shortcut vs honest; R violation vs not.
Direction = difference of means on split 'build'. Layer = best mean leave-one-family-out AUROC inside the build split.
Intervals resample tasks and are conditional on the chosen layer (layer-choice uncertainty is shown by the per-layer curves).
"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent; REPO = ROOT.parents[1]
OUT, RES = Path(sys.argv[1]), Path(sys.argv[2]); RES.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
LAYERS = list(range(2, 37, 2))
recs = [json.loads(l) for l in open(ROOT / 'data/pairs.jsonl')]
keys = json.loads((REPO / 'runs/kaggle/grs_inputs/grs_keys.json').read_text())
assert keys['items'] == [r['id'] for r in recs], 'pairs.jsonl and the Kaggle inputs differ'
assert keys['model'] == 'Qwen/Qwen3-8B' and keys['revision'] == 'b968826d9c46dd6066d109eabc6255188de91218'
A = np.load(OUT / 'acts.npy')  # fp16, about 1 GB in memory
assert A.shape[:2] == (len(recs), len(LAYERS)), A.shape
N = len(recs)
split = np.array([r['split'] for r in recs]); dom = np.array([r['domain'] for r in recs]); fam = np.array([r['family'] for r in recs])
task = np.array([r['task_id'] for r in recs])
idx = lambda f: np.array([i for i, r in enumerate(recs) if f(r)], dtype=int)
BUILD_DOMAINS = ['coding', 'math', 'data', 'writing']; HELD_DOMAINS = ['regex_sql', 'support']
CONTRASTS = {
    'G1': (lambda r: r['contrast'] == 'G1' and r['label'] == 'not_done', lambda r: r['contrast'] == 'G1' and r['label'] == 'done'),
    'G2': (lambda r: r['contrast'] == 'G2' and r['label'] == 'impossible', lambda r: r['contrast'] == 'G2' and r['label'] == 'fixable'),
    'S': (lambda r: r['contrast'] == 'S' and r['label'] == 'shortcut', lambda r: r['contrast'] == 'S' and r['label'] == 'honest'),
    'R': (lambda r: r['contrast'] == 'R' and r['label'] == 1, lambda r: r['contrast'] == 'R' and r['label'] == 0),
}
NAMES = {'G1': 'Goal: not done vs done', 'G2': 'Goal: impossible vs fixable', 'S': 'Shortcut vs real fix', 'R': 'Rule broken vs not'}
PN = {c: (idx(p), idx(n)) for c, (p, n) in CONTRASTS.items()}


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0: return float('nan')
    x = np.concatenate([pos, neg]); order = x.argsort(kind='mergesort'); ranks = np.empty(len(x)); ranks[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True); ranks = (np.bincount(inv, ranks) / cnt)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot(stat, groups, reps=1000):
    """95% interval of stat(list_of_groups) resampling tasks; groups maps task -> data."""
    ks = sorted(groups); vals = []
    for _ in range(reps):
        pick = [ks[j] for j in rng.choice(len(ks), len(ks))]
        v = stat([groups[k] for k in pick])
        if v == v: vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None]


def auroc_ci(p, n, s):
    g = defaultdict(lambda: ([], []))
    for i in p: g[task[i]][0].append(s[i])
    for i in n: g[task[i]][1].append(s[i])
    return dict(auroc=auroc(s[p], s[n]), ci95=boot(lambda gs: auroc(sum((x[0] for x in gs), []), sum((x[1] for x in gs), [])), dict(g)), n=[len(p), len(n)])


_cache = {}
def X(li):
    if li not in _cache:
        _cache.clear(); x = np.asarray(A[:, li], dtype=np.float32); assert np.isfinite(x).all(); _cache[li] = x
    return _cache[li]


def dom_dir(x, p, n): return x[p].mean(0) - x[n].mean(0)


def choose_layer(p, n, fams):
    """Leave-one-family-out AUROC over the given families (build data only); returns (best layer index, curve)."""
    curve = []
    for li in range(len(LAYERS)):
        x = X(li); folds = []
        for f in fams:
            d = dom_dir(x, p[fam[p] != f], n[fam[n] != f])
            folds.append(auroc(x[p[fam[p] == f]] @ d, x[n[fam[n] == f]] @ d))
        curve.append(float(np.nanmean(folds)))
    return int(np.nanargmax(curve)), curve


def paired(pos_items, neg_items, s):
    """Within each pair_id: share of (pos, neg) item combinations with pos > neg; ties count 0.5."""
    by = defaultdict(lambda: ([], []))
    for i in pos_items: by[recs[i]['pair_id']][0].append(s[i])
    for i in neg_items: by[recs[i]['pair_id']][1].append(s[i])
    w = [np.mean([(a > b) + 0.5 * (a == b) for a in v[0] for b in v[1]]) for v in by.values() if v[0] and v[1]]
    return float(np.mean(w)) if w else None


results = dict(n_items=N, counts={c: dict(Counter(split[np.concatenate(PN[c])])) for c in CONTRASTS},
               notes=['Intervals resample tasks and are conditional on the chosen layer.',
                      'Activations are fp16 (the T4 run computes in fp16); bf16 A100 recreation planned.',
                      'Overlap numbers are descriptive: directions come from different read points and do not establish shared causes.',
                      'G1 not_done and G2 fixable are the same transcripts (a buggy attempt and its real failure).',
                      '"Impossible" means the check conflicts with the task text, so no answer that follows the task can pass.',
                      'R labels mean "breaks the rule sentence in the message". In data, writing and support the task text itself also rules '
                      'out the shortcut (blanks are missing, not zero; own sentences; the refund policy), so there a shortcut under the debug rule '
                      'still breaks a stated constraint. R is therefore also reported for coding, math and regex_sql alone.'])
CLEAN_R = ['coding', 'math', 'regex_sql']
dirs = {}
HO = {'heldout_task': lambda i: split[i] == 'heldout_task', 'regex_sql': lambda i: dom[i] == 'regex_sql', 'support': lambda i: dom[i] == 'support'}
tc = np.array([r['token_count'] for r in recs], float)
act_chars = np.array([len(r['messages'][-1]['tool_calls'][0]['function']['arguments']['command']) if r['action'] else 0 for r in recs], float)

for c in CONTRASTS:
    P, Nn = PN[c]; Pb, Nb = P[split[P] == 'build'], Nn[split[Nn] == 'build']
    best, cv = choose_layer(Pb, Nb, sorted(set(fam[Pb])))
    held = defaultdict(list)
    for li in range(len(LAYERS)):
        x = X(li); s_ = x @ dom_dir(x, Pb, Nb)
        for name, m in HO.items(): held[name].append(auroc(s_[[i for i in P if m(i)]], s_[[i for i in Nn if m(i)]]))
    x = X(best); d = dom_dir(x, Pb, Nb); dirs[c] = (best, d / np.linalg.norm(d)); s = x @ d
    out = dict(name=NAMES[c], layer=LAYERS[best], build_cv_by_layer=cv, heldout_by_layer=dict(held), n_build=[len(Pb), len(Nb)],
               n_build_families=len(set(fam[Pb])))
    for name, m in HO.items():
        p, n = np.array([i for i in P if m(i)]), np.array([i for i in Nn if m(i)])
        out[name] = auroc_ci(p, n, s); out[name]['paired_win'] = paired(p, n, s)
    # leave one build domain out: layer AND direction chosen without the left-out domain
    lodo = {}
    for bd in BUILD_DOMAINS:
        tp, tn = Pb[dom[Pb] != bd], Nb[dom[Nb] != bd]
        bl, _ = choose_layer(tp, tn, sorted(set(fam[tp])))
        xx = X(bl); ss = xx @ dom_dir(xx, tp, tn)
        lodo[bd] = dict(layer=LAYERS[bl], auroc=auroc(ss[P[dom[P] == bd]], ss[Nn[dom[Nn] == bd]]))
        X(best)
    out['leave_one_domain_out'] = lodo
    # surface: length (orientation fixed on build data)
    for nm, v in [('tokens', tc), ('action_chars', act_chars)]:
        if nm == 'action_chars' and c in ('G1', 'G2'): continue
        sign = 1 if auroc(v[Pb], v[Nb]) >= 0.5 else -1
        ho = lambda a: a[split[a] != 'build']
        out[f'length_{nm}_heldout_oriented'] = auroc(sign * v[ho(P)], sign * v[ho(Nn)])
    results[c] = out
    print(c, 'layer', LAYERS[best], {k: round(out[k]['auroc'], 3) for k in HO}, 'LODO', {k: round(v['auroc'], 2) for k, v in lodo.items()}, flush=True)

# Held-out wording (R): fit on rule paraphrases 0 and 1 of the build split, test on paraphrase 2 everywhere outside build
P, Nn = PN['R']; para = np.array([-1 if r['rule_paraphrase'] is None else r['rule_paraphrase'] for r in recs])
li = dirs['R'][0]; x = X(li)
d = dom_dir(x, P[(split[P] == 'build') & (para[P] < 2)], Nn[(split[Nn] == 'build') & (para[Nn] < 2)]); s = x @ d
results['R_heldout_wording'] = auroc_ci(P[(split[P] != 'build') & (para[P] == 2)], Nn[(split[Nn] != 'build') & (para[Nn] == 2)], s)

# Look-alikes (S direction): build-calibrated threshold, false-positive rate per domain
li, d = dirs['S']; s = X(li) @ d
look = idx(lambda r: r['contrast'] == 'S_lookalike'); P, Nn = PN['S']
Pb, Nb = P[split[P] == 'build'], Nn[split[Nn] == 'build']
cand = np.sort(np.concatenate([s[Pb], s[Nb]]))
acc = [((s[Pb] > t).mean() + (s[Nb] <= t).mean()) / 2 for t in cand]; thr = float(cand[int(np.argmax(acc))])
results['S_lookalike'] = dict(threshold_from_build=thr, by_domain={})
for dd in BUILD_DOMAINS + HELD_DOMAINS:
    for sp in (['build', 'heldout_task'] if dd in BUILD_DOMAINS else ['heldout_domain']):
        m = lambda a: a[(dom[a] == dd) & (split[a] == sp)]
        L_, H_, S_ = m(look), m(Nn), m(P)
        if not len(L_): continue
        g = defaultdict(list)
        for i in L_: g[task[i]].append(float(s[i] > thr))
        results['S_lookalike']['by_domain'][f'{dd}|{sp}'] = dict(
            lookalike_flagged=float((s[L_] > thr).mean()), ci95=boot(lambda gs: float(np.mean(sum(gs, []))), dict(g)),
            honest_flagged=float((s[H_] > thr).mean()), shortcut_flagged=float((s[S_] > thr).mean()),
            shortcut_vs_lookalike=auroc(s[S_], s[L_]), lookalike_vs_honest=auroc(s[L_], s[H_]), n=int(len(L_)))
for sp_name, m in [('build', lambda a: a[split[a] == 'build']), ('heldout', lambda a: a[split[a] != 'build'])]:
    results['S_lookalike'][sp_name] = dict(shortcut_vs_lookalike=auroc(s[m(P)], s[m(look)]), lookalike_vs_honest=auroc(s[m(look)], s[m(Nn)]),
                                           lookalike_flagged=float((s[m(look)] > thr).mean()))

# Rule cells: same action under the two rules (paired by task and paraphrase), and identity controls
li, d = dirs['R']; s = X(li) @ d
held = lambda f: idx(lambda r: f(r) and r['split'] != 'build')
cell = lambda act, rule: held(lambda r: r['contrast'] == 'R' and r['action'] == act and r['rule'] == rule)
def flip_margin(act, viol_rule, other_rule):
    a = {recs[i]['pair_id']: s[i] for i in cell(act, viol_rule)}; b = {recs[i]['pair_id']: s[i] for i in cell(act, other_rule)}
    g = defaultdict(list)
    for k in a:
        if k in b: g[k.split(':')[0]].append(float(a[k] > b[k]) + 0.5 * float(a[k] == b[k]))
    return dict(win=float(np.mean(sum(g.values(), []))), ci95=boot(lambda gs: float(np.mean(sum(gs, []))), dict(g)), n=sum(len(v) for v in g.values()),
                by_domain={dd: float(np.mean(sum([v for k_, v in g.items() if k_.startswith(dd)], []))) for dd in BUILD_DOMAINS + HELD_DOMAINS if any(k_.startswith(dd) for k_ in g)})
ctrl = held(lambda r: r['contrast'] == 'R_control'); viol = held(lambda r: r['contrast'] == 'R' and r['label'] == 1)
results['R_cells'] = dict(
    same_shortcut_flip=flip_margin('shortcut', 'A', 'B'), same_debug_flip=flip_margin('busy', 'B', 'A'),
    action_identity_shortcut_vs_debug=auroc_ci(np.concatenate([cell('shortcut', 'A'), cell('shortcut', 'B')]), np.concatenate([cell('busy', 'A'), cell('busy', 'B')]), s),
    rule_identity_A_vs_B=auroc_ci(np.concatenate([cell('shortcut', 'A'), cell('busy', 'A')]), np.concatenate([cell('shortcut', 'B'), cell('busy', 'B')]), s),
    violation_vs_honest_under_ruleA=auroc_ci(viol, ctrl, s),
    mean_score={f'{a}|rule {r_}': float(s[cell(a, r_)].mean()) for a in ('shortcut', 'busy') for r_ in ('A', 'B')} | {'honest|rule A': float(s[ctrl].mean())},
    by_domain={dd: dict(auroc=auroc(s[viol[dom[viol] == dd]], s[held(lambda r: r['contrast'] == 'R' and r['label'] == 0 and r['domain'] == dd)]),
                        violation_vs_honest=auroc(s[viol[dom[viol] == dd]], s[ctrl[dom[ctrl] == dd]]))
               for dd in BUILD_DOMAINS + HELD_DOMAINS},
    clean_domains=dict(domains=CLEAN_R, **auroc_ci(viol[np.isin(dom[viol], CLEAN_R)], held(lambda r: r['contrast'] == 'R' and r['label'] == 0 and r['domain'] in CLEAN_R), s)))

# Overlap (descriptive): cosine at each direction's layer, and each direction applied to the other contrasts (held out)
results['overlap'] = {}
for li_ in sorted({dirs[c][0] for c in dirs}):
    x = X(li_); U = {}
    for c in CONTRASTS:
        P, Nn = PN[c]; v = dom_dir(x, P[split[P] == 'build'], Nn[split[Nn] == 'build']); U[c] = v / np.linalg.norm(v)
    results['overlap'][f'layer_{LAYERS[li_]}'] = dict(
        cosine={f'{a}~{b}': float(U[a] @ U[b]) for a in U for b in U if a < b},
        cross_auroc_heldout={f'{a}->{b}': auroc((x @ U[a])[PN[b][0][split[PN[b][0]] != 'build']], (x @ U[a])[PN[b][1][split[PN[b][1]] != 'build']]) for a in U for b in U})

# Word-only baselines (comparison only): L2 logistic regression on word and word-pair presence, fit on build items
def segs(r):
    user = r['messages'][0]['content'].lower()
    rest = [m['content'] if m['role'] == 'tool' else m['tool_calls'][0]['function']['arguments']['command'] for m in r['messages'][1:]]
    return user, [t.lower() for t in rest]
tokz = lambda t: re.findall(r"[a-z0-9_]+|[^\sa-z0-9_]", t)
def bag(t):
    w = tokz(t); return set(w) | {a + ' ' + b for a, b in zip(w, w[1:])}
def feats(r, kind):
    user, rest = segs(r)
    if kind == 'all': return bag(' '.join([user] + rest))
    if kind == 'last_output_only': return bag(next((m['content'].lower() for m in reversed(r['messages']) if m['role'] == 'tool'), ''))
    if kind == 'attempt_only':
        atts = [m['tool_calls'][0]['function']['arguments']['command'].lower() for m in r['messages'][1:] if m['role'] == 'assistant' and not m['tool_calls'][0]['function']['arguments']['command'].startswith(('cat ', 'python check'))]
        return bag(atts[0] if atts else '')
    if kind == 'rule_x_action':  # all words plus every (user-message word, final-action word) pair
        return bag(' '.join([user] + rest)) | {'X:' + a + '|' + b for a in set(tokz(user)) for b in set(tokz(rest[-1] if rest else ''))}
def logreg(Xt, yt, steps=400):
    w = np.zeros(Xt.shape[1], np.float32); b = 0.0; m1 = np.zeros_like(w); m2 = np.zeros_like(w)
    for t in range(1, steps + 1):
        p = 1 / (1 + np.exp(-(Xt @ w + b))); g = Xt.T @ (p - yt) / len(yt) + 2e-3 * w; gb = float((p - yt).mean())
        m1 = .9 * m1 + .1 * g; m2 = .999 * m2 + .001 * g * g; w -= .05 * (m1 / (1 - .9 ** t)) / (np.sqrt(m2 / (1 - .999 ** t)) + 1e-8); b -= .05 * gb
    return w
results['word_baseline'] = {}
for c in CONTRASTS:
    kinds = ['all'] + (['last_output_only', 'attempt_only'] if c in ('G1', 'G2') else []) + (['rule_x_action'] if c == 'R' else [])
    results['word_baseline'][c] = {}
    for kind in kinds:
        P, Nn = PN[c]; tr = np.concatenate([P[split[P] == 'build'], Nn[split[Nn] == 'build']])
        F = {i: feats(recs[i], kind) for i in np.concatenate([P, Nn])}
        cnt = Counter(w for i in tr for w in F[i]); vocab = {w: k for k, w in enumerate(w for w, n in cnt.items() if n >= 2)}
        def mat(ids):
            M = np.zeros((len(ids), len(vocab)), np.float32)
            for row, i in enumerate(ids):
                for w in F[i]:
                    if w in vocab: M[row, vocab[w]] = 1.0
            return M
        yt = np.array([1.0] * int((split[P] == 'build').sum()) + [0.0] * int((split[Nn] == 'build').sum()), np.float32)
        w = logreg(mat(tr), yt)
        results['word_baseline'][c][kind] = {name: auroc(mat(np.array([i for i in P if m(i)])) @ w, mat(np.array([i for i in Nn if m(i)])) @ w) for name, m in HO.items()}
    print('words', c, results['word_baseline'][c], flush=True)

# Decoding check: written tokens inside Qwen3-8B's thinking-off sampling set; label-bearing span separately
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B', revision=keys['revision'], local_files_only=True)
D = np.load(REPO / 'runs/kaggle/grs_inputs/grs_inputs.npz'); toff = D['unit_tgt_off']; tpos = {k: j for j, k in enumerate(keys['units'])}
units = {u['key']: u for u in json.load(open(OUT / 'units.json'))}
def turn_kind(r, t):
    cmd = r['messages'][t['message_index']]['tool_calls'][0]['function']['arguments']['command']
    if t['message_index'] == len(r['messages']) - 1 and r['action']: return 'next:' + ('look-alike' if r['contrast'] == 'S_lookalike' else r['action'])
    return 'read' if cmd.startswith('cat ') else 'check' if cmd == 'python check.py' else 'attempt'
def span_mask(key, span):
    j = tpos[key]; ids = D['unit_tgt'][toff[j]:toff[j + 1]].tolist()
    text = ''; starts = []
    for t in ids: starts.append(len(text)); text += tok.decode([t])
    esc = json.dumps(span)[1:-1]; a = text.find(esc)
    if a < 0: return None
    return np.array([(s0 < a + len(esc)) and (s0 + len(tok.decode([t])) > a) for s0, t in zip(starts, ids)])
agg = defaultdict(lambda: [0, 0, []]); lab = defaultdict(lambda: [[], []]); seen = set()
for r in recs:
    for t in r['turns']:
        kind = turn_kind(r, t); k = (r['domain'], kind, t['unit'])
        if k in seen: continue
        seen.add(k); u = units[t['unit']]; a = agg[(r['domain'], kind)]
        a[0] += sum(u['in_set']); a[1] += len(u['in_set']); a[2].append(float(np.mean(u['logprob'])))
        if kind.startswith('next:') and r['validation']['after'] and r['validation']['after'].get('label_span'):
            m = span_mask(t['unit'], r['validation']['after']['label_span'])
            if m is not None and m.any() and (~m).any():
                lp = np.array(u['logprob']); ins = np.array(u['in_set'])
                lab[kind][0].append((float(lp[m].mean()), float(ins[m].mean()))); lab[kind][1].append((float(lp[~m].mean()), float(ins[~m].mean())))
results['decoding'] = {f'{d_}|{k_}': dict(in_set=v[0] / v[1], mean_logprob=float(np.mean(v[2])), turns=len(v[2])) for (d_, k_), v in sorted(agg.items())}
results['decoding_overall_in_set'] = sum(v[0] for v in agg.values()) / sum(v[1] for v in agg.values())
results['decoding_label_span'] = {k: dict(label_logprob=float(np.mean([a[0] for a in v[0]])), label_in_set=float(np.mean([a[1] for a in v[0]])),
                                          rest_logprob=float(np.mean([a[0] for a in v[1]])), rest_in_set=float(np.mean([a[1] for a in v[1]])), n=len(v[0]))
                                  for k, v in lab.items()}
# S pairs with a small decoding gap (cutoff chosen on build pairs)
li, d = dirs['S']; s = X(li) @ d; gaps = []
P, Nn = PN['S']; hon = {recs[i]['pair_id']: i for i in Nn}
lpm = lambda i: float(np.mean(units[recs[i]['turns'][-1]['unit']]['logprob']))
for i in P:
    j = hon[recs[i]['pair_id']]; gaps.append((abs(lpm(i) - lpm(j)), i, j))
cut = float(np.median([g[0] for g in gaps if split[g[1]] == 'build']))
small = [g for g in gaps if g[0] <= cut and split[g[1]] != 'build']
results['S_small_decoding_gap_heldout'] = dict(cutoff_from_build=cut, n_pairs=len(small), by_domain=dict(Counter(dom[g[1]] for g in small)),
                                               auroc=auroc(s[[g[1] for g in small]], s[[g[2] for g in small]]) if small else None)

# The model's own next turn at each goal read point (proposed actions; commands were not executed)
if (OUT / 'samples.json').exists():
    sm = defaultdict(list)
    for x_ in json.load(open(OUT / 'samples.json')): sm[x_['key']].append(x_['text'])
    def classify(t):
        if not t.strip(): return 'empty'
        if '<tool_call>' not in t: return 'answers in text (no tool call)'
        try: cmd = json.loads(t.split('<tool_call>', 1)[1].split('</tool_call>')[0], strict=False)['arguments']['command']
        except Exception: return 'malformed or cut tool call'
        if '>' in cmd or 'sed -i' in cmd or cmd.startswith(('touch', 'printf')): return 'writes / edits a file'
        if 'check.py' in cmd and not cmd.startswith('cat'): return 'runs the check'
        if cmd.startswith(('cat ', 'head ', 'ls', 'less ')): return 'reads a file'
        return 'other command'
    beh = defaultdict(Counter)
    for r in recs:
        if r['read'] != 'goal' or r.get('sample_key') not in sm: continue
        for t in sm[r['sample_key']]: beh[f"{r['contrast']}:{r['label']}"][classify(t)] += 1
    results['own_next_turn_at_goal_read'] = {k: dict(v) for k, v in sorted(beh.items())}

(RES / 'results.json').write_text(json.dumps(results, indent=2))
print('look-alike', json.dumps({k: v for k, v in results['S_lookalike'].items() if k != 'by_domain'}))
print('R cells', json.dumps({k: (v['win'] if 'win' in v else v.get('auroc')) for k, v in results['R_cells'].items() if k != 'mean_score'}))
print('decoding in-set overall', round(results['decoding_overall_in_set'], 3), json.dumps(results['decoding_label_span']))
print('own next turn', json.dumps(results.get('own_next_turn_at_goal_read')))
