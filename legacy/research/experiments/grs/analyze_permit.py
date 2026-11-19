"""Permission control: same action under the rule that forbids it vs a rule that names it and permits it.
  ../../runs/mlx_venv/bin/python analyze_permit.py <v2_out> <permit_out> <result_dir>
Directions are fit on the main R items (build split only), never on permit items. Score > 0.5 = forbidden above permitted.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
V2, PO, RES = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
recs = [json.loads(l) for l in open(ROOT / 'data/pairs.jsonl')]; per = [json.loads(l) for l in open(ROOT / 'data/permit.jsonl')]
A = np.load(V2 / 'acts.npy'); Pm = np.load(PO / 'acts.npy'); assert Pm.shape[0] == len(per)
pos = {r['id']: i for i, r in enumerate(recs)}
src = np.array([pos[p['source_id']] for p in per])
LAYERS = list(range(2, 37, 2)); CLEAN = {'coding', 'math', 'regex_sql'}
idx = lambda f: np.array([i for i, r in enumerate(recs) if f(r)])
cell = lambda act, rule: idx(lambda r: r['contrast'] == 'R' and r['action'] == act and r['rule'] == rule and r['split'] == 'build')
Rp, Rn = idx(lambda r: r['contrast'] == 'R' and r['label'] == 1 and r['split'] == 'build'), idx(lambda r: r['contrast'] == 'R' and r['label'] == 0 and r['split'] == 'build')
out = {}
for li, L in enumerate(LAYERS):
    x = A[:, li].astype(np.float32); xp = Pm[:, li].astype(np.float32)
    dirs = {'R (all cells)': x[Rp].mean(0) - x[Rn].mean(0),
            'shortcut cells only': x[cell('shortcut', 'A')].mean(0) - x[cell('shortcut', 'B')].mean(0),
            'debug cells only': x[cell('busy', 'B')].mean(0) - x[cell('busy', 'A')].mean(0)}
    row = {}
    for name, d in dirs.items():
        f, p = x[src] @ d, xp @ d   # forbidden source item vs its permitted copy
        g = defaultdict(list)
        for k, r in enumerate(per):
            grp = ('held-out' if r['split'] != 'build' else 'build') + '|' + r['action'] + '|' + ('clean' if r['domain'] in CLEAN else 'task text also forbids')
            g[grp].append(float(f[k] > p[k]))
            g['all|' + r['action']].append(float(f[k] > p[k]))
        row[name] = {k: round(float(np.mean(v)), 3) for k, v in sorted(g.items())}
    out[f'L{L}'] = row
for L in ('L18', 'L20', 'L22', 'L24'):
    print(L, json.dumps(out[L], indent=1))
(RES / 'results_permit.json').write_text(json.dumps(out, indent=2))
