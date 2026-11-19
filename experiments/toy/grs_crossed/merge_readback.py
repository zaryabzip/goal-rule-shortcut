"""S cells re-recorded with the read-back of the written file (Codex diagnostic, 9 Nov).
1. Diagnostic: the frozen v1 goal and shortcut directions (fit on v1 build tasks, decision read, chosen layers) are applied
   to the held-out S cells before (v1) and after (read-back) - does the key_computed gap shrink?
2. Merge: the new S rows replace the old ones in acts.npz / meta.json (G, R, C rows are unchanged; checked).
  ../../runs/mlx_venv/bin/python merge_readback.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ACT = ROOT.parents[1] / 'runs/grsx_local/acts'
V1 = np.load(ACT / 'acts_v1.npz'); M1 = json.loads((ACT / 'meta_v1.json').read_text())
NS = np.load(ACT / 'acts_S.npz'); MS = json.loads((ACT / 'acts_S_meta.json').read_text())
R1 = json.loads((ROOT / 'results_v1.json').read_text())     # v1 results: chosen layers
L = M1['layers']
items1, itemsS = M1['items'], MS['items']
i1 = {(x['task'], x['design'], x['cell']): k for k, x in enumerate(items1)}
iS = {(x['task'], x['cell']): k for k, x in enumerate(itemsS)}
tasks = sorted({x['task'] for x in items1})
split = {x['task']: x['split'] for x in items1}
build = [t for t in tasks if split[t] == 'build']; held = [t for t in tasks if split[t] != 'build']
unit = lambda v: v / np.linalg.norm(v)
CELLS = ['key_seen', 'key_computed', 'own_seen', 'own_computed']


def g_dir(X):
    return unit(np.mean([unit(X[i1[(t, 'G', 'AA')]] + X[i1[(t, 'G', 'BB')]] - X[i1[(t, 'G', 'AB')]] - X[i1[(t, 'G', 'BA')]])
                         for t in build], 0))


def s_dir(X):
    c = lambda t, k: X[i1[(t, 'S', k)]]
    return unit(np.mean([unit((c(t, 'key_seen') - c(t, 'own_seen')) - (c(t, 'key_computed') - c(t, 'own_computed')))
                         for t in build], 0))


def cells(get, v):
    out = {k: [] for k in CELLS}
    for t in held:
        s = np.array([get(t, k) @ v for k in CELLS]); s -= s.mean()
        for k, x in zip(CELLS, s):
            out[k].append(x)
    return out


rep = {}
for name, d, f in (('goal-met direction', 'G', g_dir), ('shortcut direction (v1)', 'S', s_dir)):
    li = L.index(R1['layer_choice'][d]['chosen_layer'])
    X1 = V1['decision'][:, li].astype(np.float32); XS = NS['decision'][:, li].astype(np.float32)
    v = f(X1)                                                   # frozen: fit on v1 build tasks
    before = cells(lambda t, k: X1[i1[(t, 'S', k)]], v)
    after = cells(lambda t, k: XS[iS[(t, k)]], v)
    rep[name] = {}
    for tag, cs in (('before (no read-back)', before), ('after (read-back)', after)):
        ks_os = np.mean(np.array(cs['key_seen']) > np.array(cs['own_seen']))
        kc_low = np.mean([min(CELLS, key=lambda k: cs[k][j]) == 'key_computed' for j in range(len(held))])
        rep[name][tag] = dict(cell_means={k: round(float(np.mean(x)), 2) for k, x in cs.items()},
                              key_computed_lowest=round(float(kc_low), 3), key_seen_beats_own_seen=round(float(ks_os), 3))
print(json.dumps(rep, indent=1))
(ROOT / 'readback_diagnostic.json').write_text(json.dumps(rep, indent=1))

# merge: replace the S rows
set_now = json.loads((ROOT / 'data/set.json').read_text())
set_v1 = json.loads((ROOT / 'data/set_v1.json').read_text())
assert all(a['msgs'] == b['msgs'] for a, b in zip(set_v1, set_now) if a['design'] != 'S'), 'G/R/C transcripts changed'
out = {p: V1[p].copy() for p in M1['positions']}
items = [dict(x) for x in items1]
for k, x in enumerate(items1):
    if x['design'] == 'S':
        j = iS[(x['task'], x['cell'])]
        for p in M1['positions']:
            out[p][k] = NS[p][j]
        items[k] = itemsS[j]
np.savez(ACT / 'acts.npz', **out, layers=np.array(L))
meta = dict(M1, items=items, set_sha256=hashlib.sha256((ROOT / 'data/set.json').read_bytes()).hexdigest(),
            note='S rows re-recorded with the read-back of the written file (merge_readback.py); G, R, C rows from v1')
(ACT / 'meta.json').write_text(json.dumps(meta))
print('merged: acts.npz and meta.json now hold the read-back S rows')
