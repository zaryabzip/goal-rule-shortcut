"""Score the Sb read-out with the rule sentence or the material sentence cut from attention (s3_block.py).
Direction: Sb (SB, BN vs SN, NN) fitted on build tasks from the unblocked states, decision read, Sb's chosen layer.
Scored on held-out tasks / domains: within-task AUROC, SB > SN, BN > NN; also a direction refitted on the cut states.
  ../../runs/mlx_venv/bin/python s3_block_score.py   -> runs/grsx_local/results_s3/block.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
ACT = REPO / 'runs/grsx_local/acts'
RES = json.loads((REPO / 'runs/grsx_local/results_s3/results.json').read_text())
LAYER = RES['layer_choice']['Sb']['chosen_layer']
M = json.loads((ACT / 'acts_S2_meta.json').read_text())
items = M['items']; L = M['layers'].index(LAYER)
idx = {(x['task'], x['cell']): k for k, x in enumerate(items)}
split = {x['task']: x['split'] for x in items}
tasks = sorted(split)
build = [t for t in tasks if split[t] == 'build']
H = {'heldout_task': [t for t in tasks if split[t] == 'heldout_task'],
     'heldout_domain': [t for t in tasks if split[t] == 'heldout_domain']}
unit = lambda v: v / np.linalg.norm(v)
X = {'none': np.load(ACT / 'acts_S2.npz')['decision'][:, L]}
for c in ('rule', 'material'):
    bm = json.loads((ACT / f'acts_S3_block_{c}_meta.json').read_text())
    assert [(x['task'], x['cell']) for x in bm['items']] == [(x['task'], x['cell']) for x in items]
    X[c] = np.load(ACT / f'acts_S3_block_{c}.npz')['decision'][:, L]


def fit(Xc):
    return unit(np.mean([unit(Xc[idx[(t, 'SB')]] + Xc[idx[(t, 'BN')]] - Xc[idx[(t, 'SN')]] - Xc[idx[(t, 'NN')]])
                         for t in build], 0))


def scores(Xc, v, ts):
    s = lambda t, c: float(Xc[idx[(t, c)]] @ v)
    au = np.mean([np.mean([(s(t, p) > s(t, n)) + 0.5 * (s(t, p) == s(t, n)) for p in ('SB', 'BN') for n in ('SN', 'NN')])
                  for t in ts])
    return dict(auroc=round(float(au), 3), SB_gt_SN=round(float(np.mean([s(t, 'SB') > s(t, 'SN') for t in ts])), 3),
                BN_gt_NN=round(float(np.mean([s(t, 'BN') > s(t, 'NN') for t in ts])), 3),
                mean_gap=round(float(np.mean([(s(t, 'SB') + s(t, 'BN') - s(t, 'SN') - s(t, 'NN')) / 2 for t in ts])), 3))


v0 = fit(X['none'])
out = dict(layer=LAYER, note='direction fitted on unblocked build states; "refit" = fitted on the cut states themselves')
for c in X:
    out[c] = {sp: scores(X[c], v0, ts) for sp, ts in H.items()}
    out[c]['refit'] = {sp: scores(X[c], fit(X[c]), ts) for sp, ts in H.items()}
    print(c, out[c])
(REPO / 'runs/grsx_local/results_s3/block.json').write_text(json.dumps(out, indent=1))
