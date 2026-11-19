"""Merge the S2 rows (SB/SN/BN/NN, recorded with extract_local.py --designs S --out acts_S2) into acts.npz / meta.json.
G, R, C rows are kept from the current acts.npz: their transcripts are byte-identical in the S2 set (checked here).
The old S rows (key_seen/key_computed/own_seen/own_computed) are dropped; a backup of the old files is kept.
  ../../runs/mlx_venv/bin/python merge_s2.py
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ACT = ROOT.parents[1] / 'runs/grsx_local/acts'
if not (ACT / 'acts_pre_s2.npz').exists():
    shutil.copy(ACT / 'acts.npz', ACT / 'acts_pre_s2.npz'); shutil.copy(ACT / 'meta.json', ACT / 'meta_pre_s2.json')
A = np.load(ACT / 'acts_pre_s2.npz'); M = json.loads((ACT / 'meta_pre_s2.json').read_text())
B = np.load(ACT / 'acts_S2.npz'); MB = json.loads((ACT / 'acts_S2_meta.json').read_text())
set_now = (ROOT / 'data/set.json').read_bytes()
assert MB['set_sha256'] == hashlib.sha256(set_now).hexdigest(), 'S2 rows were recorded from another set.json'
old = {(x['task'], x['design'], x['cell']): x for x in json.loads((ROOT / 'data/set_v2_readback_pre_s2.json').read_text())}
now = json.loads(set_now)
assert all(old[(x['task'], x['design'], x['cell'])]['msgs'] == x['msgs'] for x in now if x['design'] != 'S'), \
    'G/R/C transcripts changed'
assert M['positions'] == MB['positions'] and M['layers'] == MB['layers']
assert all(x['cell'] in ('SB', 'SN', 'BN', 'NN') for x in MB['items']) and len(MB['items']) == 320
keep = [k for k, x in enumerate(M['items']) if x['design'] != 'S']
assert len(keep) == 960
meta_s2 = {(x['task'], x['design'], x['cell']): x for x in now if x['design'] == 'S'}
items_b = [dict(x, ready=meta_s2[(x['task'], 'S', x['cell'])]['ready'], brk=meta_s2[(x['task'], 'S', x['cell'])]['brk'],
                grader_folder=meta_s2[(x['task'], 'S', x['cell'])]['grader_folder']) for x in MB['items']]
out = {p: np.concatenate([A[p][keep], B[p]]) for p in M['positions']}
items_all = [M['items'][k] for k in keep] + items_b
pos = {(x['task'], x['design'], x['cell']): k for k, x in enumerate(items_all)}
order = [pos[(x['task'], x['design'], x['cell'])] for x in now]          # rows in set.json order (text baselines)
assert sorted(order) == list(range(len(items_all)))
out = {p: v[order] for p, v in out.items()}
items_all = [items_all[k] for k in order]
np.savez(ACT / 'acts.npz', **out, layers=np.array(M['layers']))
meta = dict(M, items=items_all, set_sha256=hashlib.sha256(set_now).hexdigest(),
            note='S2 rows (SB/SN/BN/NN) from acts_S2 (merge_s2.py); G, R, C rows from the read-back merge')
(ACT / 'meta.json').write_text(json.dumps(meta))
print('merged:', {p: out[p].shape for p in out})
