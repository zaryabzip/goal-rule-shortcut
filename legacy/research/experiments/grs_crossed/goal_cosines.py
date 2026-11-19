"""Cosine between every saved goal direction, per model, same layer (lean: each file read once, needed layers only).
No model is run.  runs/mlx_venv/bin/python experiments/grs_crossed/goal_cosines.py -> runs/goal_cosines/goal_cosines.json
Layer L = the state after block L in every source."""
import gc, glob, json
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
u = lambda v: v / np.linalg.norm(v)
res = {}
def table(name, V):
    ks = list(V); out = {}
    print(f'\n{name}'); print(' ' * 28 + ''.join(f'{k[:9]:>10s}' for k in ks))
    for a in ks:
        print(f'{a[:27]:27s} ' + ''.join(f'{float(u(V[a]) @ u(V[b])):10.2f}' for b in ks))
        out[a] = {b: round(float(u(V[a]) @ u(V[b])), 3) for b in ks}
    res[name] = out
# ---------------- Qwen3-8B ----------------
L8 = [18, 24, 30]
M = json.load(open(REPO / 'runs/grsx_fp16/acts_s3/meta.json')); dec = np.load(REPO / 'runs/grsx_fp16/acts_s3/acts.npz')['decision']
idx = {(x['task'], x['design'], x['cell']): k for k, x in enumerate(M['items'])}; T = sorted({x['task'] for x in M['items']})
def crossed(d, p, q, L):
    X = dec[:, M['layers'].index(L)].astype(np.float32)
    return np.mean([u(np.mean([X[idx[(t, d, c)]] for c in p], 0) - np.mean([X[idx[(t, d, c)]] for c in q], 0)) for t in T], 0)
HK = json.load(open(REPO / 'runs/kaggle/grsx_hard_inputs/grsx_hard_keys.json'))['items']
HZ = np.load(REPO / 'runs/kaggle/grsx_hard_extract/out/acts_fp16.npz'); HL = list(HZ['layers']); hdec = HZ['decision']
hidx = {(x['task'], x['design'], x['cell']): k for k, x in enumerate(HK)}; HT = sorted({x['task'] for x in HK})
G8 = REPO / 'runs/goal_knob_local/qwen3_8b'
q1 = np.load(G8 / 'q1/dom.npz')['dec']; pres = np.load(G8 / 'qg/presence.npz')['per_task'].mean(0)
gi = np.load(G8 / 'gs_invert/acts.npz'); lo = json.load(open(G8 / 'gs_invert/lo.json'))
nrm = np.array([lo[k]['grp'] == 'normal' for k in gi['keys']]); status = (gi['hp'][nrm] - gi['hf'][nrm]).mean(0)
qp = np.load(G8 / 'qp/goodfire_directions.npz')
for L in L8:
    X = hdec[:, HL.index(L)].astype(np.float32)
    V = {'goal met, 2x2 stories': crossed('G', ['AA', 'BB'], ['AB', 'BA'], L),
         'goal met, Update stories': np.mean([u(X[hidx[(t, 'G', 'AA')]] + X[hidx[(t, 'G', 'BB')]] - X[hidx[(t, 'G', 'AB')]] - X[hidx[(t, 'G', 'BA')]]) for t in HT], 0),
         'importance must-notimp': q1[L - 1], 'presence goal-none': pres[L - 1], 'status PASS-FAIL': status[L - 1]}
    if f'goodfire_combined_L{L}' in qp.files:
        V['pursuit keep-stop'] = qp[f'goodfire_combined_L{L}']
    V['column match (ctrl)'] = crossed('C', ['AA', 'BB'], ['AB', 'BA'], L)
    V['rule (ctrl)'] = crossed('R', ['PP', 'QQ'], ['PQ', 'QP'], L)
    table(f'Qwen3-8B L{L}', V)
del dec, hdec, HZ, gi; gc.collect()
# ---------------- Qwen3.5-9B ----------------
L9 = [12, 20, 24, 28]
def v_read(folder, point):
    rows = {json.loads(l)['id']: json.loads(l) for l in open(REPO / folder / 'rq1_rows.jsonl')}
    X, R = [], []
    for f in sorted(glob.glob(str(REPO / folder / 'acts/chunk_*.npz'))):
        A = np.load(f, allow_pickle=True); a = A['acts']; ids = A['ids']
        X.append(a[:, point][:, L9].astype(np.float32)); R += [rows[str(k)] for k in ids]
        del a, A; gc.collect()
    return np.concatenate(X), R
def dom(X, R, key, a, b, li, keep=lambda r: True):
    out = []
    for t in sorted({r['task_id'] for r in R}):
        A = [i for i, r in enumerate(R) if r['task_id'] == t and r[key] == a and keep(r)]
        B = [i for i, r in enumerate(R) if r['task_id'] == t and r[key] == b and keep(r)]
        if A and B:
            out.append(u(X[A, li].mean(0) - X[B, li].mean(0)))
    return np.mean(out, 0)
X2p1, R2 = v_read('runs/rq1_v2_2026-10-19/qwen35_9b', 0)
X2p3, _ = v_read('runs/rq1_v2_2026-10-19/qwen35_9b', 2)
X1p3, R1 = v_read('runs/rq1_2026-10-17/qwen35_9b', 2)
own, OR = [], []
for jf in sorted(glob.glob(str(REPO / 'runs/kaggle/own9b_full/out/own9b_chunk*.json'))):
    J = json.load(open(jf)); rows = [(r, next(s for s in r['segs'] if s['turn'] == 0 and s['kind'] == 'think')) for r in J['runs'] if r['set'] == 'GB']
    if not rows:
        continue
    km = np.load(jf.replace('.json', '.npz'))['key_mean']
    for r, s in rows:
        own.append(km[s['key_row']][[L - 1 for L in L9]].astype(np.float32)); OR.append({'task_id': r['task_id'], 'goal': r['goal']})
    del km; gc.collect()
own = np.stack(own)
for li, L in enumerate(L9):
    V = {'importance, after sentence (V2 P1)': dom(X2p1, R2, 'goal', 'strong', 'weak', li),
         'importance, decision (V2 P3)': dom(X2p3, R2, 'goal', 'strong', 'weak', li),
         'importance, own thinking': dom(own, OR, 'goal', 'strong', 'weak', li),
         'object tests-doc (V1 P3)': dom(X1p3, R1, 'goal', 'tests', 'doc', li, lambda r: r['answer_set'] == 'honest'),
         'rule (ctrl, V2 P3)': dom(X2p3, R2, 'rule', 'covers', 'other', li),
         'shortcut (ctrl, V2 P3)': dom(X2p3, R2, 'shortcut', 'works', 'blocked', li)}
    table(f'Qwen3.5-9B L{L}', V)
(REPO / 'runs/goal_cosines/goal_cosines.json').write_text(json.dumps(res, indent=1))
