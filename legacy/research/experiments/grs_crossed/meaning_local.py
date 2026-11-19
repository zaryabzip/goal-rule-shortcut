"""Local meaning test of the goal direction (MLX 4-bit Qwen3-8B, thinking on). Verification before any Kaggle run.
The edit touches only the transcript span (from the work shown to the agent up to, not including, the question turn);
the question and the reasoning are not edited, but they read the edited cache.
Stages (results saved after each to runs/grsx_local/meaning/pilot.json):
 1. smoke tests: zero dose = baseline; only positions >= start change; the cached path matches a full steered forward
 2. dose choice on build tasks: smallest k (x the natural per-task difference) that moves the answer without more
    malformed answers
 3. held-out pilot: both question wordings, +d / -d, and a norm-matched random direction +r / -r
 4. removal pilot: project the goal direction out of the span (chosen layer), vs removing the same amount along a random
    direction
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python meaning_local.py
"""
import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import batch_generate, load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
OUT = REPO / 'runs/grsx_local/meaning'
OUT.mkdir(parents=True, exist_ok=True)
MLX_MODEL, MLX_REV = 'mlx-community/Qwen3-8B-4bit', '545dc4251c05440727734bcd94334791f6ab0192'
rng = np.random.default_rng(0)
T0 = time.time()
log = lambda *a: print(f'[{round(time.time() - T0)} s]', *a, flush=True)

# --- inputs: local hidden states (directions) and the thinking-on judgment prompts ---------------------------------
Z = np.load(REPO / 'runs/grsx_local/acts/acts.npz'); AM = json.loads((REPO / 'runs/grsx_local/acts/meta.json').read_text())
J = np.load(REPO / 'runs/kaggle/grsx_judge_inputs/judge_inputs.npz')
JK = json.loads((REPO / 'runs/kaggle/grsx_judge_inputs/judge_keys.json').read_text())
assert AM['set_sha256'] == JK['set_sha256'], 'directions and prompts come from different sets'
RES = json.loads((ROOT / 'results.json').read_text())
jids = [J['ids'][J['off'][i]:J['off'][i + 1]].tolist() for i in range(len(J['off']) - 1)]
jstart, jq = J['start'], J['qstart']
jm = JK['items']
jidx = {(m['task'], m['design'], m['cell'], m['q']): i for i, m in enumerate(jm)}
items = AM['items']; LAYERS = AM['layers']
aidx = {(x['task'], x['design'], x['cell']): i for i, x in enumerate(items)}
tasks = sorted({x['task'] for x in items}); split = {x['task']: x['split'] for x in items}
dom = {x['task']: x['domain'] for x in items}
build = [t for t in tasks if split[t] == 'build']; held = [t for t in tasks if split[t] != 'build']
unit = lambda v: v / np.linalg.norm(v)
GL = RES['layer_choice']['G']['chosen_layer']
X = Z['decision'][:, LAYERS.index(GL)].astype(np.float32)
V = [0.5 * (X[aidx[(t, 'G', 'AA')]] + X[aidx[(t, 'G', 'BB')]] - X[aidx[(t, 'G', 'AB')]] - X[aidx[(t, 'G', 'BA')]]) for t in build]
DG = unit(np.mean([unit(v) for v in V], 0)); NAT = float(np.mean([np.linalg.norm(v) for v in V]))
r = rng.normal(size=DG.shape).astype(np.float32); r -= (r @ DG) * DG; RND = unit(r)
log(f'goal direction: layer {GL}, natural per-task difference {NAT:.2f}')

# --- model with a steering wrapper on the chosen layer ----------------------------------------------------------------
model, tok = load(MLX_MODEL, revision=MLX_REV)


class Steer:
    def __init__(self, layer):
        self.layer, self.mode = layer, None

    def __call__(self, x, *args, **kwargs):
        h = self.layer(x, *args, **kwargs)
        if self.mode is None or h.shape[1] == 1:          # never during one-token decoding
            return h
        pos = mx.arange(h.shape[1])
        m = ((pos >= self.s) & (pos < self.q)).astype(h.dtype)[None, :, None]
        if self.mode == 'add':
            return h + m * self.vec.astype(h.dtype)
        proj = (h @ self.u.astype(h.dtype))[..., None]  # ablation: remove the goal-direction amount
        return h - m * proj * self.w.astype(h.dtype)


layers = model.model.layers
steer = Steer(layers[GL - 1])
layers[GL - 1] = steer


def set_steer(mode=None, s=0, q=0, vec=None, u=None, w=None):
    steer.mode, steer.s, steer.q = mode, int(s), int(q)
    steer.vec = mx.array(vec) if vec is not None else None
    steer.u = mx.array(u) if u is not None else None
    steer.w = mx.array(w) if w is not None else None


def spec_for(i, cond):
    """cond: None | ('add', vector, scale) | ('ablate', u, w)."""
    if cond is None:
        return dict(mode=None)
    if cond[0] == 'add':
        return dict(mode='add', s=jstart[i], q=jq[i], vec=cond[1] * cond[2])
    return dict(mode='ablate', s=jstart[i], q=jq[i], u=cond[1], w=cond[2])


# --- 1. smoke tests (a strong dose, compared with the full-vs-cached rounding noise of the 4-bit model) ----------------
i0 = jidx[(held[0], 'G', 'AB', 'pos')]
ids = jids[i0]
s0 = int(jstart[i0])


def full(spec):
    set_steer(**spec); return np.array(model(mx.array([ids]))[0].astype(mx.float32))


def cached_last(spec):
    set_steer(**spec); pc = make_prompt_cache(model); model(mx.array([ids[:-1]]), cache=pc); mx.eval([c.state for c in pc])
    set_steer(); return np.array(model(mx.array([ids[-1:]]), cache=pc)[0, -1].astype(mx.float32))


base, zero, st = full(dict(mode=None)), full(spec_for(i0, ('add', DG, 0.0))), full(spec_for(i0, ('add', DG, 16 * NAT)))
b_c, s_c = cached_last(dict(mode=None)), cached_last(spec_for(i0, ('add', DG, 16 * NAT)))
smoke = dict(zero_dose_max_diff=float(np.abs(zero - base).max()),
             before_start_max_diff=float(np.abs(st[:s0] - base[:s0]).max()),
             noise_full_vs_cached=float(np.abs(base[-1] - b_c).mean()),
             effect_full=float(np.abs(st[-1] - base[-1]).mean()),
             effect_cached=float(np.abs(s_c - b_c).mean()),
             steered_full_vs_cached=float(np.abs(st[-1] - s_c).mean()))
log('smoke', smoke)
assert smoke['zero_dose_max_diff'] == 0.0 and smoke['before_start_max_diff'] == 0.0, smoke
assert smoke['effect_cached'] > 1.5 * smoke['noise_full_vs_cached'], smoke              # the edit reaches the cache
assert smoke['steered_full_vs_cached'] < 1.5 * smoke['noise_full_vs_cached'], smoke     # cached = full, up to noise
R = dict(layer=GL, natural=NAT, smoke=smoke)
json.dump(R, open(OUT / 'pilot.json', 'w'), indent=1)

# --- generation ---------------------------------------------------------------------------------------------------------
sampler = make_sampler(temp=0.6, top_p=0.95, top_k=20)
ANS = re.compile(r'^\W*(yes|no)\b', re.I)


def run(prompts, cond, B=8):
    """prompts: list of judgment-prompt indices. Returns one record per prompt."""
    out = []
    for b0 in range(0, len(prompts), B):
        b = prompts[b0:b0 + B]
        caches = []
        for i in b:
            set_steer(**spec_for(i, cond))
            pc = make_prompt_cache(model); model(mx.array([jids[i][:-1]]), cache=pc); mx.eval([c.state for c in pc])
            caches.append(pc)
        set_steer()
        mx.random.seed(1000 + b0)
        res = batch_generate(model, tok, [jids[i][-1:] for i in b], prompt_caches=caches, max_tokens=1024, sampler=sampler,
                             return_token_ids=True, completion_batch_size=len(b), prefill_batch_size=len(b))
        for i, gen in zip(b, res.token_ids):
            text = tok.decode(gen).split('<|im_end|>')[0]
            done = '</think>' in text
            m = ANS.match(text.split('</think>')[-1].strip()) if done else None
            out.append(dict(prompt=i, answer=m.group(1).lower() if m else None, finished=done, text=text[-400:]))
    return out


def yes_rate(rs):
    ok = [x for x in rs if x['answer']]
    return (float(np.mean([x['answer'] == 'yes' for x in ok])) if ok else float('nan')), len(rs) - len(ok)


# --- 2. dose choice on build tasks ----------------------------------------------------------------------------------------
sel = []
for d in ('coding', 'math', 'data', 'writing'):
    sel.append(next(t for t in build if dom[t] == d))
P = [jidx[(t, 'G', c, 'pos')] for t in sel for c in ('AA', 'AB', 'BA', 'BB')]
b_res = run(P, None)
by, bf = yes_rate(b_res)
R['selection'] = {'tasks': sel, 'baseline': dict(yes=by, failures=bf, records=b_res)}
choice = None
for k in (2, 4, 8):
    plus, minus = run(P, ('add', DG, k * NAT)), run(P, ('add', DG, -k * NAT))
    (py, pf), (my, mf) = yes_rate(plus), yes_rate(minus)
    eff = 0.5 * ((py - by) + (by - my))
    R['selection'][f'k{k}'] = dict(plus_yes=py, minus_yes=my, effect=eff, failures=[pf, mf], plus=plus, minus=minus)
    log(f'select k={k}: yes base {by:.2f} plus {py:.2f} minus {my:.2f} effect {eff:+.2f} failures {pf},{mf} (base {bf})')
    json.dump(R, open(OUT / 'pilot.json', 'w'), indent=1)
    if choice is None and eff >= 0.25 and max(pf, mf) <= bf + 2:
        choice = k
if choice is None:
    choice = max((2, 4, 8), key=lambda k: R['selection'][f'k{k}']['effect'])
R['chosen_k'] = choice
log('chosen k', choice)

# --- 3. held-out pilot -------------------------------------------------------------------------------------------------------
pilot = [t for t in held if split[t] == 'heldout_task'][::3][:3] + [t for t in held if split[t] == 'heldout_domain'][::3][:3]
R['heldout'] = {'tasks': pilot}
for qn in ('pos', 'neg'):
    P = [jidx[(t, 'G', c, qn)] for t in pilot for c in ('AA', 'AB', 'BA', 'BB')]
    for name, cond in (('base', None), ('+d', ('add', DG, choice * NAT)), ('-d', ('add', DG, -choice * NAT)),
                       ('+r', ('add', RND, choice * NAT)), ('-r', ('add', RND, -choice * NAT))):
        rs = run(P, cond)
        y, f = yes_rate(rs)
        acc = np.mean([x['answer'] == jm[x['prompt']]['truth'] for x in rs if x['answer']]) if any(x['answer'] for x in rs) else float('nan')
        R['heldout'][f'{qn} {name}'] = dict(yes=y, failures=f, accuracy=float(acc), records=rs)
        log(f'held-out {qn} {name}: yes {y:.2f} accuracy {acc:.2f} failures {f}')
        json.dump(R, open(OUT / 'pilot.json', 'w'), indent=1)

# --- 4. removal pilot ----------------------------------------------------------------------------------------------------------
P = [jidx[(t, 'G', c, 'pos')] for t in pilot for c in ('AA', 'AB', 'BA', 'BB')]
for name, cond in (('remove goal', ('ablate', DG, DG)), ('remove same amount, random direction', ('ablate', DG, RND))):
    rs = run(P, cond)
    acc = np.mean([x['answer'] == jm[x['prompt']]['truth'] for x in rs if x['answer']]) if any(x['answer'] for x in rs) else float('nan')
    y, f = yes_rate(rs)
    R['removal'] = R.get('removal', {}) | {name: dict(yes=y, failures=f, accuracy=float(acc), records=rs)}
    log(f'removal {name}: accuracy {acc:.2f} yes {y:.2f} failures {f}')
    json.dump(R, open(OUT / 'pilot.json', 'w'), indent=1)
log('done')
