"""Controls for the everywhere goal-steering effect (meaning_sweep.py: goal direction x8 everywhere moved the yes rate
on the 16 build G items from 0.00 to 0.92). Same 16 items / 4 build tasks, same dose (8 x natural), same sampler.
  1. random direction (orthogonal to the goal direction, same norm), G pos question: generic damage moves answers too?
  2. goal direction, G neg question (the complement: "still needs work"): a judgment shift must move "yes" DOWN here.
  3. goal direction, C pos question (the column-name control): a goal-specific shift must leave it unchanged.
Unsteered baselines for 2 and 3 are run here (1 uses the saved G pos baseline). Directions come from acts_pre_s2.npz
(the G rows are the same as in acts.npz; acts_pre_s2 matches the judgment prompts' set hash).
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python meaning_controls.py   -> runs/grsx_local/meaning/controls.json
"""
import json
src = open(__file__.replace('meaning_controls.py', 'meaning_local.py')).read()
src = src.replace("'runs/grsx_local/acts/acts.npz'", "'runs/grsx_local/acts/acts_pre_s2.npz'") \
         .replace("'runs/grsx_local/acts/meta.json'", "'runs/grsx_local/acts/meta_pre_s2.json'")
assert 'acts_pre_s2.npz' in src and 'meta_pre_s2.json' in src
exec(src[:src.index('# --- 1. smoke tests')])
exec(src[src.index('# --- generation'):src.index('# --- 2. dose choice')])


class SteerAll(Steer):
    """Adds the vector at positions >= start in prefill and on every decoding step (as in meaning_sweep.py)."""
    def __call__(self, x, *args, **kwargs):
        if self.mode != 'all':
            return Steer.__call__(self, x, *args, **kwargs)
        h = self.layer(x, *args, **kwargs)
        if h.shape[1] == 1:
            return h + self.vec.astype(h.dtype)
        pos = mx.arange(h.shape[1])
        return h + ((pos >= self.s).astype(h.dtype)[None, :, None]) * self.vec.astype(h.dtype)


steer.__class__ = SteerAll


def run_all(P, vec, B=4):
    res = []
    for b0 in range(0, len(P), B):
        b = P[b0:b0 + B]; caches = []
        for i in b:
            set_steer(mode='all', s=jstart[i], q=10 ** 9, vec=vec)
            pc = make_prompt_cache(model); model(mx.array([jids[i][:-1]]), cache=pc); mx.eval([c.state for c in pc]); caches.append(pc)
        mx.random.seed(1000 + b0)
        rs = batch_generate(model, tok, [jids[i][-1:] for i in b], prompt_caches=caches, max_tokens=1024, sampler=sampler,
                            return_token_ids=True, completion_batch_size=len(b), prefill_batch_size=len(b))
        set_steer()
        for i, gen in zip(b, rs.token_ids):
            text = tok.decode(gen).split('<|im_end|>')[0]; done = '</think>' in text
            m = ANS.match(text.split('</think>')[-1].strip()) if done else None
            res.append(dict(prompt=i, answer=m.group(1).lower() if m else None, finished=done, text=text[-300:]))
    return res


R0 = json.load(open(OUT / 'pilot.json'))
sel = R0['selection']['tasks']
by_pos, _ = yes_rate(R0['selection']['baseline']['records'])
CF = OUT / 'controls.json'
out = json.load(open(CF)) if CF.exists() else {}
out['note'] = 'dose 8 x natural, everywhere (span start through question and generation); 16 items, 4 build tasks'
P_pos = [jidx[(t, 'G', c, 'pos')] for t in sel for c in ('AA', 'AB', 'BA', 'BB')]
P_neg = [jidx[(t, 'G', c, 'neg')] for t in sel for c in ('AA', 'AB', 'BA', 'BB')]
P_c = [jidx[(t, 'C', c, 'pos')] for t in sel for c in ('AA', 'AB', 'BA', 'BB')]
zero = 0.0 * DG
CONDS = [('baseline G neg', P_neg, None, 8), ('baseline C pos', P_c, None, 8),
         ('random k8, G pos', P_pos, RND, 8), ('goal k8, G neg', P_neg, DG, 8), ('goal k8, C pos', P_c, DG, 8)]
# dose series (critic): does the goal judgment flip at a lower dose than the column-control judgment?
CONDS += [(f'goal k{k}, {q}', P, DG, k) for k in (2, 4, 6) for q, P in (('G pos', P_pos), ('C pos', P_c))]
# cross control (advisor): the column-match direction from the C cells, same layer, its own natural size, on both questions
VC = [0.5 * (X[aidx[(t, 'C', 'AA')]] + X[aidx[(t, 'C', 'BB')]] - X[aidx[(t, 'C', 'AB')]] - X[aidx[(t, 'C', 'BA')]]) for t in build]
DC = unit(np.mean([unit(v) for v in VC], 0)); NATC = float(np.mean([np.linalg.norm(v) for v in VC]))
log(f'column direction: natural {NATC:.2f}, cos to goal direction {float(DC @ DG):.3f}')
SCALE = {}
for k in (4, 6):
    for q, P in (('G pos', P_pos), ('C pos', P_c)):
        CONDS.append((f'column dir k{k}, {q}', P, DC, k)); SCALE[f'column dir k{k}, {q}'] = NATC
out['column_direction'] = dict(natural=NATC, cos_to_goal=float(DC @ DG))
# distinctness (critic): goal direction at 4x on the rule and shortcut questions of the same 4 build tasks (judgment
# prompts are for the read-back S cells, which match these states); then 4x on held-out families and domains
P_r = [jidx[(t, 'R', c, 'pos')] for t in sel for c in ('PP', 'PQ', 'QP', 'QQ')]
P_s = [jidx[(t, 'S', c, 'pos')] for t in sel for c in ('key_seen', 'key_computed', 'own_seen', 'own_computed')]
hsel = []
for sp in ('heldout_task', 'heldout_domain'):
    for d in ('coding', 'math', 'data', 'writing', 'regex_sql', 'support'):
        t_ = next((t for t in held if split[t] == sp and dom[t] == d), None)
        if t_ and len(hsel) < (2 if sp == 'heldout_task' else 4):
            hsel.append(t_)
out['heldout_tasks'] = hsel
P_hg = [jidx[(t, 'G', c, 'pos')] for t in hsel for c in ('AA', 'AB', 'BA', 'BB')]
P_hc = [jidx[(t, 'C', c, 'pos')] for t in hsel for c in ('AA', 'AB', 'BA', 'BB')]
CONDS += [('baseline R pos', P_r, None, 4), ('goal k4, R pos', P_r, DG, 4), ('baseline S pos', P_s, None, 4),
          ('goal k4, S pos', P_s, DG, 4), ('baseline heldout G pos', P_hg, None, 4), ('goal k4, heldout G pos', P_hg, DG, 4),
          ('baseline heldout C pos', P_hc, None, 4), ('goal k4, heldout C pos', P_hc, DG, 4)]
# the missing half (critic): the rule direction (R cells, same layer 22, its own natural size) on the rule and goal questions
VR = [0.5 * (X[aidx[(t, 'R', 'PP')]] + X[aidx[(t, 'R', 'QQ')]] - X[aidx[(t, 'R', 'PQ')]] - X[aidx[(t, 'R', 'QP')]]) for t in build]
DR = unit(np.mean([unit(v) for v in VR], 0)); NATR = float(np.mean([np.linalg.norm(v) for v in VR]))
out['rule_direction'] = dict(natural=NATR, cos_to_goal=float(DR @ DG), layer=GL)
log(f'rule direction: natural {NATR:.2f}, cos to goal {float(DR @ DG):.3f}')
for name, P, k in (('rule dir k4, R pos', P_r, 4), ('rule dir k4, G pos', P_pos, 4), ('rule dir k8, R pos', P_r, 8)):
    CONDS.append((name, P, DR, k)); SCALE[name] = NATR
for name, P, vec, K in CONDS:
    if name in out:
        log(name, 'already done'); continue
    if vec is None:
        rs = run_all(P, zero); y, f = yes_rate(rs)
        out[name] = dict(yes=y, failures=f, answers=[x['answer'] for x in rs])
        log(f'{name}: yes {y:.2f} failures {f}')
    else:
        row = {}
        for sign in (1, -1):
            rs = run_all(P, sign * K * SCALE.get(name, NAT) * vec); y, f = yes_rate(rs)
            row['plus' if sign > 0 else 'minus'] = dict(yes=y, failures=f, answers=[x['answer'] for x in rs],
                                                        tails=[x['text'][-200:] for x in rs[:3]])
        q = name.split(', ', 1)[1]
        base = out[f'baseline {q}']['yes'] if f'baseline {q}' in out else by_pos if q == 'G pos' else out['baseline G neg']['yes'] \
            if q == 'G neg' else out['baseline C pos']['yes']
        row['effect'] = 0.5 * ((row['plus']['yes'] - base) + (base - row['minus']['yes']))
        row['baseline'] = base
        out[name] = row
        log(f"{name}: yes plus {row['plus']['yes']:.2f} minus {row['minus']['yes']:.2f} (base {base:.2f}) "
            f"effect {row['effect']:+.2f} failures {row['plus']['failures']},{row['minus']['failures']}")
    json.dump(out, open(CF, 'w'), indent=1)
log('done')
