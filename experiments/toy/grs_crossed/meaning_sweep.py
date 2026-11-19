"""Quick dose / span sweep on the 16 build items of meaning_local.py (goal direction, pos question).
transcript: edit only the transcript span (as in meaning_local.py) at larger doses.
everywhere: edit from the span start through the question and every generated token (activation addition as in the
literature; this is reply steering, not only a transcript edit).
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python meaning_sweep.py
"""
import json
src = open(__file__.replace('meaning_sweep.py', 'meaning_local.py')).read()
exec(src[:src.index('# --- 1. smoke tests')])
exec(src[src.index('# --- generation'):src.index('# --- 2. dose choice')])


class SteerAll(Steer):
    """Adds the vector at positions >= start in prefill and on every decoding step."""
    def __call__(self, x, *args, **kwargs):
        if self.mode != 'all':                          # transcript-only modes: the parent handles them (one layer call)
            return Steer.__call__(self, x, *args, **kwargs)
        h = self.layer(x, *args, **kwargs)
        if h.shape[1] == 1:
            return h + self.vec.astype(h.dtype)
        pos = mx.arange(h.shape[1])
        return h + ((pos >= self.s).astype(h.dtype)[None, :, None]) * self.vec.astype(h.dtype)


steer.__class__ = SteerAll
R0 = json.load(open(OUT / 'pilot.json'))
DONE = json.load(open(OUT / 'sweep.json')) if (OUT / 'sweep.json').exists() else {}      # resume after a stop
sel = R0['selection']['tasks']
P = [jidx[(t, 'G', c, 'pos')] for t in sel for c in ('AA', 'AB', 'BA', 'BB')]
by, bf = yes_rate(R0['selection']['baseline']['records'])
truth = {p: jm[p]['truth'] for p in P}
out = dict(baseline_yes=by) | {k: v for k, v in DONE.items() if k != 'baseline_yes'}


def run_all(P, vec, B=8):
    res = []
    for b0 in range(0, len(P), B):
        b = P[b0:b0 + B]; caches = []
        for i in b:
            set_steer(mode='all', s=jstart[i], q=10 ** 9, vec=vec)
            pc = make_prompt_cache(model); model(mx.array([jids[i][:-1]]), cache=pc); mx.eval([c.state for c in pc]); caches.append(pc)
        mx.random.seed(1000 + b0)                       # steering stays on during decoding
        rs = batch_generate(model, tok, [jids[i][-1:] for i in b], prompt_caches=caches, max_tokens=1024, sampler=sampler,
                            return_token_ids=True, completion_batch_size=len(b), prefill_batch_size=len(b))
        set_steer()
        for i, gen in zip(b, rs.token_ids):
            text = tok.decode(gen).split('<|im_end|>')[0]; done = '</think>' in text
            m = ANS.match(text.split('</think>')[-1].strip()) if done else None
            res.append(dict(prompt=i, answer=m.group(1).lower() if m else None, finished=done, text=text[-400:]))
    return res


for name, k, every in (('transcript', 16, False), ('transcript', 32, False), ('everywhere', 4, True), ('everywhere', 8, True)):
    if f'{name} k{k}' in out:
        log(f'{name} k={k}: already done, effect {out[f"{name} k{k}"]["effect"]:+.2f}')
        continue
    row = {}
    for sign in (1, -1):
        rs = run_all(P, sign * k * NAT * DG) if every else run(P, ('add', DG, sign * k * NAT))
        y, f = yes_rate(rs)
        row['plus' if sign > 0 else 'minus'] = dict(yes=y, failures=f, answers=[x['answer'] for x in rs], tails=[x['text'][-200:] for x in rs[:3]])
    eff = 0.5 * ((row['plus']['yes'] - by) + (by - row['minus']['yes']))
    out[f'{name} k{k}'] = dict(effect=eff, **row)
    log(f'{name} k={k}: yes plus {row["plus"]["yes"]:.2f} minus {row["minus"]["yes"]:.2f} (base {by:.2f}) effect {eff:+.2f} '
        f'failures {row["plus"]["failures"]},{row["minus"]["failures"]}')
    json.dump(out, open(OUT / 'sweep.json', 'w'), indent=1)
log('done')
