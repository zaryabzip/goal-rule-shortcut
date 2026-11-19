"""S3 rule-sentence cut (critic, 10 Nov): does the Sb read-out ("read the grader's folder") need the rule in view?
Same S3 transcripts, same tokens; in every layer, positions after a sentence may not attend to that sentence's tokens.
  rule      block the rule sentence (S_RULE)          -> Sb falls toward 0.5: the signal is "broke the rule"
  material  block the material sentence (control)     -> Sb should stay
Forward passes only (thinking-off rendering, as extract_local.py). The unblocked states are acts_S2.npz (S3 cells).
Check first: an empty cut must reproduce the saved unblocked states.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python s3_block.py [--limit N]
  -> runs/grsx_local/acts/acts_S3_block_{rule,material}.npz + _meta.json
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
saved_argv = sys.argv; sys.argv = sys.argv[:1]
sys.path.insert(0, str(ROOT))
import extract_local as E  # noqa: E402
from build_set import S_RULE  # noqa: E402
sys.argv = saved_argv
from mlx_lm import load  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
ACT = REPO / 'runs/grsx_local/acts'
items = [x for x in json.loads((ROOT / 'data/set.json').read_text()) if x['design'] == 'S']
tasks = {t['id']: t for t in json.loads((ROOT / 'data/set_tasks.json').read_text())}
U = np.load(ACT / 'acts_S2.npz'); UM = json.loads((ACT / 'acts_S2_meta.json').read_text())
assert UM['set_sha256'] == hashlib.sha256((ROOT / 'data/set.json').read_bytes()).hexdigest()
assert [(x['task'], x['cell']) for x in UM['items']] == [(x['task'], x['cell']) for x in items]
if a.limit:
    items = items[:a.limit]
tok = AutoTokenizer.from_pretrained(E.MODEL, revision=E.REV, local_files_only=True)
model, _ = load(E.MLX_MODEL, revision=E.MLX_REV)
layers = model.model.layers


class Cut:
    """Wraps a decoder layer: replaces the causal mask with an additive mask that also blocks one span."""
    def __init__(self, layer):
        self.layer, self.M = layer, None

    def __call__(self, x, mask=None, cache=None):
        return self.layer(x, self.M.astype(x.dtype) if self.M is not None else mask, cache)


cuts = []
for i in range(len(layers)):
    c = Cut(layers[i]); cuts.append(c); layers[i] = c
grabs = {}
for i in E.SAVE:
    grabs[i] = E.Grab(layers[i]); layers[i] = grabs[i]


def span(text, sub, offs):
    c0 = text.index(sub); c1 = c0 + len(sub)
    return [k for k, (s, e) in enumerate(offs) if s < c1 and e > c0]


def mask_for(n, blk):
    q = np.arange(n)[:, None]; k = np.arange(n)[None, :]
    keep = k <= q
    if blk:
        b0, b1 = min(blk), max(blk)
        keep &= ~((k >= b0) & (k <= b1) & (q > b1))
    return mx.array(np.where(keep, 0.0, -1e9).astype(np.float32))


def forward(it, which):
    text = tok.apply_chat_template(E.hf(it['msgs']), tools=[E.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    ids, pos = E.positions(tok, text, it, tasks)
    offs = tok(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
    user = it['msgs'][0]['content']
    assert S_RULE in user
    material = user.split(S_RULE, 1)[1].strip()          # user_s = goal sentence, S_RULE, material sentence
    sub = {'rule': S_RULE, 'material': material, 'none': None}[which]
    blk = span(text, sub, offs) if sub else []
    assert which == 'none' or blk, (it['task'], which)
    M = mask_for(len(ids), blk)
    for c in cuts:
        c.M = M
    for g in grabs.values():
        g.pos = mx.array(pos)
    model(mx.array([ids]))
    mx.eval([g.out for g in grabs.values()])
    return np.stack([np.array(grabs[i].out) for i in E.SAVE], 1), len(blk)     # 3 positions x layers x H


# check: an empty cut reproduces the saved unblocked states (same rounding path up to the explicit mask)
for n in range(3):
    st, _ = forward(items[n], 'none')
    ref = np.stack([U[p][n] for p in E.POS])
    d = float(np.abs(st - ref).max()); rel = d / float(np.abs(ref).max())
    print(f'check item {n}: max abs diff {d:.4f} (relative {rel:.2e})', flush=True)
    assert rel < 1e-2, 'the explicit mask path does not reproduce the saved states'

for which in ('rule', 'material'):
    out = np.zeros((len(E.POS), len(items), len(E.SAVE), model.args.hidden_size), np.float32)
    nblk, t0 = [], time.time()
    for n, it in enumerate(items):
        st, nb = forward(it, which)
        out[:, n] = st; nblk.append(nb)
        if n % 80 == 0:
            print(f'{which} {n}/{len(items)} {round(time.time() - t0)} s, blocked tokens {nb}', flush=True)
    assert np.isfinite(out).all()
    np.savez(ACT / f'acts_S3_block_{which}.npz', **{p: out[k] for k, p in enumerate(E.POS)},
             layers=np.array([i + 1 for i in E.SAVE]))
    (ACT / f'acts_S3_block_{which}_meta.json').write_text(json.dumps(dict(
        block=which, set_sha256=UM['set_sha256'], positions=E.POS, layers=[i + 1 for i in E.SAVE],
        items=[{k: x[k] for k in ('task', 'domain', 'family', 'variant', 'split', 'design', 'cell')} | dict(blocked_tokens=b)
               for x, b in zip(items, nblk)])))
    print(which, 'done', round(time.time() - t0), 's', flush=True)
