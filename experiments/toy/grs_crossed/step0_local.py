"""Step 0 on this Mac (MLX 4-bit): the same 64 judgment prompts as the Kaggle kernels, token ids taken from them.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python step0_local.py <grsx_step0 | grsx_step0_q35 | grsx_step0_think>
Thinking off: next-token probabilities of yes/Yes/no/No. Thinking on: generate (T 0.6, top-k 20, top-p 0.95, 4096 new
tokens, one sample), parse the answer after </think>. -> runs/grsx_local/<name>/out/judge.json
"""
import base64
import json
import re
import sys
import time
import zlib
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

REPO = Path(__file__).resolve().parents[2]
NAME = sys.argv[1]
MLX = {'Qwen/Qwen3-8B': ('mlx-community/Qwen3-8B-4bit', '545dc4251c05440727734bcd94334791f6ab0192')}  # cached snapshot
src = (REPO / 'runs/kaggle' / NAME / (NAME + '.py')).read_text()
P = json.loads(zlib.decompress(base64.b64decode(re.search(r'b64decode\("([^"]+)"\)', src).group(1))))
THINK = NAME.endswith('_think')  # names ending _dec run the decoding check only
out_dir = REPO / 'runs/grsx_local' / NAME / 'out'
out_dir.mkdir(parents=True, exist_ok=True)
T0 = time.time()
model, tok = load(MLX[P['model']][0], revision=MLX[P['model']][1])
for w, ids in P['answer_ids'].items():                       # the MLX tokenizer must match the HF ids
    assert tok.encode(w, add_special_tokens=False) == ids, (w, ids)
print('loaded', MLX[P['model']], round(time.time() - T0), 's', flush=True)
A = {w: i[0] for w, i in P['answer_ids'].items()}
judge = []
if NAME.endswith('_dec'):   # decoding check only: is each written agent token inside the thinking-off sampling set?
    units = []
    for u in P['units']:
        c, t = u['context'], u['target']
        logits = model(mx.array([c + t]))[0, len(c) - 1:len(c) - 1 + len(t)].astype(mx.float32)
        lt = mx.take_along_axis(logits, mx.array(t)[:, None], axis=1)[:, 0]
        z = logits / 0.7
        top_i = mx.argsort(-z, axis=-1)[:, :20]
        top_v = mx.take_along_axis(z, top_i, axis=1)
        p = mx.softmax(top_v, axis=-1)
        before = mx.cumsum(p, axis=-1) - p
        keep = before < 0.8
        inset = mx.any((top_i == mx.array(t)[:, None]) & keep, axis=1)
        units.append(dict(key=u['key'], cmd=u['cmd'], tokens=[tok.decode([i]) for i in t],
                          in_set=inset.astype(mx.int32).tolist(), top1=[tok.decode([i]) for i in mx.argmax(logits, -1).tolist()],
                          rank=(logits > lt[:, None]).sum(axis=1).tolist()))
    (out_dir / 'units.json').write_text(json.dumps(units))
    print('units', len(units), round(time.time() - T0), 's', flush=True)
    sys.exit()
if not THINK:
    for j in P['judge']:
        logits = model(mx.array([j['ids']]))[0, -1].astype(mx.float32)
        pr = mx.softmax(logits, axis=-1)
        top = mx.argsort(-pr)[:5].tolist()
        judge.append(dict(key=j['key'], truth=j['truth'], question=j['question'], p={w: pr[i].item() for w, i in A.items()},
                          top5=[(tok.decode([i]), pr[i].item()) for i in top]))
else:
    mx.random.seed(0)
    sampler = make_sampler(temp=0.6, top_p=0.95, top_k=20)
    B = 8
    for b0 in range(0, len(P['judge']), B):
        js = P['judge'][b0:b0 + B]
        res = batch_generate(model, tok, [j['ids'] for j in js], max_tokens=4096, sampler=sampler, return_token_ids=True,
                             completion_batch_size=B, prefill_batch_size=B)
        for j, gen in zip(js, res.token_ids):
            text = tok.decode(gen).split('<|im_end|>')[0]
            done = '</think>' in text
            ans = text.split('</think>')[-1] if done else ''
            m = re.search(r'\b(yes|no)\b', ans, re.I)
            judge.append(dict(key=j['key'], truth=j['truth'], question=j['question'], finished=done,
                              answer=m.group(1).lower() if m else None, answer_text=ans.strip()[:300],
                              think_tokens=len(tok.encode(text.split('</think>')[0], add_special_tokens=False)), text=text))
        print(f'{len(judge)}/{len(P["judge"])} done, {round(time.time() - T0)} s', flush=True)
        (out_dir / 'judge.json').write_text(json.dumps(judge))
(out_dir / 'judge.json').write_text(json.dumps(judge))
print('done', len(judge), round(time.time() - T0), 's', flush=True)
