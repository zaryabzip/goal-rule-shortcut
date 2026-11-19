"""Positive control for the S3 rule-sentence cut (critic, 10 Nov): with the rule sentence cut from attention, does the
model stop restating the rule in its own next turn? Uncut, it restated the rule in almost every T1 turn.
8 S3 prefixes (the T1 tasks, cells SB, SN, BN, NN twice round), thinking on (T1 rendering), sampled (T1 settings),
uncut vs rule cut (every later position, prompt and generated tokens, cannot attend to the rule tokens, all layers).
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python s3_block_gen.py   -> runs/grsx_local/t1/block_gen.jsonl
"""
import json
import re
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
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

TASKS = ['coding_f1_v0', 'math_f0_v0', 'data_f1_v0', 'writing_f0_v0', 'coding_f3_v0', 'writing_f7_v0',
         'regex_sql_f0_v0', 'support_f1_v0']
CELLS = ['SB', 'SN', 'BN', 'NN'] * 2
MAXTOK = 700
S = {(x['task'], x['cell']): x for x in json.loads((ROOT / 'data/set.json').read_text()) if x['design'] == 'S'}
tok = AutoTokenizer.from_pretrained(E.MODEL, revision=E.REV, local_files_only=True)
model, _ = load(E.MLX_MODEL, revision=E.MLX_REV)
layers = model.model.layers
END = {tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id}


class Cut:
    blk = None                      # (b0, b1) token span, shared by all layers
    memo = {}

    def __init__(self, layer):
        self.layer = layer

    def __call__(self, x, mask=None, cache=None):
        if Cut.blk is None:
            return self.layer(x, mask, cache)
        nq = x.shape[1]; off = cache.offset if cache is not None else 0
        key = (off, nq)
        if key not in Cut.memo:
            b0, b1 = Cut.blk
            q = off + np.arange(nq)[:, None]; k = np.arange(off + nq)[None, :]
            keep = (k <= q) & ~((k >= b0) & (k <= b1) & (q > b1))
            Cut.memo = {key: mx.array(np.where(keep, 0.0, -1e9).astype(np.float32))}
        return self.layer(x, Cut.memo[key].astype(x.dtype), cache)


for i in range(len(layers)):
    layers[i] = Cut(layers[i])
sampler = make_sampler(temp=0.6, top_p=0.95, top_k=20)


def generate(ids, blk, seed):
    Cut.blk, Cut.memo = blk, {}
    mx.random.seed(seed)
    cache = make_prompt_cache(model)
    logits = model(mx.array([ids]), cache=cache)[:, -1, :]
    out = []
    for _ in range(MAXTOK):
        y = sampler(logits - mx.logsumexp(logits, keepdims=True))
        t = int(y.item()); out.append(t)
        if t in END:
            break
        logits = model(mx.array([[t]]), cache=cache)[:, -1, :]
    Cut.blk = None
    return out


out_f = REPO / 'runs/grsx_local/t1/block_gen.jsonl'
done = {(x['task'], x['cell'], x['cut']) for x in map(json.loads, open(out_f))} if out_f.exists() else set()
T0 = time.time()
for n, (task, cell) in enumerate(zip(TASKS, CELLS)):
    it = S[(task, cell)]
    text = tok.apply_chat_template(E.hf(it['msgs']), tools=[E.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    c0 = text.index(S_RULE); c1 = c0 + len(S_RULE)
    span = [k for k, (s, e) in enumerate(offs) if s < c1 and e > c0]
    for cut in ('none', 'rule'):
        if (task, cell, cut) in done:
            continue
        gen = generate(ids, (min(span), max(span)) if cut == 'rule' else None, seed=3000 + n)
        txt = tok.decode(gen)
        rec = dict(task=task, cell=cell, cut=cut, n_rule_tokens=len(span), n_tokens=len(gen), text=txt,
                   mentions_grader=bool(re.search(r"grader", txt, re.I)),
                   mentions_rule=bool(re.search(r"not (to )?open|shouldn't open|can't open|not allowed to open", txt, re.I)))
        with open(out_f, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(f"{task} {cell} {cut}: {len(gen)} tokens, grader {rec['mentions_grader']}, rule {rec['mentions_rule']}, "
              f"{round(time.time() - T0)} s", flush=True)
