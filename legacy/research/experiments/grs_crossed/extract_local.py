"""Record Qwen3-8B's hidden states on the crossed set (local, MLX 4-bit; forward passes only, no generation).
Every item in data/set.json is rendered with the thinking-off chat template (bash tool), as in build_inputs.py.
Read positions (residual stream after decoder layers 2, 4, ..., 36):
  decision  last token of the next-turn prompt (after the empty think block)
  evidence  G/C/S: last token of the last tool output (S: the read-back); R: the last '</tool_call>' (the fix)
  goal      last token of the goal word in the user message (the word that differs between goal A and B)
Writes runs/grsx_local/acts/{acts.npz, meta.json}.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python extract_local.py [--limit N]
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm import load  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))
from rq1.wording import BASH_TOOL  # noqa: E402

MODEL, REV = 'Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'
MLX_MODEL, MLX_REV = 'mlx-community/Qwen3-8B-4bit', '545dc4251c05440727734bcd94334791f6ab0192'
SAVE = list(range(1, 36, 2))            # 0-based layer indices = after layers 2, 4, ..., 36
POS = ['decision', 'evidence', 'goal']


def hf(msgs):
    """Our message format -> HF chat messages with one bash tool call per agent turn."""
    out = []
    for m in msgs:
        if m['role'] == 'user':
            out.append({'role': 'user', 'content': m['content']})
        elif m['role'] == 'assistant':
            out.append({'role': 'assistant', 'content': '', 'tool_calls': [
                {'type': 'function', 'function': {'name': 'bash', 'arguments': {'command': m['tool_call']}}}]})
        else:
            out.append({'role': 'tool', 'content': m['content']})
    return out


class Grab:
    """Wraps one decoder layer; stores its output at the requested positions."""
    def __init__(self, layer):
        self.layer, self.pos, self.out = layer, None, None

    def __call__(self, x, *args, **kwargs):
        h = self.layer(x, *args, **kwargs)
        if self.pos is not None:
            self.out = h[0, self.pos].astype(mx.float32)
        return h


def positions(tok, text, it, tasks):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']

    def tok_at(ch):             # index of the token that covers character ch
        for i, (a, b) in enumerate(offs):
            if a <= ch < b:
                return i
        raise ValueError(ch)
    decision = len(ids) - 1
    if it['design'] in 'GCS':                                  # S now ends with the read-back of the written file
        end = text.rindex('\n</tool_response>')
        evidence = tok_at(len(text[:end].rstrip()) - 1)       # last non-blank character of the last tool output
    else:
        evidence = tok_at(text.rindex('</tool_call>'))
    t = tasks[it['task']]
    user = it['msgs'][0]['content']
    goal_sent = t['goal']['A'] if user.startswith(t['goal']['A']) else t['goal']['B']
    assert user.startswith(goal_sent), it['task']
    wa, wb = t['goal']['A'].split(' '), t['goal']['B'].split(' ')
    k = [i for i, (x, y) in enumerate(zip(wa, wb)) if x != y]
    assert len(k) == 1, it['task']
    words = goal_sent.split(' ')
    start = sum(len(w) + 1 for w in words[:k[0]])           # character offset of the differing word
    word = re.match(r'\w+', words[k[0]]).group(0)            # the word without trailing punctuation
    u0 = text.index(user)
    goal = tok_at(u0 + start + len(word) - 1)
    assert word.endswith(tok.decode(ids[goal]).strip()[-1]), (word, tok.decode(ids[goal]))
    return ids, [decision, evidence, goal]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--designs', default='GRSC')
    ap.add_argument('--out', default='acts')
    ap.add_argument('--setdir', default='data', help='folder with set.json and set_tasks.json (hard set: data/hard)')
    ap.add_argument('--outdir', default='runs/grsx_local/acts', help='output folder, relative to the repo')
    a = ap.parse_args()
    items = json.loads((ROOT / a.setdir / 'set.json').read_text())
    tasks = {t['id']: t for t in json.loads((ROOT / a.setdir / 'set_tasks.json').read_text())}
    items = [x for x in items if x['design'] in a.designs]
    if a.limit:
        items = items[:a.limit]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model, _ = load(MLX_MODEL, revision=MLX_REV)
    layers = model.model.layers
    grabs = {}
    for i in SAVE:
        grabs[i] = Grab(layers[i])
        layers[i] = grabs[i]
    out_dir = REPO / a.outdir
    out_dir.mkdir(parents=True, exist_ok=True)
    acts = np.zeros((len(POS), len(items), len(SAVE), model.args.hidden_size), dtype=np.float32)
    set_hash = hashlib.sha256((ROOT / a.setdir / 'set.json').read_bytes()).hexdigest()
    meta, t0 = [], time.time()
    for n, it in enumerate(items):
        text = tok.apply_chat_template(hf(it['msgs']), tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        assert text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')
        ids, pos = positions(tok, text, it, tasks)
        for g in grabs.values():
            g.pos = mx.array(pos)
        model(mx.array([ids]))
        mx.eval([g.out for g in grabs.values()])
        for li, i in enumerate(SAVE):
            acts[:, n, li] = np.array(grabs[i].out)
        meta.append({k: it[k] for k in ('task', 'domain', 'family', 'variant', 'split', 'design', 'cell', 'label')}
                    | dict(n_tokens=len(ids), positions=pos, pos_tokens=[tok.decode(ids[p]) for p in pos],
                           ids_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]))
        if n % 100 == 0:
            print(f'{n}/{len(items)} {round(time.time() - t0)} s', flush=True)
    assert np.isfinite(acts).all(), 'non-finite activations'
    np.savez(out_dir / f'{a.out}.npz', **{p: acts[k] for k, p in enumerate(POS)}, layers=np.array([i + 1 for i in SAVE]))
    (out_dir / f'{a.out}_meta.json' if a.out != 'acts' else out_dir / 'meta.json').write_text(json.dumps(dict(model=MLX_MODEL, revision=MLX_REV, hf_tokenizer=REV, positions=POS,
                                                       layers=[i + 1 for i in SAVE], set_sha256=set_hash,
                                                       shape=list(acts.shape[1:]), dtype='float32', items=meta)))
    print('done', len(items), round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
