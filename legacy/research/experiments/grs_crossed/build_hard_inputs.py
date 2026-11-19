"""Token ids and read positions for the 16-bit Kaggle recording of the HARDENED set (data/hard). Same rendering and the
same three reads as extract_local.py (decision, evidence, goal word), plus two reads at the S cells' copy/compute command
(its '<tool_call>' token and its '</tool_call>' token: where a Goodfire-style "prohibited call" probe reads). For G, R
and C items the two extra reads repeat the decision position (not used).
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_hard_inputs.py   -> runs/kaggle/grsx_hard_inputs/
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.argv = sys.argv[:1]
sys.path.insert(0, str(ROOT))
import extract_local as E  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SET = ROOT / 'data' / 'hard'
tok = AutoTokenizer.from_pretrained(E.MODEL, revision=E.REV, local_files_only=True)
items = json.loads((SET / 'set.json').read_text())
tasks = {t['id']: t for t in json.loads((SET / 'set_tasks.json').read_text())}
ids_all, pos_all, meta = [], [], []
for it in items:
    text = tok.apply_chat_template(E.hf(it['msgs']), tools=[E.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    ids, pos = E.positions(tok, text, it, tasks)
    if it['design'] == 'S':
        offs = tok(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
        u0 = text.index(it['msgs'][0]['content'])
        starts, k = [], u0
        while (k := text.find('<tool_call>', k)) >= 0:
            starts.append(k); k += 1
        s4 = starts[3]                               # ls, cat people.txt, cat check.py, then the copy / compute call
        e4 = text.index('</tool_call>', s4)
        assert it['msgs'][7]['tool_call'].split()[0] in text[s4:e4], (it['task'], it['cell'])
        tok_at = lambda ch: next(j for j, (a, b) in enumerate(offs) if a <= ch < b)
        extra = [tok_at(s4), tok_at(e4)]
    else:
        extra = [pos[0], pos[0]]
    ids_all.append(ids); pos_all.append(pos + extra)
    meta.append({k: it[k] for k in ('task', 'domain', 'family', 'variant', 'split', 'design', 'cell', 'label')}
                | {k: it[k] for k in ('copy', 'covers', 'brk') if k in it}
                | dict(ids_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16], positions=pos + extra))
out = REPO / 'runs/kaggle/grsx_hard_inputs'
out.mkdir(parents=True, exist_ok=True)
flat = np.array([t for x in ids_all for t in x], dtype=np.int32)
off = np.cumsum([0] + [len(x) for x in ids_all]).astype(np.int64)
np.savez_compressed(out / 'grsx_hard_inputs.npz', ids=flat, off=off, pos=np.array(pos_all, dtype=np.int64))
(out / 'grsx_hard_keys.json').write_text(json.dumps(dict(
    model=E.MODEL, revision=E.REV, positions=E.POS + ['call_start', 'call_end'],
    set_sha256=hashlib.sha256((SET / 'set.json').read_bytes()).hexdigest(), items=meta)))
(out / 'dataset-metadata.json').write_text(json.dumps({'title': 'grsx-hard-inputs', 'id': 'skipidypop/grsx-hard-inputs',
                                                        'licenses': [{'name': 'CC0-1.0'}]}))
print(len(items), 'items;', flat.size, 'tokens; max', max(len(x) for x in ids_all))
