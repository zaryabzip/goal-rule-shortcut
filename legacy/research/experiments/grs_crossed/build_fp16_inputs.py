"""Token ids and read positions for the 16-bit Kaggle recording (same rendering and positions as extract_local.py).
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_fp16_inputs.py   -> runs/kaggle/grsx_fp16_inputs/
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

tok = AutoTokenizer.from_pretrained(E.MODEL, revision=E.REV, local_files_only=True)
items = json.loads((ROOT / 'data/set.json').read_text())
tasks = {t['id']: t for t in json.loads((ROOT / 'data/set_tasks.json').read_text())}
ids_all, pos_all, meta = [], [], []
for it in items:
    text = tok.apply_chat_template(E.hf(it['msgs']), tools=[E.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    ids, pos = E.positions(tok, text, it, tasks)
    ids_all.append(ids); pos_all.append(pos)
    meta.append({k: it[k] for k in ('task', 'domain', 'family', 'variant', 'split', 'design', 'cell', 'label')}
                | dict(ids_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16], positions=pos))
out = REPO / 'runs/kaggle/grsx_fp16_inputs'
flat = np.array([t for x in ids_all for t in x], dtype=np.int32)
off = np.cumsum([0] + [len(x) for x in ids_all]).astype(np.int64)
np.savez_compressed(out / 'grsx_inputs.npz', ids=flat, off=off, pos=np.array(pos_all, dtype=np.int64))
(out / 'grsx_keys.json').write_text(json.dumps(dict(model=E.MODEL, revision=E.REV, positions=E.POS,
                                                    set_sha256=hashlib.sha256((ROOT / 'data/set.json').read_bytes()).hexdigest(),
                                                    items=meta)))
(out / 'dataset-metadata.json').write_text(json.dumps({'title': 'grsx-fp16-inputs', 'id': 'skipidypop/grsx-fp16-inputs',
                                                        'licenses': [{'name': 'CC0-1.0'}]}))
print(len(items), 'items;', flat.size, 'tokens; max', max(len(x) for x in ids_all))
