"""Dose sweep: one direction at several raw push sizes (+ and -), plus a random direction at the largest size, on a small
fresh task set (1 sample). One model load. Usage:
  runs/mlx_venv/bin/python sweep.py OUT --vec FILE:NAME --layer 16 --pushes 7,14,21 [--fams ...] [--samples 1]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402
from steer_eval import tasks  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--vec", required=True)
ap.add_argument("--layer", type=int, default=16)
ap.add_argument("--pushes", default="7,14,21")
ap.add_argument("--fams", default="countdown,subset,squares,twosq")
ap.add_argument("--per-fam", type=int, default=6)
ap.add_argument("--samples", type=int, default=1)
ap.add_argument("--offset", type=int, default=3)
ap.add_argument("--batch", type=int, default=6)
ap.add_argument("--rand", default="r1")
ap.add_argument("--system", default=None)
a = ap.parse_args()
out = Path(a.out)
os.makedirs(out, exist_ok=True)
f, name = a.vec.rsplit(":", 1)
v = np.load(HERE / f)[name].astype(np.float32)
np.savez(out / "vecs.npz", dir=v / np.linalg.norm(v), rand=np.load(HERE / "rand.npz")[a.rand])
P = [float(x) for x in a.pushes.split(",")]
conds = [("none", None)] + [(f"{s}{p:g}", f"{out}/vecs.npz:dir:{a.layer}:{p if s == 'plus' else -p}") for p in P for s in ("minus", "plus")]
conds += [(f"rand_{s}{P[-1]:g}", f"{out}/vecs.npz:rand:{a.layer}:{P[-1] if s == 'plus' else -P[-1]}") for s in ("minus", "plus")]
T = tasks(a.fams.split(","), a.per_fam, a.offset)
jobs = [dict(task=t, sample=s, system=a.system) for s in range(a.samples) for t in T]
json.dump(dict(vars(a), conds=[c for c, _ in conds], n_jobs=len(jobs)), open(out / "config.json", "w"), indent=1)
model, tok = knob.load_model()
for c, spec in conds:
    fp = out / f"{c}.jsonl"
    have = {(r["task_id"], r["sample"]) for r in map(json.loads, open(fp))} if fp.exists() else set()
    todo = [j for j in jobs if (j["task"]["id"], j["sample"]) not in have]
    if not todo:
        continue
    knob.set_steer(model, spec)
    print("condition", c, len(todo), flush=True)
    for i in range(0, len(todo), a.batch * 2):
        part, b = todo[i:i + a.batch * 2], a.batch
        while True:
            try:
                eps = knob.run_episodes(model, tok, part, batch=b, seed=1000 + i, log=lambda s: print(s, flush=True))
                break
            except RuntimeError as err:
                if "Memory" not in str(err) or b == 1:
                    raise
                mx.clear_cache()
                b = max(1, b // 2)
        with open(fp, "a") as fh:
            for e in eps:
                fh.write(json.dumps(dict(e, cond=c)) + "\n")
knob.set_steer(model, None)
print("DONE", flush=True)
