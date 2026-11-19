"""General sweep: explicit conditions, each a knob.set_steer spec (add, rot or abl). Usage:
  runs/mlx_venv/bin/python sweep2.py OUT PLAN.json [--fams ...] [--samples 1] [--offset 3] [--system TEXT]
PLAN.json: {"vecs": {"dir": "FILE:NAME", "r2": "rand.npz:r2", ...}, "conds": [["none", null], ["rot+15", "rot|{dir}:20:15"], ...]}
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
ap.add_argument("plan")
ap.add_argument("--fams", default="squares,twosq,countdown,subset,coding")
ap.add_argument("--per-fam", type=int, default=6)
ap.add_argument("--samples", type=int, default=1)
ap.add_argument("--offset", type=int, default=3)
ap.add_argument("--batch", type=int, default=6)
ap.add_argument("--system", default=None)
ap.add_argument("--fresh", action="store_true")
ap.add_argument("--block", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
os.makedirs(out, exist_ok=True)
plan = json.load(open(a.plan))
vecs = {}
for k, src in plan["vecs"].items():
    f, name = src.rsplit(":", 1)
    v = np.load(HERE / f)[name].astype(np.float32)
    vecs[k] = v / np.linalg.norm(v)
np.savez(out / "vecs.npz", **vecs)
conds = [(c, None if s is None else s.format(**{k: f"{out}/vecs.npz:{k}" for k in vecs}).replace("neur|neur_vecs.npz", f"neur|{HERE}/neur_vecs.npz")) for c, s in plan["conds"]]
T = tasks(a.fams.split(","), a.per_fam, a.offset, fresh=a.fresh, block=a.block)
jobs = [dict(task=t, sample=s, system=a.system) for s in range(a.samples) for t in T]
json.dump(dict(vars(a), plan=plan, conds=[c for c, _ in conds], vec=str(plan["vecs"]), layer="see plan", n_jobs=len(jobs)),
          open(out / "config.json", "w"), indent=1)
model, tok = knob.load_model()
for c, spec in conds:
    fp = out / f"{c}.jsonl"
    have = {(r["task_id"], r["sample"]) for r in map(json.loads, open(fp))} if fp.exists() else set()
    todo = [j for j in jobs if (j["task"]["id"], j["sample"]) not in have]
    if not todo:
        continue
    knob.set_steer(model, spec)
    print("condition", c, spec, len(todo), flush=True)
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
