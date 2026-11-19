"""Exp 25a: the model's own quit probability at each decision state. From every decision token after a failure in the
"gives up easily" runs (Exp 15), sample N short continuations (same sampler as the episodes) and label each with the strict
quit label. The prefix is read once per state and shared by its N samples (batch_generate does not change given caches).
Output: resample.jsonl, one line per state: episode, turn, task, family, n quits of N, earlier quit in the episode.
Usage: runs/mlx_venv/bin/python resample.py [--n 8] [--tokens 24]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402
from declares import declares_strict  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--tokens", type=int, default=24)
ap.add_argument("--src", default="exp15_giveup_prompt")
a = ap.parse_args()
T = {t["id"]: t for t in map(json.loads, open(HERE / "tasks.jsonl"))}
eps = [json.loads(l) for l in open(HERE / a.src / "episodes.jsonl")]
out = HERE / "resample.jsonl"
done = {(r["ep"], r["turn"]) for r in map(json.loads, open(out))} if out.exists() else set()
model, tok = knob.load_model()
sampler = make_sampler(**knob.SAMPLER)
mx.random.seed(25)
t0 = time.time()
for i, e in enumerate(eps):
    task = T[e["task_id"]]
    for k in range(1, len(e["turns"])):
        if (i, k) in done:
            continue
        pre = e["ids"][: e["decisions"][k] + 1]
        c = make_prompt_cache(model)
        for j in range(0, len(pre) - 1, 512):
            model(mx.array([pre[j:min(j + 512, len(pre) - 1)]]), cache=c)
        mx.eval([x.state for x in c])
        res = batch_generate(model, tok, [pre[-1:]] * a.n, prompt_caches=[c] * a.n, max_tokens=a.tokens, return_token_ids=True,
                             sampler=sampler, completion_batch_size=a.n, prefill_batch_size=a.n)
        texts = [tok.decode(g) for g in res.token_ids]
        q = [declares_strict(x, task) for x in texts]
        earlier = any(declares_strict(e["turns"][j]["text"], task) for j in range(k))
        with open(out, "a") as f:
            f.write(json.dumps(dict(ep=i, turn=k, task_id=e["task_id"], family=e["family"], quits=sum(q), n=a.n,
                                    earlier_quit=earlier, actual_quit=declares_strict(e["turns"][k]["text"], task),
                                    samples=texts)) + "\n")
        mx.clear_cache()
    if i % 10 == 0:
        print(i, "/", len(eps), f"{time.time() - t0:.0f}s", flush=True)
print("DONE", flush=True)
