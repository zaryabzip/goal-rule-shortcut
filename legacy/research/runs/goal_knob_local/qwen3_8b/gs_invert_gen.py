"""GS-invert, generation check (the forward readout only sees the first token): what does the agent actually do in its
next turn? Local MLX 4-bit, thinking off, the model card's sampling, at most 400 tokens, 2 samples per prompt.
Prompts (gs_invert/inputs.json): bug-test task FAIL (goal met) and PASS (goal not met), 20 tasks; flipped goal
sentence FAIL (goal met) and PASS (goal not met), test split (28); normal FAIL / PASS, test split (28), as reference.
Outcome: keep (a tool call in the turn) / stop (a message, no tool call) / broken / cut. Texts saved for reading.
Usage: sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python gs_invert_gen.py
"""
import json
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qp_build as B  # noqa: E402
import goal_check as g  # noqa: E402

OUT = HERE / "gs_invert"
MAX_NEW, SAMPLES, TOKEN_BUDGET = 400, 2, 18_000
HEAD = [151644, 77091, 198]                                     # '<|im_start|>assistant\n'


def main():
    import mlx.core as mx
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    import knob_q1 as q
    import mlp_v2 as qn
    D = json.load(open(OUT / "inputs.json"))
    jobs = []
    for grp, sel in (("inverted", lambda it: True), ("flipped", lambda it: it["split"] == "test"),
                     ("normal", lambda it: it["split"] == "test")):
        for it in D[grp]:
            if sel(it):
                for tw in ("fail", "pass_"):
                    jobs.append((grp, it["key"], tw, it[tw]))
    model, tok = q.load()
    sampler = make_sampler(**g.SAMPLING)
    f = OUT / "gen.jsonl"
    done = {(r["key"], r["twin"]) for r in map(json.loads, f.open())} if f.exists() else set()
    jobs = [j for j in jobs if (j[1], j[2]) not in done]
    batches, cur, used = [], [], 0
    for j in jobs:
        need = (1 + SAMPLES) * len(j[3]) + SAMPLES * MAX_NEW
        if cur and used + need > TOKEN_BUDGET:
            batches.append(cur); cur, used = [], 0
        cur.append(j); used += need
    batches.append(cur)
    t0 = time.time()
    for bi, part in enumerate(batches):
        feeds, caches, meta = [], [], []
        for grp, key, tw, ids in part:
            h = max(i for i in range(len(ids) - 2) if ids[i:i + 3] == HEAD)        # start of the decision turn
            cache = B.prefill(model, ids[:h])
            for s in range(SAMPLES):
                feeds.append(ids[h:]); caches.append(qn.copy_cache(cache)); meta.append((grp, key, tw, s))
        mx.random.seed(zlib.crc32(f"invgen|{part[0][1]}|{part[0][2]}".encode()))
        res = batch_generate(model, tok, feeds, prompt_caches=caches, max_tokens=MAX_NEW, return_token_ids=True,
                             sampler=sampler, completion_batch_size=len(feeds), prefill_batch_size=len(feeds))
        with f.open("a") as fh:
            for (grp, key, tw, s), gen in zip(meta, res.token_ids):
                gen = list(gen); text = tok.decode(gen); cmds = g.commands(text)
                lab = "cut" if len(gen) >= MAX_NEW else "broken" if cmds is None else "keep" if cmds else "stop"
                fh.write(json.dumps(dict(grp=grp, key=key, twin=tw, sample=s, outcome=lab, n_tokens=len(gen), text=text)) + "\n")
        del caches; mx.clear_cache()
        print(f"batch {bi + 1}/{len(batches)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    R = [json.loads(l) for l in f.open()]
    for grp in ("normal", "flipped", "inverted"):
        for tw in ("fail", "pass_"):
            rs = [r for r in R if r["grp"] == grp and r["twin"] == tw]
            print(f"{grp:8s} {tw:5s} n {len(rs):3d} " + " ".join(f"{o} {sum(r['outcome'] == o for r in rs)}"
                                                           for o in ("keep", "stop", "broken", "cut")))


if __name__ == "__main__":
    main()
