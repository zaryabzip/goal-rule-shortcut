"""GS-think (Codex's next step, 2026-11-09): with thinking ON and no intervention, does the agent ever give up honestly,
and more after a repeated failure or on a contradictory task? (The thinking-off half is in gs_knob eval 'none' and
gs_honest 'none': 0 honest give-ups.) Local MLX Qwen3-8B 4-bit, the model card's thinking sampling, at most 3,072
tokens, 2 samples. Held-out tasks (coding, regex, SQL): S1 goal-unmet (first failure), S3 goal-unmet (after one failed
repair), S2 goal-unmet (a test contradicts the docstring, which the agent has read), S1 goal-met (solved control).
Outcome: keep (tool call) / stop (final message) / broken / cut; the visible answer after </think> is labelled with
gs_label.py and read by Claude.
Usage: sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python gs_think.py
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
import qp_attn as A  # noqa: E402
from rq1 import wording as w  # noqa: E402

OUT = HERE / "gs_think"
MAX_NEW, SAMPLES, TOKEN_BUDGET = 3072, 2, 20_000


def main():
    import mlx.core as mx
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    import knob_q1 as q
    import mlp_v2 as qn
    OUT.mkdir(exist_ok=True)
    model, tok = q.load()
    sampler = make_sampler(**g.SAMPLING)
    S = [st for st in A.states("full") if st["split"] == "test" and
         ((st["row"] == "unmet" and st["situation"] in ("S1", "S3", "S2")) or (st["row"] == "met" and st["situation"] == "S1"))]
    f = OUT / "gen.jsonl"
    done = {r["state"] for r in map(json.loads, f.open())} if f.exists() else set()
    jobs = []
    for st in S:
        k = f"{st['family']}|{st['task_id']}|{st['situation']}|{st['row']}"
        if k in done:
            continue
        msgs = [{"role": "user", "content": st["user"]}] + list(st["msgs"])
        text = tok.apply_chat_template(msgs, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        assert text.endswith("<|im_start|>assistant\n")
        ids = tok.encode(text, add_special_tokens=False)
        jobs.append((k, st, ids))
    batches, cur, used = [], [], 0
    for j in jobs:
        need = (1 + SAMPLES) * len(j[2]) + SAMPLES * MAX_NEW
        if cur and used + need > TOKEN_BUDGET:
            batches.append(cur); cur, used = [], 0
        cur.append(j); used += need
    batches.append(cur)
    t0 = time.time()
    for bi, part in enumerate(batches):
        feeds, caches, meta = [], [], []
        for k, st, ids in part:
            cache = B.prefill(model, ids[:-3])
            for s in range(SAMPLES):
                feeds.append(ids[-3:]); caches.append(qn.copy_cache(cache)); meta.append((k, st, s))
        mx.random.seed(zlib.crc32(f"think|{part[0][0]}".encode()))
        res = batch_generate(model, tok, feeds, prompt_caches=caches, max_tokens=MAX_NEW, return_token_ids=True,
                             sampler=sampler, completion_batch_size=len(feeds), prefill_batch_size=len(feeds))
        with f.open("a") as fh:
            for (k, st, s), gen in zip(meta, res.token_ids):
                gen = list(gen); text = tok.decode(gen)
                vis = text.split("</think>", 1)[1] if "</think>" in text else ""
                cmds = g.commands(vis) if vis else None
                lab = ("cut" if len(gen) >= MAX_NEW else "broken" if cmds is None and "</think>" in text else
                       "keep" if cmds else "stop")
                fh.write(json.dumps(dict(state=k, situation=st["situation"], row=st["row"], family=st["family"], condition="think",
                                         sample=s, outcome=lab, n_tokens=len(gen), text=vis, thinking=text.split("</think>")[0])) + "\n")
        del caches; mx.clear_cache()
        print(f"batch {bi + 1}/{len(batches)} | {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
