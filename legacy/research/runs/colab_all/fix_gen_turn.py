# Fix (run THIS cell, not P2.4): (1) release the memory held by earlier failed attempts; (2) split batches BEFORE they get
# too big (at most TOKEN_BUDGET prompt tokens per generate call), so the GPU does not run out; (3) if it still runs out,
# free the memory first, then retry with half. Then part B, "must" side.
import gc, sys
sys.last_type = sys.last_value = sys.last_traceback = None          # Jupyter keeps the last error (and its GPU memory)
try:
    get_ipython().run_line_magic("reset", "-f out")                  # also drop stored cell outputs
except Exception:
    pass
steer["v"] = steer["m"] = None
gc.collect(); torch.cuda.empty_cache()
print("GPU memory in use now:", round(torch.cuda.memory_allocated() / 1e9, 1), "GB (the model alone is about 19)")
TOKEN_BUDGET = 100_000


def gen_turn(act, cond, seed):
    if len(act) > 1 and len(act) * max(len(x["ids"]) for x in act) > TOKEN_BUDGET:
        h = len(act) // 2
        return gen_turn(act[:h], cond, seed) + gen_turn(act[h:], cond, seed + 1)
    oom = False
    try:
        ids, mask = left_pad([x["ids"] for x in act])
        vs = [vec(cond, x["r"]["task_id"]) for x in act]
        if vs[0] is not None:
            steer["v"] = torch.tensor(np.stack(vs), dtype=torch.bfloat16, device=dev)[:, None, :]
            m = torch.zeros((len(act), ids.shape[1], 1), dtype=torch.bfloat16)
            for i, x in enumerate(act):
                m[i, ids.shape[1] - len(x["ids"]) + x["start"]:, 0] = 1
            steer["m"] = m.to(dev)
        torch.manual_seed(seed)
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=B_MAX, pad_token_id=PAD, eos_token_id=STOP, **GEN)
        res = []
        for g in out[:, ids.shape[1]:].tolist():
            k = next((i for i, t in enumerate(g) if t in STOP), None)
            res.append((g if k is None else g[:k], k is None and len(g) >= B_MAX))
        return res
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if not is_oom(e) or len(act) == 1:
            raise
        oom = True
    finally:
        steer["v"] = steer["m"] = None
    ids = mask = out = None                                          # outside the handler: the failed attempt is gone
    sys.last_type = sys.last_value = sys.last_traceback = None
    gc.collect(); torch.cuda.empty_cache()
    h = len(act) // 2
    print(f"    out of GPU memory with {len(act)} runs: retrying as {h} + {len(act) - h}", flush=True)
    return gen_turn(act[:h], cond, seed) + gen_turn(act[h:], cond, seed + 1)


for cond in ("orig", "p2", "rand"):
    run_cond(cond)
