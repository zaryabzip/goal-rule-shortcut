# P1.3 (fixed): Part A. vLLM's worker re-imports the script, so all work sits under a main guard.
json.dump({"states": DATA["A"], "n": N_A, "sampling": SAMPLING}, open(f"{LOCAL}/A_states.json", "w"))
open(f"{LOCAL}/part_a.py", "w").write(r'''
import json, os, sys, time, zlib


def main():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    model, rev, out = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = json.load(open(sys.argv[4]))
    done = set()
    if os.path.exists(out):
        for l in open(out):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
    todo = [s for s in cfg["states"] if s["id"] not in done]
    print(model, len(done), "done,", len(todo), "to do", flush=True)
    if not todo:
        return
    llm = LLM(model=model, revision=rev, dtype="bfloat16", max_model_len=24576, gpu_memory_utilization=0.88, max_num_seqs=48,
              seed=0, limit_mm_per_prompt={"image": 0, "video": 0}, enable_prefix_caching=False, generation_config="vllm")
    tok = llm.get_tokenizer()
    stops = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    t0 = time.time()
    for c in range(0, len(todo), 48):
        batch = todo[c:c + 48]
        ps = [SamplingParams(n=cfg["n"], max_tokens=s["max_tokens"], stop_token_ids=stops, skip_special_tokens=False,
                             seed=zlib.crc32(s["id"].encode()) % 2 ** 31, **cfg["sampling"]) for s in batch]
        res = llm.generate([TokensPrompt(prompt_token_ids=s["ids"]) for s in batch], ps, use_tqdm=False)
        with open(out, "a") as f:
            for s, r in zip(batch, res):
                assert list(r.prompt_token_ids) == s["ids"], "outputs out of order"
                f.write(json.dumps(dict(id=s["id"], texts=[o.text for o in r.outputs], n_tokens=[len(o.token_ids) for o in r.outputs],
                                        finish=[o.finish_reason for o in r.outputs])) + "\n")
        print(f"{c + len(batch)}/{len(todo)} states, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
''')
for name, m, rev in (("A_instruct.jsonl", INSTRUCT, INSTRUCT_REV), ("A_base.jsonl", BASE, BASE_REV)):
    pull(name)
    run_live([sys.executable, f"{LOCAL}/part_a.py", m, rev, f"{LOCAL}/{name}", f"{LOCAL}/A_states.json"])
    push_out(name)
A = {n: read_jsonl(f"{LOCAL}/{n}") for n in ("A_instruct.jsonl", "A_base.jsonl")}
print({n: len(v) for n, v in A.items()}, "states saved (of", len(DATA["A"]), ")")
for n, v in A.items():
    texts = [t for x in v for t in x["texts"]]
    print(n, "share of samples with a tool call:", round(sum("<tool_call>" in t for t in texts) / max(1, len(texts)), 3))
