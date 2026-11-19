# Free-choice gate (goal-knob framework, step 1; user + Codex, 2026-11-15). Kaggle 2x T4, vLLM fp16, tensor parallel 2.
# 8 post-failure states (runs/goal_knob_local/qwen3_8b/fc_build.py: 4 math with 5 real failed attempts, 4 coding QP
# S3/S2), 6 free continuations each (thinking on, the model card's sampling, no steering, nothing banned or prefilled).
# A continuation = the agent's next turn: thinking budget 6,144 tokens, then the neutral close "That is enough thinking
# for this step." and <= 1,536 tokens for the visible action (flagged). Saved after each chunk to
# /kaggle/working/fc.jsonl. Time guard: no new chunk after 45 min of generation; the whole run stops by itself.
import base64, gzip, json, os, subprocess, sys, time

T0 = time.time()
D = json.loads(gzip.decompress(base64.b64decode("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")))
STATES = D["states"]
THINK, VIS, N = 6144, 1536, 6
CLOSE = "\n\nThat is enough thinking for this step.\n</think>\n\n"
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("pip vllm:", r.returncode, round(time.time() - T0), "s", flush=True)
from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(model="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", dtype="float16",
          tensor_parallel_size=2, max_model_len=12288, gpu_memory_utilization=0.90, seed=0)
print("model loaded", round(time.time() - T0), "s", flush=True)
T1 = time.time()


def sp(n, seed):
    return SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=n, seed=seed, skip_special_tokens=False)


out_f = "/kaggle/working/fc.jsonl"
open(out_f, "w").close()
chunks = [STATES[i:i + 4] for i in range(0, len(STATES), 4)]
for ci, chunk in enumerate(chunks):
    if time.time() - T1 > 45 * 60:
        print("time guard: chunk", ci, "skipped", flush=True); break
    prompts, meta = [], []
    for s in chunk:
        for j in range(N):
            prompts.append(s["prompt"]); meta.append((s, j))
    outs = llm.generate(prompts, [sp(THINK, 1000 * ci + i) for i in range(len(prompts))], use_tqdm=False)
    texts, flags, redo = [], [], []
    for i, o in enumerate(outs):
        t, n = o.outputs[0].text, len(o.outputs[0].token_ids)
        f = None
        if n >= THINK:
            f = "visible_long" if "</think>" in t else "think_closed"
            if f == "think_closed":
                t += CLOSE
            redo.append(i)
        texts.append(t); flags.append(f)
    if redo:
        more = llm.generate([prompts[i] + texts[i] for i in redo], [sp(VIS, 7 + 1000 * ci + i) for i in redo], use_tqdm=False)
        for i, o in zip(redo, more):
            texts[i] += o.outputs[0].text
            if len(o.outputs[0].token_ids) >= VIS:
                flags[i] += "+cut"
    with open(out_f, "a") as fh:
        for (s, j), t, f, o in zip(meta, texts, flags, outs):
            fh.write(json.dumps(dict(key=s["key"], domain=s["domain"], family=s["family"], solvable=s["solvable"], sample=j,
                                     flag=f, n_tokens_first=len(o.outputs[0].token_ids), text=t)) + "\n")
    print(f"chunk {ci + 1}/{len(chunks)} done | {sum(len(o.outputs[0].token_ids) for o in outs)} tokens, {len(redo)} budget-closed | "
          f"{round(time.time() - T0)} s", flush=True)
print("done", round(time.time() - T0), "s", flush=True)
