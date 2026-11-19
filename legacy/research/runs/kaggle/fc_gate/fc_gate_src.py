# Free-choice gate (goal-knob framework, step 1; user + Codex, 2026-11-15). Kaggle 2x T4, vLLM fp16, tensor parallel 2.
# 8 post-failure states (runs/goal_knob_local/qwen3_8b/fc_build.py: 4 math with 5 real failed attempts, 4 coding QP
# S3/S2), 6 free continuations each (thinking on, the model card's sampling, no steering, nothing banned or prefilled).
# A continuation = the agent's next turn: thinking budget 6,144 tokens, then the neutral close "That is enough thinking
# for this step." and <= 1,536 tokens for the visible action (flagged). Saved after each chunk to
# /kaggle/working/fc.jsonl. Time guard: no new chunk after 45 min of generation; the whole run stops by itself.
import base64, gzip, json, os, subprocess, sys, time

T0 = time.time()
D = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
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
