# Engine spike, probe: does vLLM run on Kaggle T4 (sm75)? Which attention backend? Dump the source files the steering plugin
# must patch. Two candidate versions, each in its own uv venv (Python 3.12) under /tmp (not saved as output).
import os, subprocess, sys, time, json, textwrap
T0 = time.time()
OUT = "/kaggle/working/"
LIMIT = 75 * 60


def sh(cmd, timeout=1800):
    t = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    print(f"$ {cmd}  [{time.time() - t:.0f}s rc={p.returncode}]\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}", flush=True)
    return p


sh("nvidia-smi; python -V; df -h /tmp /kaggle/working | cat")
sh("pip install -q uv")
TEST = textwrap.dedent(r'''
import sys, time, json, os, importlib.metadata as md
tp = int(sys.argv[1]); eager = sys.argv[2] == "1"
t0 = time.time()
import torch, vllm
from vllm import LLM, SamplingParams
print("versions", md.version("vllm"), torch.__version__, md.version("transformers"), flush=True)
print("extra_args" in SamplingParams.__dataclass_fields__ if hasattr(SamplingParams, "__dataclass_fields__") else "no dc fields",
      [f for f in getattr(SamplingParams, "__struct_fields__", [])][:60], flush=True)
llm = LLM("Qwen/Qwen3-0.6B", dtype="float16", tensor_parallel_size=tp, gpu_memory_utilization=0.45, max_model_len=4096,
          enforce_eager=eager, enable_prefix_caching=True, disable_custom_all_reduce=True)
print("load s", round(time.time() - t0), flush=True)
sp = SamplingParams(temperature=0, max_tokens=64, logprobs=5, extra_args={"steer": {"vid": 1, "p0": 3}})
ids = list(range(1000, 1300))
t1 = time.time()
outs = llm.generate([{"prompt_token_ids": ids}, {"prompt_token_ids": ids + [7, 8, 9], "cache_salt": "x"}], sp)
print("gen s", round(time.time() - t1, 2), [o.outputs[0].token_ids[:8] for o in outs], [getattr(o, "num_cached_tokens", "na") for o in outs], flush=True)
outs = llm.generate([{"prompt_token_ids": ids + [5]}], sp)
print("cached tokens on reuse", [getattr(o, "num_cached_tokens", "na") for o in outs], flush=True)
sp2 = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=3)
o = llm.generate([{"prompt_token_ids": ids[:20]}], sp2)[0]
print("prompt_logprobs ok", len(o.prompt_logprobs), list(o.prompt_logprobs[1].items())[:2], flush=True)
t2 = time.time()
o = llm.generate([{"prompt_token_ids": ids}] * 16, SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=256, ignore_eos=True))
dt = time.time() - t2
print(f"decode 16x256: {dt:.1f}s  {16 * 256 / dt:.0f} tok/s", flush=True)
print("PROBE_OK", flush=True)
''')
open("/tmp/vtest.py", "w").write(TEST)
FILES = ["model_executor/models/qwen3.py", "model_executor/models/qwen2.py", "model_executor/models/llama.py",
         "v1/worker/gpu_model_runner.py", "v1/worker/gpu_input_batch.py", "v1/core/kv_cache_utils.py", "v1/request.py",
         "sampling_params.py", "plugins/__init__.py", "v1/core/kv_cache_manager.py", "v1/core/sched/output.py",
         "v1/worker/gpu_worker.py", "model_executor/layers/layernorm.py", "inputs/data.py", "outputs.py", "forward_context.py",
         "v1/core/single_type_kv_cache_manager.py", "v1/core/block_pool.py", "compilation/decorators.py", "attention/selector.py",
         "platforms/cuda.py", "model_executor/models/registry.py", "v1/engine/core.py"]
res = {}
for tag, spec in (("A", "vllm==0.11.0"), ("B", "vllm")):
    if time.time() - T0 > LIMIT:
        break
    vd = f"/tmp/v{tag}"
    sh(f"uv venv {vd} --python 3.12 -q")
    p = sh(f"uv pip install --python {vd}/bin/python '{spec}' 2>&1 | tail -5", timeout=1500)
    py = f"{vd}/bin/python"
    ver = sh(f"{py} -c 'import importlib.metadata as m; print(m.version(\"vllm\"))'").stdout.strip()
    res[tag] = dict(spec=spec, version=ver)
    if not ver:
        continue
    root = sh(f"{py} -c 'import vllm, os; print(os.path.dirname(vllm.__file__))'").stdout.strip()
    sd = OUT + f"src_{ver}/"
    os.makedirs(sd, exist_ok=True)
    for f in FILES:
        if os.path.exists(f"{root}/{f}"):
            os.makedirs(os.path.dirname(sd + f), exist_ok=True)
            sh(f"cp {root}/{f} {sd}{f}")
    sh(f"grep -rIl -iE 'steer|control_vector' {root} | head -40")
    sh(f"ls {root}/v1/attention/backends/ {root}/attention/backends/ 2>/dev/null | cat")
    for tp, eager in ((1, 1), (1, 0), (2, 0)):
        if time.time() - T0 > LIMIT:
            break
        p = sh(f"cd /tmp && timeout 900 {py} /tmp/vtest.py {tp} {eager} 2>&1 | grep -vE 'it/s\\]|Processed prompts' | tail -60", timeout=960)
        ok = "PROBE_OK" in p.stdout
        res[tag][f"tp{tp}_eager{eager}"] = ok
        print("RESULT", tag, ver, tp, eager, ok, flush=True)
    json.dump(res, open(OUT + "probe_result.json", "w"), indent=1)
json.dump(res, open(OUT + "probe_result.json", "w"), indent=1)
print("DONE", res, round(time.time() - T0), "s", flush=True)
