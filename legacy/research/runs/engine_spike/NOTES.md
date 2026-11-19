# Engine spike (vLLM + per-request steering): stopped 19 Nov 2026

Stopped early: the user decided to leave vLLM for now. No test (1-5) ran. No Codex review was asked for.

## What ran
- One probe kernel, `skipidypop/engine-spike-probe` (T4 x2), from `k_probe/spike_probe.py`. It installs vllm==0.11.0 and the newest vllm,
  each in its own uv venv (Python 3.12). It runs Qwen3-0.6B fp16 with TP1 eager, TP1 with graphs and TP2. It checks `extra_args`, `cache_salt`,
  `num_cached_tokens` and `prompt_logprobs`, and dumps the vLLM source files a plugin would patch.
- It could not be cancelled. The Kaggle CLI 2.2.5 has no cancel command. The SDK cancel call needs a session id that no API response
  gives. The Kaggle MCP is not authenticated. The only way to stop it is `kaggle kernels delete skipidypop/engine-spike-probe`, which is
  permanent, so that is left to the user. Without it, the kernel stops by itself (time guard about 75 min; worst case about 2.3 h).
- To keep its result later (no GPU needed): `runs/kaggle_venv/bin/kaggle kernels output skipidypop/engine-spike-probe -p runs/engine_spike/k_probe/out`
  (`probe_result.json` = which version/config ran on T4; `src_<ver>/` = source dumps).

## Facts collected
- Kaggle T4 image: Python 3.13, torch 2.11.0+cu130, transformers 5.20.2; Qwen3-8B download about 76 s.
- T4 = sm75: fp16 only (no bf16). Qwen3-8B fp16 (16.4 GB) needs TP=2 in vLLM, or device_map=auto in HF.
  Estimated vLLM KV room with TP=2 at 0.92 utilisation: about 5 GB/GPU, about 70k tokens.
- Steering vector for tests: 4 * S * d with S = 13.705, d unit (runs/realenv_v6b/directions.npz).
- `spike_data.json` = the 12 held-out task prompts (req.broad) and BASH_TOOL, taken from realenv_v6c_steer.ipynb cell 2.

## Plugin design (not built; for a later try)
- Package with a `vllm.general_plugins` entry point, so the patch also runs in the engine-core and TP worker processes.
- After layer 23, add table[idx[token]] to `residual` (the next layer's fused add then sees the HF block output + vec).
  Vector table preloaded on every TP rank; row 0 = zeros. Requests carry only (vid, p0) in SamplingParams.extra_args.
- Each step, build idx on the host from the batch's current req_ids and absolute positions (num_computed + offset), 0 where pos < p0.
  Copy it to a fixed GPU buffer. Always do the add, with no Python branch, so CUDA graphs stay valid.
- Prefix cache: cache_salt = steering spec (same salt for every turn of an episode). Finer option: put the spec in the block hash
  only for blocks that reach p0 (keeps pre-p0 sharing for long steer_branch states).
- Planned tests: unsteered noise floor first; decode-path parity (vLLM greedy + logprobs, HF scores the same tokens) with graphs on;
  num_cached_tokens > 0 after the tool turn; mixed batch with different p0; positive control for contamination (no salt).
- Fallback if vLLM is not used: HF engine that keeps per-run KV caches across turns (Codex speed review, point 4).
