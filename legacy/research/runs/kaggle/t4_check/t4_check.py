# T4 check: GPUs, library versions, Qwen3-8B download time (no model run).
import subprocess, time, importlib
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
for m in ("torch", "transformers", "accelerate"):
    try:
        print(m, importlib.import_module(m).__version__)
    except Exception as e:
        print(m, "missing", e)
t0 = time.time()
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3-8B", allow_patterns=["*.json", "*.safetensors", "*.txt"])
print("download s", round(time.time() - t0), p)
print(subprocess.run(["du", "-sh", p], capture_output=True, text=True).stdout)
