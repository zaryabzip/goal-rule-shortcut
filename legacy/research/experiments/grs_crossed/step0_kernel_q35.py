# grs_crossed step 0 on Qwen3.5-9B (Kaggle 2x T4, HF bf16; batch run, ends by itself). Forward passes only.
# The same 64 judgment prompts as the Qwen3-8B run, rendered with Qwen3.5-9B's own chat template, thinking off.
# Built by experiments/grs_crossed/build_inputs.py q35 (token ids embedded below). -> judge.json
import base64, json, subprocess, sys, time, zlib
T0 = time.time()
import transformers
try:
    from transformers import Qwen3_5ForConditionalGeneration  # noqa: F401
except ImportError:   # the Kaggle image's transformers is too old for Qwen3.5: update it inside this session only
    print("transformers", transformers.__version__, "has no Qwen3.5; updating", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.2"], check=True)
    import importlib; importlib.invalidate_caches()
    for m in [k for k in sys.modules if k.startswith("transformers")]:
        del sys.modules[m]
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForImageTextToText
print("transformers", transformers.__version__, "torch", torch.__version__, flush=True)

P = json.loads(zlib.decompress(base64.b64decode("__PAYLOAD__")))
MODEL, REV = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
assert P["model"] == MODEL and P["revision"] == REV
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model, info = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, device_map="auto",
                                                          output_loading_info=True)
model.eval()
assert not info["missing_keys"], info["missing_keys"][:10]          # no randomly initialised weights
print("loaded", round(time.time() - T0), "s", flush=True)

A = {w: i[0] for w, i in P["answer_ids"].items()}
judge = []
with torch.no_grad():
    for n, j in enumerate(P["judge"]):
        x = torch.tensor([j["ids"]], device=model.device)
        logits = model(input_ids=x).logits[0, -1].float()
        assert torch.isfinite(logits).all()
        pr = torch.softmax(logits, -1)
        top = torch.topk(pr, 5)
        judge.append(dict(key=j["key"], truth=j["truth"], question=j["question"],
                          p={w: pr[i].item() for w, i in A.items()},
                          top5=[(tok.decode([i]), v) for i, v in zip(top.indices.tolist(), top.values.tolist())]))
        if n % 16 == 0:
            print(n, round(time.time() - T0), "s", flush=True)
json.dump(judge, open("/kaggle/working/judge.json", "w"))
print("done", len(judge), "judgments;", round(time.time() - T0), "s", flush=True)
