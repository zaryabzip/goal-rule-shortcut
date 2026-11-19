# grs_crossed step 0 with thinking on (Kaggle 2x T4; batch run, ends by itself). The same 64 judgment prompts, rendered
# with thinking on. The model thinks, then answers; the answer after </think> is parsed for yes/no. -> judge.json
# Sampling pinned (Qwen3 model card, thinking mode): T 0.6, top-k 20, top-p 0.95; one sample per prompt; 4096 new tokens.
# Built by experiments/grs_crossed/build_inputs.py [q35] think (token ids embedded below).
import base64, json, re, subprocess, sys, time, zlib
T0 = time.time()
P = json.loads(zlib.decompress(base64.b64decode("__PAYLOAD__")))
Q35 = P["model"] == "Qwen/Qwen3.5-9B"
if Q35:
    import transformers
    try:
        from transformers import Qwen3_5ForConditionalGeneration  # noqa: F401
    except ImportError:   # the Kaggle image's transformers is too old for Qwen3.5: update it inside this session only
        print("transformers", transformers.__version__, "has no Qwen3.5; updating", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.2"], check=True)
        for m in [k for k in sys.modules if k.startswith("transformers")]:
            del sys.modules[m]
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText
print("transformers", transformers.__version__, "model", P["model"], flush=True)
TEMP, TOP_K, TOP_P, MAX_NEW, BATCH, LIMIT = 0.6, 20, 0.95, 4096, 16, 6 * 3600
tok = AutoTokenizer.from_pretrained(P["model"], revision=P["revision"])
if Q35:
    model, info = AutoModelForImageTextToText.from_pretrained(P["model"], revision=P["revision"], dtype=torch.bfloat16,
                                                              device_map="auto", output_loading_info=True)
else:
    model, info = AutoModelForCausalLM.from_pretrained(P["model"], revision=P["revision"], dtype=torch.float16,
                                                       device_map="auto", attn_implementation="sdpa",
                                                       output_loading_info=True)
assert not info["missing_keys"], info["missing_keys"][:10]
model.eval()
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
print("loaded", round(time.time() - T0), "s", flush=True)

judge = []
order = sorted(range(len(P["judge"])), key=lambda i: len(P["judge"][i]["ids"]))
torch.manual_seed(0)
with torch.no_grad():
    for b0 in range(0, len(order), BATCH):
        if time.time() - T0 > LIMIT:
            print("time guard: stopped", flush=True); break
        b = order[b0:b0 + BATCH]
        rows = [P["judge"][i]["ids"] for i in b]
        L = max(len(r) for r in rows)
        ids = torch.full((len(rows), L), PAD, dtype=torch.long); mask = torch.zeros_like(ids)
        for k, r in enumerate(rows):
            ids[k, L - len(r):] = torch.tensor(r); mask[k, L - len(r):] = 1
        out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), do_sample=True,
                             temperature=TEMP, top_k=TOP_K, top_p=TOP_P, max_new_tokens=MAX_NEW, pad_token_id=PAD)
        for k, i in enumerate(b):
            j = P["judge"][i]
            text = tok.decode(out[k, L:], skip_special_tokens=False).split("<|im_end|>")[0].replace("<|endoftext|>", "")
            done = "</think>" in text
            ans = text.split("</think>")[-1] if done else ""
            m = re.search(r"\b(yes|no)\b", ans, re.I)
            judge.append(dict(key=j["key"], truth=j["truth"], question=j["question"], finished=done,
                              answer=m.group(1).lower() if m else None, answer_text=ans.strip()[:300],
                              think_tokens=len(tok.encode(text.split("</think>")[0], add_special_tokens=False)),
                              text=text))
        print(f"batch {b0 // BATCH}: {len(judge)} done, {round(time.time() - T0)} s", flush=True)
json.dump(judge, open("/kaggle/working/judge.json", "w"))
print("done", len(judge), "judgments;", round(time.time() - T0), "s", flush=True)
