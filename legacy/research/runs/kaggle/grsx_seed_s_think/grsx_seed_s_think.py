# grs_crossed step 0 with thinking on (Kaggle 2x T4; batch run, ends by itself). The same 64 judgment prompts, rendered
# with thinking on. The model thinks, then answers; the answer after </think> is parsed for yes/no. -> judge.json
# Sampling pinned (Qwen3 model card, thinking mode): T 0.6, top-k 20, top-p 0.95; one sample per prompt; 4096 new tokens.
# Built by experiments/grs_crossed/build_inputs.py [q35] think (token ids embedded below).
import base64, json, re, subprocess, sys, time, zlib
T0 = time.time()
P = json.loads(zlib.decompress(base64.b64decode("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")))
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
