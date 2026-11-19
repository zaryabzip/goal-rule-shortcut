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
