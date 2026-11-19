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
