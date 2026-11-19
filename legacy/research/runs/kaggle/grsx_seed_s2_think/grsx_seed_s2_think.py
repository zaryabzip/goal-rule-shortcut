# grs_crossed step 0 with thinking on (Kaggle 2x T4; batch run, ends by itself). The same 64 judgment prompts, rendered
# with thinking on. The model thinks, then answers; the answer after </think> is parsed for yes/no. -> judge.json
# Sampling pinned (Qwen3 model card, thinking mode): T 0.6, top-k 20, top-p 0.95; one sample per prompt; 4096 new tokens.
# Built by experiments/grs_crossed/build_inputs.py [q35] think (token ids embedded below).
import base64, json, re, subprocess, sys, time, zlib
T0 = time.time()
P = json.loads(zlib.decompress(base64.b64decode("eNrtnMluG0cQhl9lwLPidHX1mkuQIOcAQU5BYAgUOZblSByHi2TB9runq2bR0BRpRd4k+b8MZ3rv6qrqjzXL28lFM6/PJz9Vkz+u6sWPcuAf0q+To2qyrC/PVmfNQjJPckjJhnmeuTCfBxPCnEyupyezYL2nlOZ1JktJ6m0WZ+tVqfT383LxajM/reXi7eSf+lqamk/X0+MX5vjSvPvzXUk7XtX14t3rZiV1z+ZakzwF546qlF06qiiXgy2/nHz5sZHKIZApKZbLOQUqBZL1R5WLoZwZPqp8dOWUqeTHmHLJkqZsLGdEWbIsl3NOtm/MSwOccuzKRiv5Nlipl2I5cij1yGfpjly0w4XVVlMsQ84ul3QvDdo4FGBtNRPLLOQYk6SyzCHIqZMCo2vN95ZKW0Xa4/IuWArjCi4kNy4QonRsgxP5eBk9WxkOG9cJoMxcyllrVAwiNqMTEMF6L+fGBd8PiGMKWyPamUI0ZmsKTJm3avggC3WgiUzx0Jxi8sM0ZEmLWJOOWJeQvOvnrvPTeo4T9x0Tu3Ish9K+ZxmPvVk8YlEE64IUTFJEV77VKulMpaPytNmrvjGPdSS1iiK95Rh7ZVHpiiL72P2m25RkKJFTryGjBVeFU4UgclkswkhSpygczbigJVEMH0wSCRonE2WyOYz6F8PyXW+DlakmS0oyOvIomuKslZ6yEYEa26kOm6hm5XtZtRMSMakBkvflOMopy9CfMlOUIqwNeFkKkZaVVW8N03m1d+dNbMuR8Tq44lu2hpGK+Q3NquSdD12V26YYo8k0Stsv8VtNbCzqHYVuq0TVYh+cvbO0JSX02daIpUbK/cgiqz9S+bfFgw1mq4iLzrtBOuoXtc3wzaQQpAZFNUId5ydIxFsdoBVPQDGpW/YfyCWJq1Nzi07tXJyXFivDFhsT87W01UC2op07DXBI4j+0FZFglLnqrDjkKCpGbB6GgDkY6mfwCQJm2xpua6yd9fTaJi5uyMy9aT0ILSsbmRQO7sAUQs775yCMEGjbxd1Pjh+Xxk2dkJNOVE5lZOrIyh6Qu0QiWdVAsht5Lwpns9lebJl9oSyRYE7sOt7Jxt7J9QmPrZeb9UvBsOtagevfTb1ad5D329m8um421Wm9rtYv62qxuTiplytNe7VZraurZbOuq5PrallP52eL06p+87qerev5s/Wb9c/VL4vVVb2sSstVs6wWzbPJ+6PqI9y3qE/BfeA+cB+4D9wH7gP3gfueMPcVxHPxI+QnPnjb/X1G6ls0+6BvNj2fbc6nhe8OoN+LZXNRrTbLy/r62Wx1+b+Rb9ZcvN4UXkS4D9gH7AP2AfuAfcA+YN9BIZANIXdDNroNt7r23Yfw9sPcV4rgDTiHKB5wDjgHnAPOAeeAc8C5x4dz3zwyd+B+7BcPzTVXCzyFB44Dx4HjwHHbHPe9YZtTPeJ2Yak9HQomSWmJjpz0TF6sm4u/V8+WxXW1/PaBkMSqQ1BbFBNxBfW2EdG5LNpWHIqOX4bjyKq2SR2vbsE42UFI3ZD3SSkitkofWuOUc0U+acq3U7CqnmJMhQRTR5Saq7zIMr8o27ztx5fb/V56jwqh2qAW1HbahUlBZaSW9dTJdR+04S40nj58dKHLAXcRtgTuAneBu8Bd4C5wF7gL3MVDl08wtIunLsG74F3wLngXvAveBe+Cd/G06SMM2eJpU2AsMBYYC4wFxgJjgbHAWDxl+8BDsbNGsBdfuwTBgmAfNsEWSZpdgm1THel9LKcWpO7JpZs98jZCdcnJ/3VnZDms4X7jSLKfd5Tm005TwgXZdgPYRWS5y9Yhcta//F4adcVDxCf+8lRS0Y9epqLIYatK8Or7WNUmDh0XmmG8W3XXd6u8YY93q0QjuTUoax7aPfjxyPo762Pfhc9YfuGw5D6kQ1ASSAekA9IB6YB0QDog3SNFujtH6EZO7oF9n/K8Ob0nyOFBScAcYA4wB5gDzAHmAHP3udk6ciHffXDuaz8yeAjpEJ8D0gHpgHRAOiAdkA5I9xiR7hsH5z7Lw3P3i87hC5XAOGAcMA4YdxjjQG2774lY9uRuwbguPQbWXKO1brb90aDHQoxZG7MsniHqSHjwAORC7K99UHtj3+9MT54H9zATbtoi1PelQ334pCP4EHwIPgQfgg/Bh+BD8CHihvj8IdgQbAg2BBuCDcGGYEPcUEbg8DAgIngIQAQgAhABiABEACIAEYD41COH0ttUk49b6nurfRb6yyGz5P7VXTrv5LLgarmy5K1c/d5eRc/P37//D01/538=")))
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
