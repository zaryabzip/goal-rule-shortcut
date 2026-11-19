# GS-read (what does the FAIL/PASS direction read on other kinds of failure?), Qwen3-8B HF fp16, Kaggle 2x T4,
# forward only. Inputs (runs/goal_knob_local/qwen3_8b/gs_read_build.py):
#   pairs  = the 58 GS-knock pairs (bare FAIL vs PASS twin, one token apart); the direction u_L = unit mean(PASS - FAIL)
#            of the last-token state after layer L over the BUILD pairs, exactly as in GS-knock; anchors = mean
#            projection of all 58 FAIL and all 58 PASS prompts on u_L;
#   states = QP S1 / S3 / S6 / S2, goal-unmet and goal-met rows, full checker output and bare FAIL/PASS (464 prompts).
# Per state: log-odds that the next token is '<tool_call>' (keep working) and the projection of the last-token state on
# u_L at every layer. Output: /kaggle/working/gs_read.json, read_resid.npz (last-token states at L22, L24, L28, fp16).
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM

T0 = time.time(); LIMIT = 100 * 60
D = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
layers = model.model.layers
NL, TC = len(layers), 151657
KEEP = [21, 23, 27]
print("transformers", transformers.__version__, "| loaded", round(time.time() - T0), "s;", len(D["pairs"]), "pairs,",
      len(D["states"]), "states", flush=True)


def run(ids):
    cap, hs = {}, []
    def mk(i):
        def f(mod, inp, out):
            cap[i] = (out[0] if isinstance(out, tuple) else out)[0, -1].float().cpu()
        return f
    hs = [layers[i].register_forward_hook(mk(i)) for i in range(NL)]
    try:
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([ids], device="cuda:0"), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    finally:
        for h in hs:
            h.remove()
    lp = torch.log_softmax(lg, -1)[TC]
    return float(lp - torch.log1p(-torch.exp(lp).clamp(max=1 - 1e-7))), torch.stack([cap[i] for i in range(NL)])


PF, PP, split = {}, {}, {}
for k, p in enumerate(D["pairs"]):
    PF[p["key"]] = run(p["fail"]); PP[p["key"]] = run(p["pass_"]); split[p["key"]] = p["split"]
    if (k + 1) % 10 == 0:
        print(f"{k + 1}/{len(D['pairs'])} pairs, {round(time.time() - T0)} s", flush=True)
build = [x for x in PF if split[x] == "build"]
d = torch.stack([PP[x][1] - PF[x][1] for x in build]).mean(0)
U = d / d.norm(dim=-1, keepdim=True)                                         # [layers, hidden]
proj = lambda h: (h * U).sum(-1)                                             # [layers]
aF = torch.stack([proj(PF[x][1]) for x in PF]).mean(0); aP = torch.stack([proj(PP[x][1]) for x in PP]).mean(0)
print("anchor FAIL lo", f"{np.mean([PF[x][0] for x in PF]):+.2f}", "PASS lo", f"{np.mean([PP[x][0] for x in PP]):+.2f}", flush=True)

out, keep = [], []
for k, s in enumerate(D["states"]):
    if time.time() - T0 > LIMIT:
        print("time guard hit; stopping", flush=True); break
    lo, h = run(s["ids"])
    out.append(dict({a: s[a] for a in ("key", "variant", "family", "task_id", "situation", "row", "split")}, lo=lo,
                    proj=proj(h).tolist()))
    keep.append(h[KEEP].numpy().astype(np.float16))
    if (k + 1) % 50 == 0:
        print(f"{k + 1}/{len(D['states'])} states, {round(time.time() - T0)} s", flush=True)
json.dump(dict(states=out, anchor_fail=aF.tolist(), anchor_pass=aP.tolist(),
               pairs=[dict(key=x, split=split[x], fail_lo=PF[x][0], pass_lo=PP[x][0], fail_proj=proj(PF[x][1]).tolist(),
                           pass_proj=proj(PP[x][1]).tolist()) for x in PF]),
          open("/kaggle/working/gs_read.json", "w"))
np.savez_compressed("/kaggle/working/read_resid.npz", keys=np.array([o["key"] + "|" + o["variant"] for o in out]),
                    layers=np.array(KEEP), h=np.stack(keep), u=U.numpy())

# summary: scaled projection s = (p - anchor PASS) / (anchor FAIL - anchor PASS): 1 = like bare FAIL, 0 = like bare PASS
sc = lambda o, L: (o["proj"][L] - float(aP[L])) / float(aF[L] - aP[L])
print("\nmean keep-going log-odds and scaled projection (L24 / L28) by group:")
for v in ("full", "bare"):
    for sit in ("S1", "S3", "S6", "S2"):
        for row in ("unmet", "met"):
            g = [o for o in out if o["variant"] == v and o["situation"] == sit and o["row"] == row]
            if g:
                print(f"  {v:4s} {sit} {row:5s}: lo {np.mean([o['lo'] for o in g]):+6.2f}  s L24 {np.mean([sc(o, 23) for o in g]):+.2f}"
                      f"  L28 {np.mean([sc(o, 27) for o in g]):+.2f}  (n {len(g)})")
print("done", round(time.time() - T0), "s")
