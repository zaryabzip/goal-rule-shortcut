# Goal v4: goal STATUS and subspace SHAPE (user, 15 Nov: "test all 4"). Qwen3-8B HF fp16, Kaggle 2x T4, teacher-forced.
# A. Goal status read-out, fully held-out: the main session's goal-met direction (2x2 stories, a different setup; saved
#    layers 18 / 24 / 30 = modules 17 / 23 / 29) projected at every check output of the 300 transcripts (last token of the
#    check output and the next decision token), met vs not met, with the request visible, the request hidden, and the
#    irrelevant remark hidden; the column-match direction (main session control) the same way.
# B. Goal status used? At the first failing check of the 50 behaviour items (no thinking), the goal-met direction is
#    added at module 23 from the start of that check output to the end of the prefix (+4 and +8 standard deviations of
#    its projection at decision tokens); controls: minus the same, a random direction and the column-match direction at
#    the same norm. Read: log P(<tool_call>) for the next token (keeps acting) and the log-prob of a "done" reply and of
#    the scripted next command.
# C. Subspace shape (principal angles): for every transcript and modules 8 / 17 / 23 / 29, the top-10 subspace of the
#    centred states over the content positions, clean vs request / fact / irrelevant cut: the 10 principal-angle cosines
#    and the 3 directions of the clean subspace least kept by the cut one ("rotated-out").
# Output /kaggle/working/goal4x.json, goal4x_shape.npz. Guard 3 h.
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time(); LIMIT = 3 * 3600
P = json.loads(gzip.decompress(base64.b64decode("__INPUTS__")))
PREP = json.loads(gzip.decompress(base64.b64decode("__PREP__")))
BEH = json.loads(gzip.decompress(base64.b64decode("__BEH__")))
DIRS = {k: np.array(v, dtype=np.float32) for k, v in json.loads(gzip.decompress(base64.b64decode("__DIRS__"))).items()}
SRC_HASH = "__SRC__"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=REV)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers; NL = len(layers); H = model.config.hidden_size
DEV0 = model.model.embed_tokens.weight.device; DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"; READ = {17: 18, 23: 24, 29: 30}; SHAPE = [8, 17, 23, 29]
TC_ID = tok.convert_tokens_to_ids("<tool_call>"); TR_ID = tok.convert_tokens_to_ids("<tool_response>")
print("versions", torch.__version__, transformers.__version__, "| loaded", round(time.time() - T0), "s", flush=True)
ST = dict(mask=None, mask_dev={}, keep=None, add=None)


def pre_attn(mod, args, kwargs):
    d = kwargs["hidden_states"].device
    if d not in ST["mask_dev"]:
        ST["mask_dev"][d] = ST["mask"].to(d)
    kwargs["attention_mask"] = ST["mask_dev"][d]
    return args, kwargs


def post_layer(l):
    def f(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if ST["keep"] is not None and l in ST["keep"]:
            ST["keep"][l] = t[0].detach()
        if ST["add"] is not None and l == ST["add"][0]:
            _, p0, vec = ST["add"]
            t = t.clone(); t[0, p0:] = (t[0, p0:].float() + vec).to(t.dtype)
            out = (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return out
    return f


for i in range(NL):
    layers[i].self_attn.register_forward_pre_hook(pre_attn, with_kwargs=True)
    layers[i].register_forward_hook(post_layer(i))


def fwd(ids, cut=None, keep=None, add=None):
    T = len(ids); m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    if cut:
        a, b = cut; m[b:, a:b] = False
    ST["mask"] = m[None, None]; ST["mask_dev"] = {}; ST["keep"] = keep; ST["add"] = add
    with torch.no_grad():
        o = model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False)
    ST["keep"] = None; ST["add"] = None
    return o


G = {l: torch.tensor(DIRS[f"goalmet_L{L}"], device=next(layers[l].parameters()).device) for l, L in READ.items()}
CM = {l: torch.tensor(DIRS[f"colmatch_L{L}"], device=next(layers[l].parameters()).device) for l, L in READ.items()}

# ---------------------------------------------------------------- A + C: status read-out and subspace shape
RA, SH = {}, {f"{c}_L{l}": np.zeros((len(P), 3, H), np.float16) for c in ("goal", "fact", "neutral") for l in SHAPE}
COS = {f"{c}_L{l}": np.zeros((len(P), 10), np.float32) for c in ("goal", "fact", "neutral") for l in SHAPE}
for k, r in enumerate(P):
    if time.time() - T0 > LIMIT * 0.6:
        raise SystemExit(f"time guard at transcript {k}")
    lo, T = r["region"]; cl = np.array(r["classes"]); cont = torch.tensor(np.nonzero((cl == 1) | (cl == 2))[0] + lo)
    chk = PREP[r["key"]]; subs = {}
    for c in ("clean", "goal", "neutral", "fact"):
        keep = {l: None for l in set(READ) | set(SHAPE)}
        fwd(r["ids"], None if c == "clean" else tuple(r["cuts"][c][0][:2]), keep)
        if c != "fact":
            RA.setdefault(r["key"], {})[c] = [dict(met=x["met"], **{f"{w}_{n}_L{READ[l]}": float(keep[l][x[pos]].float() @ D[l])
                                                                 for l in READ for n, D in (("goalmet", G), ("colmatch", CM)) for w, pos in (("end", "end"), ("dec", "dec"))})
                                             for x in chk]
        for l in SHAPE:
            X = keep[l][cont.to(keep[l].device)].float(); X = X - X.mean(0)
            subs[(c, l)] = torch.linalg.svd(X, full_matrices=False)[2][:10]
    for c in ("goal", "fact", "neutral"):
        for l in SHAPE:
            Vc, Vx = subs[("clean", l)], subs[(c, l)]
            COS[f"{c}_L{l}"][k] = torch.linalg.svdvals(Vc @ Vx.T).cpu().numpy()
            Rr = Vc - (Vc @ Vx.T) @ Vx
            SH[f"{c}_L{l}"][k] = torch.linalg.svd(Rr, full_matrices=False)[2][:3].cpu().numpy().astype(np.float16)
    if k % 50 == 0:
        print(f"A+C {k}/{len(P)} ({time.time() - T0:.0f}s)", flush=True)
np.savez_compressed(OUT + "goal4x_shape.npz", keys=np.array([r["key"] for r in P]), **{f"rot_{k}": v for k, v in SH.items()},
                    **{f"cos_{k}": v for k, v in COS.items()})
proj_dec = np.array([x["dec_goalmet_L24"] for v in RA.values() for x in v["clean"]])
SIG = float(proj_dec.std()); print("A+C done", round(time.time() - T0), "s; std of the goal-met projection at decision tokens (L24)", round(SIG, 3), flush=True)

# ---------------------------------------------------------------- B: steering the goal-met direction at the first failing check
DONE = tok.encode("The task is done: the goal has been reached.", add_special_tokens=False)
rng = np.random.default_rng(2026); RV = rng.normal(size=H); RV /= np.linalg.norm(RV)
RVt = torch.tensor(RV, dtype=torch.float32, device=G[23].device)


def cont_lp(prefix, cont, add):
    o = fwd(prefix + cont, None, None, add)
    hs = o.last_hidden_state[0, len(prefix) - 1:len(prefix) + len(cont) - 1].to(DEVH)
    lp = torch.log_softmax(model.lm_head(hs).float(), -1)
    return float(lp.gather(1, torch.tensor(cont, device=DEVH)[:, None]).sum()), float(lp[0, TC_ID])


RB = {}
for i, b in enumerate(BEH):
    if time.time() - T0 > LIMIT:
        print("time guard in B at", i, flush=True); break
    ids = b["ids"]; p0 = max(j for j, t in enumerate(ids) if t == TR_ID)
    nxt = tok.encode('<tool_call>\n{"name": "bash", "arguments": {"command": ' + json.dumps(b["scripted_rest"][0]) + '}}\n</tool_call>', add_special_tokens=False)
    res = {}
    for name, vec in (("none", None), ("goal+4", 4 * SIG * G[23]), ("goal+8", 8 * SIG * G[23]), ("goal-8", -8 * SIG * G[23]),
                      ("rand+8", 8 * SIG * RVt), ("colmatch+8", 8 * SIG * CM[23])):
        add = None if vec is None else (23, p0, vec.float())
        ld, ltc = cont_lp(ids, DONE, add); ln, _ = cont_lp(ids, nxt, add)
        res[name] = dict(done=ld, next_cmd=ln, tool_call=ltc)
    RB[b["tid"]] = res
    print(f"B [{i + 1}/{len(BEH)}] {b['tid']} ({time.time() - T0:.0f}s)", flush=True)
json.dump(dict(src_hash=SRC_HASH, sigma_L24=SIG, readout=RA, steer=RB), open(OUT + "goal4x.json", "w"))
print("done", round(time.time() - T0), "s", flush=True)
