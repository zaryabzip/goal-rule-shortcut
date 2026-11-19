"""Pack the heads double-dissociation kernel -> runs/standing_signal/kaggle/goal4h2/. Head sets from the goal4s attention pass,
ranked per held-out domain on the other four domains (no held-out data used)."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
runs = json.loads((D / "sae4_inputs.json").read_text())
beh = json.loads((D / "goal4_beh.json").read_text())
order = {b["tid"]: b["order"] for b in beh}
sel = [r for r in runs if r["order"] == order[r["family"]]]
Z = np.load(D / "goal4s_out/goal4s_foot.npz"); tasks = [tuple(t.split("|")) for t in Z["tasks"]]
kind_of = np.array([t[0] for t in tasks])
A = np.load(D / "goal4s_out/goal4s_att.npz")["att"]                       # [task, layer, rowset, span, head]
NL, NH = A.shape[1], A.shape[4]
rng = np.random.default_rng(2026)
HEADS = {}
for h in "CMFSE":
    tr = [d for d in "CMFSE" if d != h]
    out = {}
    for span, (s1, s2) in (("goal", (0, 2)), ("fact", (1, 2))):           # reads this sentence more than the irrelevant remark
        dm = A[:, :, 0, s1, :] - A[:, :, 0, s2, :]
        med = np.stack([np.median(dm[kind_of == d], 0) for d in tr])
        score = np.where((med > 0).all(0), med.mean(0), -np.inf).ravel()
        ranked = [int(x) for x in np.argsort(-score) if np.isfinite(score[x])]
        for k in (128, 512):
            top = ranked[:k]
            if len(top) < k:                                             # fewer consistent heads: fill by the mean alone
                more = [int(x) for x in np.argsort(-med.mean(0).ravel()) if int(x) not in set(top)]
                top = top + more[:k - len(top)]
            out[f"{span}_picked_top{k}"] = [[x // NH, x % NH] for x in top]
            pool = {l: [hh for hh in range(NH) if l * NH + hh not in set(top)] for l in range(NL)}
            cnt = np.bincount([x // NH for x in top], minlength=NL)
            rnd = []
            for l in range(NL):
                if cnt[l]:
                    rnd += [[l, int(hh)] for hh in rng.choice(pool[l], min(cnt[l], len(pool[l])), replace=False)]
            if len(rnd) < k:
                rest = [x for x in range(NL * NH) if x not in set(top) and [x // NH, x % NH] not in rnd]
                rnd += [[int(x // NH), int(x % NH)] for x in rng.choice(rest, k - len(rnd), replace=False)]
            out[f"{span}_rand_top{k}"] = rnd
    # head specificity: goal-only heads = request readers outside the fact's top 256; fact-only heads the other way; 64 each
    rank = {}
    for span, (s1, s2) in (("goal", (0, 2)), ("fact", (1, 2))):
        dm = A[:, :, 0, s1, :] - A[:, :, 0, s2, :]
        med = np.stack([np.median(dm[kind_of == d], 0) for d in tr])
        rank[span] = [int(x) for x in np.argsort(-np.where((med > 0).all(0), med.mean(0), -np.inf).ravel())]
    g256, f256 = set(rank["goal"][:256]), set(rank["fact"][:256])
    gonly = [x for x in rank["goal"] if x not in f256][:64]; fonly = [x for x in rank["fact"] if x not in g256][:64]
    for nm, hs in (("gonly", gonly), ("fonly", fonly)):
        for span in ("goal", "fact"):                                    # hide each sentence from each head set
            out[f"{span}_{nm}_top64"] = [[x // NH, x % NH] for x in hs]
    gp, fp = set(map(tuple, out["goal_picked_top128"])), set(map(tuple, out["fact_picked_top128"]))
    print(h, "overlap of the top-128 request and fact heads:", len(gp & fp))
    HEADS[h] = out
src = (HERE / "goal4h2_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4h2_src.py").read_bytes()).hexdigest())
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(sel).encode())).decode())
src = src.replace("__HEADS__", base64.b64encode(gzip.compress(json.dumps(HEADS).encode())).decode())
DST = D / "kaggle/goal4h2"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4h2.py").write_text(src)
json.dump(HEADS, open(D / "goal4h2_heads.json", "w"))
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4h2", title="standing-footprint-goal4h2", code_file="footprint_goal4h2.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(sel), "transcripts; head sets per domain:", {k: len(v) for k, v in HEADS["C"].items()})
