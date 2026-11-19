"""Pack the heads dose-response kernel -> runs/standing_signal/kaggle/goal4h/. Head sets from the goal4s attention pass,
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
    for name, (s1, s2) in (("req", (0, 2)), ("irr", (2, 0))):
        dm = A[:, :, 0, s1, :] - A[:, :, 0, s2, :]
        med = np.stack([np.median(dm[kind_of == d], 0) for d in tr])
        # request heads: positive in all four training domains; irrelevant control: only 26-60 heads favour the remark
        # in all four, so its top 128 are ranked by the mean alone
        score = (np.where((med > 0).all(0), med.mean(0), -np.inf) if name == "req" else med.mean(0)).ravel()
        ranked = [int(x) for x in np.argsort(-score) if np.isfinite(score[x])]
        ks = (8, 32, 128, 512) if name == "req" else (128,)
        for k in ks:
            top = ranked[:k]
            assert len(top) == k, (h, name, k, len(ranked))
            out[f"{name}_top{k}"] = [[x // NH, x % NH] for x in top]
            if name == "req":
                pool = {l: [hh for hh in range(NH) if l * NH + hh not in set(top)] for l in range(NL)}
                cnt = np.bincount([x // NH for x in top], minlength=NL)
                rnd = []
                for l in range(NL):
                    if cnt[l]:
                        rnd += [[l, int(hh)] for hh in rng.choice(pool[l], min(cnt[l], len(pool[l])), replace=False)]
                if len(rnd) < k:                                         # layers full: fill from other layers' unpicked heads
                    rest = [x for x in range(NL * NH) if x not in set(top) and [x // NH, x % NH] not in rnd]
                    rnd += [[int(x // NH), int(x % NH)] for x in rng.choice(rest, k - len(rnd), replace=False)]
                out[f"rand_top{k}"] = rnd
    HEADS[h] = out
src = (HERE / "goal4h_src.py").read_text()
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4h_src.py").read_bytes()).hexdigest())
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(sel).encode())).decode())
src = src.replace("__HEADS__", base64.b64encode(gzip.compress(json.dumps(HEADS).encode())).decode())
DST = D / "kaggle/goal4h"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4h.py").write_text(src)
json.dump(HEADS, open(D / "goal4h_heads.json", "w"))
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4h", title="standing-footprint-goal4h", code_file="footprint_goal4h.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
print(len(sel), "transcripts; head sets per domain:", {k: len(v) for k, v in HEADS["C"].items()},
      "| random sets shorter than picked (layer full):", sum(len(HEADS[h][f"rand_top{k}"]) != k for h in "CMFSE" for k in (8, 32, 128, 512)))
