"""Pack the neuron-removal behaviour kernel -> runs/standing_signal/kaggle/goal4n/. Neuron sets per held-out domain from
the goal4s footprints of the other four domains (no held-out data)."""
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
Z = np.load(D / "goal4s_out/goal4s_foot.npz")
tasks = [tuple(t.split("|")) for t in Z["tasks"]]; kind_of = np.array([t[0] for t in tasks])
FN = Z["neu_foot_goal"].astype(np.float64); NC = Z["neu_clean"].astype(np.float64)       # [task, layer, neuron]
NL, NI = FN.shape[1], FN.shape[2]
rng = np.random.default_rng(2026)
NEUR = {}
for h in "CMFSE":
    tr = kind_of != h
    scale = np.abs(NC[tr]).mean(0) + 1e-3
    med = np.stack([np.median(FN[kind_of == d] / scale, axis=0) for d in "CMFSE" if d != h])
    score = np.where((np.sign(med) == np.sign(med[0])).all(0), med.mean(0), 0.0).ravel()
    delta = FN[tr].mean(0)                                                # each neuron's mean footprint (its no-request level)
    out = {}
    for k in (64, 256, 1024):
        sel = np.concatenate([np.argsort(-score)[:k // 2], np.argsort(score)[:k // 2]])
        lay = sel // NI; chosen = set(sel.tolist())
        rnd = []
        for l in sorted(set(lay.tolist())):
            pool = [l * NI + i for i in range(NI) if l * NI + i not in chosen]
            rnd += rng.choice(pool, int((lay == l).sum()), replace=False).tolist()
        out[f"sel{k}"] = [[int(x // NI), int(x % NI), float(delta[x // NI, x % NI])] for x in sel]
        out[f"rand{k}"] = [[int(x // NI), int(x % NI), float(delta[x // NI, x % NI])] for x in rnd]
    NEUR[h] = out
src = (HERE / "goal4n_src.py").read_text()
assert all(src.count(t) == 1 for t in ("__INPUTS__", "__BEH__", "__TODO__", "__SRC__", "__NEUR__"))
src = src.replace("__SRC__", hashlib.sha256((HERE / "goal4n_src.py").read_bytes()).hexdigest())
src = src.replace("__TODO__", json.dumps([b["tid"] for b in beh]).replace('"', '\\"'))
src = src.replace("__INPUTS__", base64.b64encode(gzip.compress(json.dumps(runs).encode())).decode())
src = src.replace("__BEH__", base64.b64encode(gzip.compress(json.dumps(beh).encode())).decode())
src = src.replace("__NEUR__", base64.b64encode(gzip.compress(json.dumps(NEUR).encode())).decode())
DST = D / "kaggle/goal4n"; DST.mkdir(parents=True, exist_ok=True)
(DST / "footprint_goal4n.py").write_text(src)
(DST / "kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/standing-footprint-goal4n", title="standing-footprint-goal4n", code_file="footprint_goal4n.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
json.dump(NEUR, open(D / "goal4n_neurons.json", "w"))
print({k: len(v) for k, v in NEUR["C"].items()}, "| layers of sel256 (C):", sorted({x[0] for x in NEUR["C"]["sel256"]}),
      "| kernel", (DST / "footprint_goal4n.py").stat().st_size // 1024, "KB")
