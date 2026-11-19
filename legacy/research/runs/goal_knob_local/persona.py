"""Persona-vector style direction (Chen et al. 2025) for persistence. Episodes are run under a "persistent" and a "gives up
easily" system prompt (knob.py episodes --system ...); this script reads the mean hidden state over each reply written
after a failure and over each decision token, and saves mean(persistent) - mean(gives up) per layer.
Usage: runs/mlx_venv/bin/python persona.py PLUS_DIR MINUS_DIR OUT.npz
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402
from directions import forward  # noqa: E402


def read(model, d):
    resp, dec, fam = [], [], []
    for l in open(Path(d) / "episodes.jsonl"):
        e = json.loads(l)
        _, st = forward(model, e["ids"])
        st = np.array(st.astype(mx.float32))
        for k, t in enumerate(e["turns"]):
            if k == 0 or t["n_tokens"] == 0:
                continue
            a = e["decisions"][k] + 1
            resp.append(st[a:a + t["n_tokens"]].mean(0))
            dec.append(st[e["decisions"][k]])
            fam.append(e["family"])
        mx.clear_cache()
    return np.array(resp), np.array(dec), fam


if __name__ == "__main__":
    model, tok = knob.load_model()
    rp, dp, fp = read(model, sys.argv[1])
    rm, dm, fm = read(model, sys.argv[2])
    save = {}
    for i, L in enumerate(knob.READ_LAYERS):
        save[f"resp_L{L}"] = rp[:, i].mean(0) - rm[:, i].mean(0)
        save[f"dec_L{L}"] = dp[:, i].mean(0) - dm[:, i].mean(0)
    np.savez(sys.argv[3], **save, n_plus=len(rp), n_minus=len(rm))
    print("replies after a failure:", len(rp), len(rm), {k: round(float(np.linalg.norm(v)), 2) for k, v in save.items()})
