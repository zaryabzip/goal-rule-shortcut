"""Exp 21 steering vectors: the chosen neuron set (layer 16, k = 200; pre-registered rule: largest held-out margin over
the turn-preserving null) and 4 random sets of 200 neurons, each scaled so that a push of 1 moves the residual stream by
TARGET raw units (||W_down . delta|| = TARGET; TARGET = 7, about half the typical distance at layer 16).
Usage: runs/mlx_venv/bin/python neuron_build.py"""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402

L, K, TARGET = 16, 200, 7.0
model, tok = knob.load_model()
down = model.language_model.model.layers[L - 1].mlp.down_proj
sets = np.load(HERE / "neuron_sets.npz")
acts = np.load(HERE / "neurons.npz")["acts"][:, [12, 16, 20, 24].index(L)].astype(np.float32)
sd = acts.std(0)
rng = np.random.default_rng(7)
vecs = {"quit": sets[f"quit_L{L}_k{K}"]}
for r in range(4):
    idx = rng.choice(acts.shape[1], K, replace=False)
    v = np.zeros(acts.shape[1], np.float32)
    v[idx] = rng.choice([-1, 1], K) * sd[idx]
    vecs[f"rq{r}"] = v
out = {}
for k, v in vecs.items():
    push = float(mx.linalg.norm(down(mx.array(v)[None, None].astype(mx.bfloat16)).astype(mx.float32)))
    out[k] = v * (TARGET / push)
    print(k, "residual push per unit before scaling", round(push, 2), "-> scaled to", TARGET)
np.savez(HERE / "neur_vecs.npz", **out)
