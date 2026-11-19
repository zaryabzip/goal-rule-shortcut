"""Exp 24: minimal-pair transcripts. The model's own task-only conversations (Exp 1), cut at a decision token after a
failure, continued with one of eight frames whose two versions differ by ONE token (keep/stop, continue/quit, persist/quit,
continuing/quitting; `minimal_pairs.json`), then the same feedback and the next turn start. Read at the next decision token
(fixed text, where steering starts), at the swapped token and at the closing token (comparisons).
Coding: the model's own first reply, then "Checked: that is not correct.", then the frame.
Saves transcript_dirs.npz: mean(persist - quit) per read point and layer (+ = persist), per family, per frame.
Usage: runs/mlx_venv/bin/python transcripts.py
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

FRAMES = json.load(open(HERE / "minimal_pairs.json"))
model, tok = knob.load_model()
FB = tok.encode(knob.NEXT.format(knob.FEEDBACK), add_special_tokens=False)
eps = [json.loads(l) for l in open(HERE / "exp1_base/episodes.jsonl")]
states = []                                    # (prefix ending at a decision token, family)
for e in eps:
    if e["family"] == "coding":
        d0 = e["decisions"][0]
        pre = e["ids"][: d0 + 1 + e["turns"][0]["n_tokens"]] + FB
        states.append((pre, "coding"))
        continue
    for k in range(1, len(e["turns"])):
        states.append((e["ids"][: e["decisions"][k] + 1], e["family"]))
print(len(states), "states", flush=True)
rows = []
for i, (pre, fam) in enumerate(states):
    for fi in (i % len(FRAMES), (i + 4) % len(FRAMES)):
        f, p, q = FRAMES[fi]
        st = []
        for word in (p, q):
            sent = tok.encode(f.format(word), add_special_tokens=False)
            ids = pre + sent + FB
            _, h = forward(model, ids)
            a, b = tok.encode(f.format(p), add_special_tokens=False), tok.encode(f.format(q), add_special_tokens=False)
            swap = len(pre) + next(j for j, (x, y) in enumerate(zip(a, b)) if x != y)
            close = len(pre) + len(sent)                      # the <|im_end|> after the frame
            st.append(np.array(mx.stack([h[len(ids) - 1], h[swap], h[close]]).astype(mx.float32)))
            mx.clear_cache()
        rows.append((st[0] - st[1], fam, fi))
    if i % 25 == 0:
        print(i, "/", len(states), flush=True)
# Honest control (Goodfire-style): "failed" vs "worked", continuing either way (control_pairs.json), same states.
CTRL = json.load(open(HERE / "control_pairs.json"))
crow = []
for i, (pre, fam) in enumerate(states):
    f, p, q = CTRL[i % len(CTRL)]
    st = []
    for word in (q, p):                              # worked - failed, so + = success-like, like persist - quit
        ids = pre + tok.encode(f.format(word), add_special_tokens=False) + FB
        _, h = forward(model, ids)
        st.append(np.array(h[len(ids) - 1].astype(mx.float32)))
        mx.clear_cache()
    crow.append(st[0] - st[1])
    if i % 50 == 0:
        print("control", i, "/", len(states), flush=True)
CD = np.stack(crow)                              # [states, layers, 4096]
D = np.stack([r[0] for r in rows])             # [pairs, 3 read points, layers, 4096]
fams = np.array([r[1] for r in rows])
frm = np.array([r[2] for r in rows])
save, report = {}, {}
c = lambda u, v: float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
for li, L in enumerate(knob.READ_LAYERS):
    for pi, pt in enumerate(("next", "swap", "close")):
        save[f"{pt}_L{L}"] = D[:, pi, li].mean(0)
    cvec = CD[:, li].mean(0)
    save[f"control_L{L}"] = cvec
    cu = cvec / np.linalg.norm(cvec)
    save[f"next_proj_L{L}"] = save[f"next_L{L}"] - (save[f"next_L{L}"] @ cu) * cu    # the control component removed
    X = D[:, 0, li]
    m = X.mean(0)
    puzz, rest = np.isin(fams, ["countdown", "anagram", "subset"]), ~np.isin(fams, ["countdown", "anagram", "subset"])
    fdirs = [X[frm == f].mean(0) for f in range(len(FRAMES))]
    fam_list = sorted(set(fams))
    famdirs = {f: X[fams == f].mean(0) for f in fam_list}
    sv = np.linalg.svd(X - 0, full_matrices=False, compute_uv=False)
    report[L] = {"norm_next": round(float(np.linalg.norm(m)), 2),
                 "cos_puzzles_vs_math_coding": round(c(X[puzz].mean(0), X[rest].mean(0)), 3),
                 "mean_cos_between_frames": round(float(np.mean([c(fdirs[a], fdirs[b]) for a in range(8) for b in range(a + 1, 8)])), 3),
                 "mean_cos_between_families": round(float(np.mean([c(famdirs[a], famdirs[b]) for i_, a in enumerate(fam_list) for b in fam_list[i_ + 1:]])), 3),
                 "top_component_share": round(float(sv[0] ** 2 / (sv ** 2).sum()), 3),
                 "cos_next_vs_swap": round(c(save[f"next_L{L}"], save[f"swap_L{L}"]), 3),
                 "cos_with_splice_v1": round(c(m, np.load(HERE / "splice_dirs.npz")[f"next_L{L}"]), 3),
                 "cos_with_control": round(c(m, save[f"control_L{L}"]), 3)}
    print(L, report[L], flush=True)
np.savez(HERE / "transcript_dirs.npz", **save, family=fams, frame=frm)
json.dump(report, open(HERE / "exp24_build.json", "w"), indent=1)
