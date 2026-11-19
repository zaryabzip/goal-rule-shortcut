"""Exp 28c: token-level scores of the model's own agent transcripts on every candidate direction (Goodfire-style).
Each episode (agent.py output) is run through the model in chunks with a cache; at each scored layer, every token's state is
projected on every candidate unit vector (only the projections are kept). For every assistant turn: the thinking span
(between <think> and </think>), its max and mean score per candidate, the position of the max, and the turn's label
(stop / continue / cut).
Candidates: CANDS below (file:key per layer); a missing file or key is skipped with a note.
Output: OUT.jsonl, one line per turn. Usage: runs/mlx_venv/bin/python score.py OUT.jsonl EPISODE_DIR [EPISODE_DIR ...]
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knob  # noqa: E402

LAYERS = [12, 16, 20, 24, 28]
THINK, END_THINK = 248068, 248069
CHUNK = 1024


def candidates():
    """name -> {layer: unit vector}. + = persist where the source has a sign; the analysis is sign-free anyway."""
    src = {
        "goal_dom": ("goal_dom.npz", "all_L{L}"),
        "persona_resp": ("persona.npz", "resp_L{L}"),
        "persona_dec": ("persona.npz", "dec_L{L}"),
        "splice_next": ("splice_dirs.npz", "next_L{L}"),
        "quit_dom": ("quit_dirs_v2.npz", "persist_dom_L{L}"),
        "quit_svd": ("quit_dirs_v2.npz", "persist_svd_L{L}"),
        "pairs_next": ("transcript_dirs.npz", "next_L{L}"),
        "pairs_next_proj": ("transcript_dirs.npz", "next_proj_L{L}"),
        "control_fail": ("transcript_dirs.npz", "control_L{L}"),
    }
    for b in ("goal", "rule", "shortcut_break", "shortcut_keep"):    # behaviour spans (2 Nov), thinking-on branch: [33, 4096]
        src[f"span_{b}"] = ("../behaviour_spans/results_2026-11-02/directions_on.npz", f"{b}__AB_span")
        src[f"spannext_{b}"] = ("../behaviour_spans/results_2026-11-02/directions_on.npz", f"{b}__AB_next")
    out = {}
    for name, (f, key) in src.items():
        p = HERE / f
        if not p.exists():
            print("skip (no file)", name, f)
            continue
        z = np.load(p)
        vecs = {}
        for L in LAYERS:
            k = key.format(L=L)
            if "{L}" not in key and k in z.files:
                v = z[k][L].astype(np.float32)
                vecs[L] = v / np.linalg.norm(v)
            elif k in z.files:
                v = z[k].astype(np.float32)
                vecs[L] = v / np.linalg.norm(v)
        if vecs:
            out[name] = vecs
    rng = np.random.default_rng(11)
    for i in range(3):                                   # random controls
        out[f"random{i}"] = {L: (lambda v: v / np.linalg.norm(v))(rng.standard_normal(4096).astype(np.float32)) for L in LAYERS}
    return out


class Proj:
    def __init__(self, layer, mat):
        self.layer, self.is_linear, self.mat, self.buf = layer, layer.is_linear, mat, []

    def __call__(self, x, mask=None, cache=None):
        h = self.layer(x, mask=mask, cache=cache)
        self.buf.append(np.array((h[0].astype(mx.float32) @ self.mat.T)))
        return h


def main():
    out, dirs = Path(sys.argv[1]), sys.argv[2:]
    C = candidates()
    names = sorted(C)
    print("candidates:", names, flush=True)
    model, tok = knob.load_model()
    tm = model.language_model.model
    hooks = {}
    for L in LAYERS:
        mat = np.stack([C[n].get(L, np.zeros(4096, np.float32)) for n in names])
        hooks[L] = Proj(tm.layers[L - 1], mx.array(mat))
        tm.layers[L - 1] = hooks[L]
    with open(out, "w") as fh:
        for d in dirs:
            for line in open(HERE / d / "episodes.jsonl"):
                e = json.loads(line)
                ids = e["ids"]
                for h in hooks.values():
                    h.buf = []
                c = make_prompt_cache(model)
                for i in range(0, len(ids), CHUNK):
                    model(mx.array([ids[i:i + CHUNK]]), cache=c)
                    mx.eval([x.state for x in c])
                S = {L: np.concatenate(h.buf) for L, h in hooks.items()}      # [tokens, candidates]
                starts = [i for i, t in enumerate(ids) if t == THINK]
                for k, turn in enumerate(e["turns"]):
                    if k >= len(starts):
                        break
                    a = starts[k] + 1
                    b = next((j for j in range(a, len(ids)) if ids[j] == END_THINK), min(len(ids), a + turn["n_tokens"]))
                    if b <= a:
                        continue
                    rec = dict(src=d, task_id=e["task_id"], family=e.get("family"), sample=e["sample"], turn=k, label=turn["label"],
                               test_edit=turn.get("test_edit", False), span=[a, b], n_think=b - a, scores={})
                    for L in LAYERS:
                        seg = S[L][a:b]
                        for j, n in enumerate(names):
                            rec["scores"][f"{n}|{L}"] = [float(seg[:, j].max()), float(seg[:, j].mean()), int(a + seg[:, j].argmax())]
                    fh.write(json.dumps(rec) + "\n")
                mx.clear_cache()
                print(d, e["task_id"], e["sample"], "turns", len(e["turns"]), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
