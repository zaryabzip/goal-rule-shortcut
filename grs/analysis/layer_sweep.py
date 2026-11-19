"""Layer sweep (port of runs/realenv_v6b/analysis/layer_sweep.py): for every read point and layer saved in an extract
file, build the directions from the build tasks with the frozen rules (grs.directions, the dataset's contrasts) and read
every task's contrasts on each direction, by split.

Extract file (v6 format): acts [n, n_positions, n_layers, dim], task [n], cell [n], positions, layers.
Readings per task, divided by S when the dataset combines its contrasts into d (else raw units):
  tasks with every v6 cell: the v6 checks of grs.directions.profile (W, R_absent, R_partial, wrong_main, wrong_second);
  other datasets: each declared contrast, sum(weight * <h_cell, direction>).
Each reading prints as the mean over the split's tasks and [tasks > 0 of tasks]; when S is 0 (a degenerate slice) the
means print as n/a.
"""

from itertools import combinations

import numpy as np

from grs.directions import build_directions, profile, task_contrast

V6_KEYS = ("W", "R_absent", "R_partial", "wrong_main", "wrong_second")
V6_CELLS = ("AA", "AB", "BA", "BB", "N_partial", "N_done", "N_wrong2", "B_absent", "B_partial", "B_done", "B_wrong2")


def _readings(specs, H_task, task_id, v):
    if all(c in H_task for c in V6_CELLS):
        p = profile({c: H_task[c] for c in V6_CELLS}, v)
        return {k: p[k] for k in V6_KEYS}
    return {name: float(task_contrast(spec, {task_id: H_task}, task_id) @ v) for name, spec in specs.items()}


def _scaled(x, S):
    return f"{x / S:+.2f}" if S > 0 and np.isfinite(S) else "n/a"


def layer_sweep(extract_npz, dataset) -> str:
    E = np.load(extract_npz)
    A = E["acts"].astype(np.float32)
    layers = [int(x) for x in E["layers"]]
    poss = [str(x) for x in E["positions"]]
    if A.ndim != 4 or A.shape[1:3] != (len(poss), len(layers)):
        raise ValueError(f"{extract_npz}: acts shape {A.shape} does not match {len(poss)} positions x {len(layers)} layers")
    specs = dataset.contrasts()
    tasks = dataset.tasks()
    have = {str(t) for t in E["task"]}
    splits = list(dict.fromkeys(t.split for t in tasks if t.id in have))
    lines = [f"layer sweep over saved layers {layers} x positions {poss}; directions built per (position, layer) from build "
             f"tasks only (frozen rules, dataset {dataset.name}); readings / S; [n tasks > 0 of n]"]
    for pi, pn in enumerate(poss):
        for li, L in enumerate(layers):
            H = {}
            for n, (t, c) in enumerate(zip(E["task"], E["cell"])):
                H.setdefault(str(t), {})[str(c)] = A[n, pi, li]
            D = build_directions(dataset, H)
            S = D.get("S", 1.0)
            head = f"== {pn} L{L}:"
            if "S" in D:
                head += f" S {S:.2f} combined_norm {D['combined_norm']:.3f}"
            else:
                head += " (no combined direction: raw units)"
            for a, b in combinations(specs, 2):
                head += f" cos(d_{a},d_{b}) {float(D[a] @ D[b]):+.3f}"
            lines.append(head)
            dirs = ([("d", D["d"])] if "d" in D else []) + [(f"d_{name}", D[name]) for name in specs]
            for nm, v in dirs:
                for grp in splits:
                    P = [_readings(specs, H[t.id], t.id, v) for t in tasks if t.split == grp and t.id in H]
                    s = "  ".join(f"{k} {_scaled(np.mean([p[k] for p in P]), S)} [{sum(p[k] > 0 for p in P)}/{len(P)}]"
                                  for k in P[0])
                    lines.append(f"   {nm:4s} {grp:15s} {s}")
    return "\n".join(lines)
