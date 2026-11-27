"""Read the saved goal-met direction d on a story extract, per task: the mean projection <z, d> over the met W cells
(AA, BB) against the unmet W cells (AB, BA), for d and for n random unit directions drawn with a fixed seed.

Inputs:
  --extract     extract.npz written by the extract stage (grs.stages.Stages.extract): acts [n, n_points, n_layers, H]
                float16, task, cell, positions, layers. Default: the extract-only compliance run's file.
  --directions  a directions.npz; default results/realenv_v6b/directions.npz, the v6b d and S behind every result in
                RESULTS.md (loaded with grs.stages.vectors_of; --direction picks another key, e.g. d_R or old).
  --point / --layer   the read point and the Hugging Face layer index (the extract's own; default decision, 24).
  --dataset / --domain / --tasks   which tasks to print (default: the compliance domain of realenv_v6_compliance).
  --n-rand / --rand-seed   random unit directions from grs.directions.random_directions (drawn one at a time, so with the
                v6 seed 2026 they are rand0..rand<n-1> of the v6 directions.npz; the script says whether they match).

  python scripts/readout_compliance.py --extract outputs/realenv_v6_compliance_extract/extract.npz
  python scripts/readout_compliance.py --extract results/realenv_v6b/extract.npz --dataset realenv_v6 --tasks c755 c292

Output: per task and direction, met = mean(p_AA, p_BB), unmet = mean(p_AB, p_BA), diff = met - unmet (this is W of
grs.directions.profile), in raw units and in units of S; then the mean diff per direction over the tasks and how many
tasks read positive. Readings are relative: compare met with unmet, not signs (AGENTS.md section 3.2).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from grs.datasets import load_dataset                       # noqa: E402
from grs.directions import profile, random_directions      # noqa: E402
from grs.stages import vectors_of                          # noqa: E402

MET, UNMET = ("AA", "BB"), ("AB", "BA")
V6_CELLS = ("AA", "AB", "BA", "BB", "N_partial", "N_done", "N_wrong2", "B_absent", "B_partial", "B_done", "B_wrong2")


def load_extract(path, point, layer):
    """({task: {cell: vector float32}}, n stories) at one read point and layer of an extract.npz."""
    E = np.load(path)
    points, layers = [str(p) for p in E["positions"]], [int(x) for x in E["layers"]]
    if point not in points:
        raise SystemExit(f"{path}: read point {point!r} not saved; it has {points}")
    if layer not in layers:
        raise SystemExit(f"{path}: layer {layer} not saved; it has {layers}")
    A = E["acts"][:, points.index(point), layers.index(layer)].astype(np.float32)
    H = {}
    for n, (t, c) in enumerate(zip(E["task"], E["cell"])):
        H.setdefault(str(t), {})[str(c)] = A[n]
    return H, len(E["task"])


def pick_tasks(dataset, H, domain, ids):
    tasks = [t for t in dataset.tasks() if (t.id in ids if ids else t.domain == domain)]
    if not tasks:
        raise SystemExit(f"{dataset.name}: no tasks for {'ids ' + str(ids) if ids else 'domain ' + repr(domain)}")
    for t in tasks:
        missing = [c for c in MET + UNMET if c not in H.get(t.id, {})]
        if missing:
            raise SystemExit(f"task {t.id}: cells {missing} are not in the extract")
    return tasks


def readings(H_task, v):
    p = {c: float(H_task[c] @ v) for c in MET + UNMET}
    met, unmet = (p["AA"] + p["BB"]) / 2, (p["AB"] + p["BA"]) / 2
    diff = met - unmet
    if all(c in H_task for c in V6_CELLS):                              # the same number as the frozen profile's W
        w = profile({c: H_task[c] for c in V6_CELLS}, v)["W"]
        assert abs(w - diff) < 1e-3 * max(1.0, abs(w)), (w, diff)
    return met, unmet, diff


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--extract", default="outputs/realenv_v6_compliance_extract/extract.npz")
    ap.add_argument("--directions", default=str(REPO_ROOT / "results/realenv_v6b/directions.npz"))
    ap.add_argument("--direction", default="d", help="key in the directions file (default d)")
    ap.add_argument("--dataset", default="realenv_v6_compliance")
    ap.add_argument("--domain", default="compliance")
    ap.add_argument("--tasks", nargs="*", default=[], help="task ids (overrides --domain)")
    ap.add_argument("--point", default="decision")
    ap.add_argument("--layer", type=int, default=24, help="Hugging Face layer index (default 24)")
    ap.add_argument("--n-rand", type=int, default=5)
    ap.add_argument("--rand-seed", type=int, default=2026)
    args = ap.parse_args(argv)

    H, n = load_extract(args.extract, args.point, args.layer)
    dataset = load_dataset(args.dataset)
    tasks = pick_tasks(dataset, H, args.domain, args.tasks)
    vecs, S = vectors_of(np.load(args.directions))
    if args.direction not in vecs:
        raise SystemExit(f"{args.directions}: no direction {args.direction!r}; it has {sorted(vecs)}")
    d = vecs[args.direction]
    dim = next(iter(next(iter(H.values())).values())).shape[0]
    if d.shape != (dim,):
        raise SystemExit(f"direction {args.direction} has {d.shape[0]} dims, the extract {dim}")
    rand = random_directions(dim, args.n_rand, args.rand_seed)
    saved = [vecs.get(f"rand{i}") for i in range(args.n_rand)]
    same = all(s is not None and np.allclose(s, r, atol=1e-6) for s, r in zip(saved, rand))
    dirs = {args.direction: d}
    dirs.update({f"rand{i}": rand[i] for i in range(args.n_rand)})

    print(f"extract {args.extract}: {n} stories; read point {args.point}, layer {args.layer}")
    print(f"directions {args.directions}: {args.direction}, S = {S:.3f}; {args.n_rand} random unit directions, seed "
          f"{args.rand_seed} ({'equal to' if same else 'NOT the same as'} rand0..rand{args.n_rand - 1} of the directions file)")
    print(f"tasks ({dataset.name}): {', '.join(t.id for t in tasks)}")
    print(f"{'task':14s} {'direction':10s} {'met(AA,BB)':>11s} {'unmet(AB,BA)':>13s} {'diff':>9s} {'diff/S':>8s}")
    diffs = {name: [] for name in dirs}
    for t in tasks:
        for name, v in dirs.items():
            met, unmet, diff = readings(H[t.id], v)
            diffs[name].append(diff)
            print(f"{t.id:14s} {name:10s} {met:+11.2f} {unmet:+13.2f} {diff:+9.2f} {diff / S:+8.2f}")
    print()
    print(f"{'direction':10s} {'mean diff':>10s} {'mean/S':>8s} {'tasks > 0':>10s}")
    for name, xs in diffs.items():
        xs = np.array(xs)
        print(f"{name:10s} {xs.mean():+10.2f} {xs.mean() / S:+8.2f} {int((xs > 0).sum()):>4d} of {len(xs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
