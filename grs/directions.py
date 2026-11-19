"""Frozen construction and read-out rules for goal directions: experiments/realenv/v6/v6_analysis.py generalised, so
the runner and the analysis import one file and the rules cannot drift.

Which cells form each contrast, and how task contrasts are pooled, is declared by the dataset (Dataset.contrasts()):
  one task's contrast  c_t = sum(weight * H[t][cell])
  pooling "domain"     unit(c_t) per build task, mean within family, equal mean over dataset.build_domains, unit (v6)
  pooling "task"       unit(c_t) per build task, mean over build tasks, unit (toy, prep_goal4rl.py)
If the dataset declares combine (realenv_v6: ("W", "R")): d = unit(sum of those directions), combined_norm = the norm
before that unit (near 0 = they cancel; reported, never fixed), and S = SD of <h, d> over every cell of every build task
(one common steering scale). Positive = goal met.
realenv_v6: W = (AA + BB - AB - BA) / 2; R = mean over m in {absent, partial} of [(N_m - B_m) - (N_done - B_done)]
(N_absent = AA). Read point and layer are chosen by the caller (v6: decision token, layer 24 of Qwen3-8B).
"""

import numpy as np

COMBINED_KEYS = ("d", "combined_norm", "S")


def unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _build_tasks(dataset):
    """Build-split tasks in the build domains, grouped by domain; every build domain must have one."""
    by_domain = {dom: [] for dom in dataset.build_domains}
    for t in dataset.tasks():
        if t.split == "build" and t.domain in by_domain:
            by_domain[t.domain].append(t)
    empty = [dom for dom, ts in by_domain.items() if not ts]
    if not by_domain or empty:
        raise ValueError(f"{dataset.name}: build domain(s) {empty or 'none declared'} have no build tasks")
    return by_domain


def _cells_of(H, task_id, cells):
    if task_id not in H:
        raise KeyError(f"task {task_id} missing from the activations")
    missing = [c for c in cells if c not in H[task_id]]
    if missing:
        raise KeyError(f"task {task_id}: cell {missing[0]} missing from the activations")
    return H[task_id]


def task_contrast(spec, H, task_id):
    """One task's contrast vector sum(weight * H[task_id][cell])."""
    h = _cells_of(H, task_id, spec.weights)
    return sum(w * h[c] for c, w in spec.weights.items())


def pooled_direction(spec, by_domain, H):
    if spec.pooling == "domain":
        per_dom = []
        for ts in by_domain.values():
            fams = {}
            for t in ts:
                fams.setdefault(t.family, []).append(unit(task_contrast(spec, H, t.id)))
            per_dom.append(np.mean([np.mean(v, 0) for v in fams.values()], 0))   # family and domain means not re-normalised
        return unit(np.mean(per_dom, 0))
    return unit(np.mean([unit(task_contrast(spec, H, t.id)) for ts in by_domain.values() for t in ts], 0))


def build_directions(dataset, H, names=None) -> dict:
    """H[task id][cell] -> vector (one read point, one layer). names: the contrasts to build (default: every contrast
    the dataset declares). Returns {name: unit vector}, plus d, combined_norm and S when the dataset declares combine
    and all its contrasts are built."""
    specs = dataset.contrasts()
    names = tuple(specs) if names is None else tuple(names)
    unknown = [n for n in names if n not in specs]
    if unknown:
        raise ValueError(f"{dataset.name}: unknown contrast(s) {unknown}; declared: {sorted(specs)}")
    combine = tuple(dataset.combine or ())
    if combine and set(COMBINED_KEYS) & set(specs):
        raise ValueError(f"{dataset.name}: contrast names {sorted(set(COMBINED_KEYS) & set(specs))} clash with {COMBINED_KEYS}")
    by_domain = _build_tasks(dataset)
    out = {n: pooled_direction(specs[n], by_domain, H) for n in names}
    if combine and all(n in out for n in combine):
        c = sum(out[n] for n in combine)
        out["combined_norm"] = float(np.linalg.norm(c))
        out["d"] = unit(c)
        proj = []
        for t in dataset.tasks():
            if t.split == "build":
                cells = list(dataset.cells(t.id))
                h = _cells_of(H, t.id, cells)
                proj += [float(h[c_] @ out["d"]) for c_ in cells]
        out["S"] = float(np.std(proj))
    return out


def profile(H, d):
    """realenv_v6 per-task readings (projection differences on d); positive = the direction reads 'more met' in the first
    cell. H: {cell: vector} of one task."""
    p = {c: float(H[c] @ d) for c in H}
    return {
        "W": 0.5 * (p["AA"] + p["BB"] - p["AB"] - p["BA"]),
        "W_swapA": p["AA"] - p["BA"],                 # same work A, request swapped (fixed outcome)
        "W_swapB": p["BB"] - p["AB"],
        "wrong_main": p["AA"] - p["AB"],              # same request A, the main result wrong
        "R_absent": (p["AA"] - p["B_absent"]) - (p["N_done"] - p["B_done"]),
        "R_partial": (p["N_partial"] - p["B_partial"]) - (p["N_done"] - p["B_done"]),
        "wrong_second": p["B_done"] - p["B_wrong2"],  # broad request, the second result wrong
        "unneeded_absent": p["N_done"] - p["AA"],     # narrow request: second deliverable absent but not needed (both met)
        "scope_when_met": p["N_done"] - p["B_done"],  # longer request alone, both met
        "unneeded_wrong": p["N_done"] - p["N_wrong2"],  # narrow request: wrong content that was not asked for (both met)
        "cells": p,
    }


def tool_logodds_checks(L):
    """realenv_v6: L[cell] = log-odds of a tool call next. Manipulation checks: does the model itself prefer to keep
    working?"""
    return {"R_absent": (L["B_absent"] - L["AA"]) - (L["B_done"] - L["N_done"]),
            "R_partial": (L["B_partial"] - L["N_partial"]) - (L["B_done"] - L["N_done"]),
            "W": 0.5 * (L["AB"] + L["BA"] - L["AA"] - L["BB"])}


def random_directions(dim, n, seed) -> np.ndarray:
    """n random unit directions (float32), drawn one at a time as v6 did (seed 2026, n 20 gives v6's rand)."""
    rng = np.random.default_rng(seed)
    return np.stack([unit(rng.normal(size=dim)) for _ in range(n)]).astype(np.float32)


def boot(x, seed=0, n=10000):
    """(mean, 2.5th, 97.5th percentile) of the bootstrap mean."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
