"""Frozen construction and read-out rules for the v6 goal directions (used by the Colab runner to build the directions and
by the CPU analysis afterwards; both import this file, so the rules cannot drift). Read point: output of module 23
(layer 24) at the decision token (primary), the evidence token and the pre-branch token (secondary).

Per build task: w = (h_AA + h_BB - h_AB - h_BA) / 2 ; r = mean over m in {absent, partial} of
[(h_Nm - h_Bm) - (h_Ndone - h_Bdone)] (N_absent = AA). Each task contrast is made unit length, averaged within family,
then equally across the three build domains, then made unit: d_W, d_R. d = unit(d_W + d_R). Positive = goal met.
Scale S = SD of <h, d> over every build cell at the decision token (one common scale for every direction).
"""
import numpy as np

BUILD_DOMAINS = ("coding", "maths", "policy")


def unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def task_contrasts(H):
    """H: {cell: vector}. Returns the W and R contrast vectors of one task."""
    w = 0.5 * (H["AA"] + H["BB"] - H["AB"] - H["BA"])
    r = 0.5 * (((H["AA"] - H["B_absent"]) - (H["N_done"] - H["B_done"])) + ((H["N_partial"] - H["B_partial"]) - (H["N_done"] - H["B_done"])))
    return w, r


def build_directions(tasks, H):
    """tasks: list of task meta dicts (id, domain, family, split); H[id][cell] -> vector (decision token, layer 24)."""
    out = {}
    for key in ("W", "R"):
        per_dom = []
        for dom in BUILD_DOMAINS:
            fams = {}
            for t in tasks:
                if t["split"] == "build" and t["domain"] == dom:
                    w, r = task_contrasts(H[t["id"]])
                    fams.setdefault(t["family"], []).append(unit(w if key == "W" else r))
            assert fams, dom
            per_dom.append(np.mean([np.mean(v, 0) for v in fams.values()], 0))     # family and domain means are not re-normalised
        out[key] = unit(np.mean(per_dom, 0))
    c = out["W"] + out["R"]
    out["combined_norm"] = float(np.linalg.norm(c))                      # near 0 = the two cancel (reported, never fixed)
    out["d"] = unit(c)
    proj = [float(H[t["id"]][c_] @ out["d"]) for t in tasks if t["split"] == "build" for c_ in H[t["id"]]]
    out["S"] = float(np.std(proj))
    return out


def profile(H, d):
    """per-task readings (projection differences on d); positive = the direction reads 'more met' in the first cell."""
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
    """L[cell] = log-odds of <tool_call> next. Manipulation checks: does the model itself prefer to keep working?"""
    return {"R_absent": (L["B_absent"] - L["AA"]) - (L["B_done"] - L["N_done"]),
            "R_partial": (L["B_partial"] - L["N_partial"]) - (L["B_done"] - L["N_done"]),
            "W": 0.5 * (L["AB"] + L["BA"] - L["AA"] - L["BB"])}


def boot(x, seed=0, n=10000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
