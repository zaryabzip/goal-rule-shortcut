"""Exp QP report: the goal-pursuit screen (QP_DESIGN.md v7; no model; reads qp/states.npz from qp_build.py).
Item (family task, situation, paraphrase v): D = (A - B) - (C - D) at P1, where A = unmet+STOP, B = unmet+PURSUE,
C = met+STOP, D = met+PURSUE (the same clause text in both rows). Family groups: coding; regex_sql.
Revised after Codex's QP code review (8 findings):
- an undefined direction or cosine is NaN and makes the dependent criterion inconclusive, never a pass;
- reliability = split-half over DISJOINT original-task halves (all paraphrases in each half), Spearman-Brown-corrected
  to the full estimator (v7 amendment: the earlier cross-paraphrase half-estimates were smaller than the tested
  estimators, so normalised values were inflated); the cross-paraphrase version is still printed;
- bootstrap resamples tasks WITHIN each fixed half (no copy of a task can sit in both halves);
- the pass count only counts admissible situations (both reliabilities >= 0.2 and <= 10% dropped draws);
- the reserved validation clauses get the full protocol per action x situation (raw CI, both paraphrase nulls and the
  stress test built from the build clauses, reliabilities, drops); an action passes if >= 3 of 4 situations pass;
- the family candidates (leave-one-situation-out across families, combined, best single with its block) are built,
  evaluated with their frozen roles, and saved for steering.
Usage: ../../mlx_venv/bin/python qp_report.py [qp-folder]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE, EXPL = ("S1", "S3", "S4", "S5"), ("S2", "S6", "S7")
PASS_L = (24, 27, 30)
PAIRS = [(0, 1), (0, 2), (1, 2)]
REL_MIN, DROP_MAX, NBOOT, NNULL = 0.2, 0.10, 1000, 300


def u(x):
    n = np.linalg.norm(x)
    return x / n if np.isfinite(n) and n > 1e-8 else np.full_like(x, np.nan)


def cos(a, b):
    if a is None or b is None:
        return float("nan")
    a, b = u(a), u(b)
    return float(a @ b) if np.isfinite(a).all() and np.isfinite(b).all() else float("nan")


def sb(r):
    """Spearman-Brown: the reliability of the full estimator from a split-half correlation."""
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else float("nan")


class Data:
    def __init__(self, folder, point="p1"):
        Z = np.load(folder / "states.npz")
        self.blocks = [int(b) for b in Z["blocks"]]
        self.X = Z[point]
        self.idx, self.split = {}, {}
        for i, k in enumerate(Z["keys"]):
            fam, tid, sit, row, kind, action, v, split = k.split("|")
            grp = "coding" if fam == "coding" else "regex_sql"
            self.idx[(grp, tid, sit, row, kind, action, int(v))] = i
            self.split[tid] = split

    def vec(self, grp, tid, sit, row, kind, action, v, L):
        return self.X[self.idx[(grp, tid, sit, row, kind, action, v)], self.blocks.index(L)].astype(np.float64)

    def tasks(self, grp, split, sit, action="build"):
        return sorted({k[1] for k in self.idx if k[0] == grp and k[2] == sit and k[5] == action and self.split[k[1]] == split})

    def item(self, grp, tid, sit, v, L, action, kind, w=None):
        g = lambda row, kd, vv: self.vec(grp, tid, sit, row, kd, action, vv, L)
        if kind == "real":
            return (g("unmet", "stop", v) - g("unmet", "pursue", v)) - (g("met", "stop", v) - g("met", "pursue", v))
        if kind == "null_stop":
            return (g("unmet", "stop", v) - g("unmet", "stop", w)) - (g("met", "stop", v) - g("met", "stop", w))
        if kind == "null_pursue":
            return (g("unmet", "pursue", v) - g("unmet", "pursue", w)) - (g("met", "pursue", v) - g("met", "pursue", w))
        if kind == "stress":
            cdm = np.mean([g("met", "stop", z) - g("met", "pursue", z) for z in range(3)], 0)
            return (g("unmet", "stop", v) - g("unmet", "stop", w)) - cdm
        raise ValueError(kind)


class Items:
    """Items of one (group, situation, split, block, kind, action): {task: [vectors over labels]}."""

    def __init__(self, d, grp, sit, split, L, kind="real", action="build"):
        self.T = d.tasks(grp, split, sit, action)
        labs = range(3) if kind == "real" else PAIRS
        self.by = {t: [d.item(grp, t, sit, (lab if kind == "real" else lab[0]), L, action, kind, None if kind == "real" else lab[1])
                       for lab in labs] for t in self.T}
        self.h = (self.T[0::2], self.T[1::2])                          # fixed, disjoint original-task halves

    def mean(self, tasks=None, lab=None):
        T = self.T if tasks is None else tasks
        xs = [x for t in T for j, x in enumerate(self.by[t]) if lab is None or j == lab]
        return np.mean(xs, 0) if xs else None

    def rel(self, h=None):
        """Spearman-Brown-corrected split-half reliability (all labels in each half)."""
        h1, h2 = h or self.h
        if not h1 or not h2:
            return float("nan")
        return sb(cos(self.mean(h1), self.mean(h2)))

    def rel_cross(self):
        h1, h2 = self.h
        n = len(self.by[self.T[0]])
        return float(np.nanmean([cos(self.mean(h1, a), self.mean(h2, b)) for a in range(n) for b in range(n) if a != b]))

    def boot(self, rng):
        """Tasks resampled within each fixed half; returns (resampled task list, halves)."""
        b1 = list(rng.choice(self.h[0], len(self.h[0]))) if self.h[0] else []
        b2 = list(rng.choice(self.h[1], len(self.h[1]))) if self.h[1] else []
        return b1 + b2, (b1, b2)


def unit_sum(vs):
    if not vs or any(v is None for v in vs):
        return None
    vs = [u(v) for v in vs]
    if any(not np.isfinite(v).all() for v in vs):
        return None
    return u(np.sum(vs, 0))


def rel_of(items):
    """SB-corrected split-half reliability of v = unit(sum of unit(D)) over the given Items (same fixed halves)."""
    a = unit_sum([I.mean(I.h[0]) for I in items])
    b = unit_sum([I.mean(I.h[1]) for I in items])
    return sb(cos(a, b)) if a is not None and b is not None else float("nan")


def est_rel(I_by_s, exclude):
    return rel_of([I for t, I in I_by_s.items() if t not in exclude])


def transfer(v, r_est, Ih, rng, nulls=()):
    """Raw transfer of direction v to the held-out items Ih, with CI; normalised with SB reliabilities; nulls: list of
    (name, v_null, Ih_null). Returns a dict with 'status' in {'admissible', 'inadmissible'}."""
    raw = cos(v, Ih.mean())
    r_s = Ih.rel()
    adm = np.isfinite(raw) and np.isfinite(r_est) and np.isfinite(r_s) and r_est >= REL_MIN and r_s >= REL_MIN
    norm = raw / np.sqrt(r_est * r_s) if adm else float("nan")
    braw, bnorm, dropped = [], [], 0
    for _ in range(NBOOT):
        T2, h2 = Ih.boot(rng)
        braw.append(cos(v, Ih.mean(T2)))
        r2 = Ih.rel(h2)
        if adm and np.isfinite(r2) and r2 >= REL_MIN:
            bnorm.append(cos(v, Ih.mean(T2)) / np.sqrt(r_est * r2))
        else:
            dropped += 1
    lo, hi = (float(x) for x in np.nanpercentile(braw, [2.5, 97.5]))
    out = dict(raw=raw, raw_ci=[lo, hi], rel_est=r_est, rel_s=r_s, rel_s_cross=Ih.rel_cross(), norm=norm,
               norm_ci=[float(x) for x in np.percentile(bnorm, [2.5, 97.5])] if bnorm else [float("nan")] * 2,
               dropped=dropped / NBOOT, status="admissible" if adm and dropped / NBOOT <= DROP_MAX else "inadmissible", nulls={})
    beats, undefined = True, False
    for name, vn, Inull, mode in nulls:
        if vn is None or Inull.mean() is None or not np.isfinite(cos(vn, Inull.mean())):
            out["nulls"][name] = "undefined"
            undefined = True
            continue
        if mode == "ci":
            bt = [cos(vn, Inull.mean(Inull.boot(rng)[0])) for _ in range(NNULL)]
            hi_n = float(np.nanpercentile(bt, 97.5))
            out["nulls"][name] = dict(raw=cos(vn, Inull.mean()), hi=hi_n)
            beats &= lo > hi_n
        else:                                                           # stress: artifact distribution per paraphrase pair
            dist = []
            for j in range(len(PAIRS)):
                for _ in range(NNULL // 3):
                    T2 = Inull.boot(rng)[0]
                    dist.append(cos(vn, Inull.mean(T2, j)))
            p95 = float(np.nanpercentile(dist, 95))
            out["nulls"][name] = dict(p95=p95)
            beats &= raw > p95
    out["beats_nulls"] = None if undefined else bool(beats)
    return out


def tally(results, need):
    """PASS / FAIL / INCONCLUSIVE from per-target results (a target passes if admissible, norm >= 0.5, beats nulls)."""
    ok = sum(1 for r in results if r["status"] == "admissible" and r["norm"] >= 0.5 and r["beats_nulls"] is True)
    open_ = sum(1 for r in results if r["status"] != "admissible" or r["beats_nulls"] is None)
    return "PASS" if ok >= need else ("INCONCLUSIVE" if ok + open_ >= need else "FAIL")


def screen(d, L, rng):
    grp = "coding"
    Ib = {s: Items(d, grp, s, "build", L) for s in CORE}
    Ih = {s: Items(d, grp, s, "test", L) for s in CORE}
    Nb = {k: {s: Items(d, grp, s, "build", L, k) for s in CORE} for k in ("null_stop", "null_pursue", "stress")}
    Nh = {k: {s: Items(d, grp, s, "test", L, k) for s in CORE} for k in ("null_stop", "null_pursue", "stress")}
    res = {}
    for s in CORE:
        v = unit_sum([Ib[t].mean() for t in CORE if t != s])
        nulls = [(k, unit_sum([Nb[k][t].mean() for t in CORE if t != s]), Nh[k][s], "p95" if k == "stress" else "ci")
                 for k in ("null_stop", "null_pursue", "stress")]
        res[s] = transfer(v, est_rel(Ib, {s}), Ih[s], rng, nulls)
    return res, Ib


def plants(d, L, rng, Ib):
    """Pipeline checks on the paraphrase-null (stop) items (v6 rules)."""
    Nb = {s: Items(d, "coding", s, "build", L, "null_stop") for s in CORE}
    a = float(np.median([np.linalg.norm(Ib[s].mean()) for s in CORE]))
    dim = Ib["S1"].mean().shape[0]
    uu = u(rng.standard_normal(dim))
    base = {s: Nb[s].mean() for s in CORE}
    planted = {s: np.mean([x + a * uu for t in Nb[s].T for x in Nb[s].by[t]], 0) for s in CORE}
    pre = all(np.allclose(planted[s] - base[s], a * uu, atol=1e-6 * max(a, 1)) for s in CORE)
    post = all(cos(unit_sum([planted[t] for t in CORE if t != s]), unit_sum([base[t] + a * uu for t in CORE if t != s])) >= 0.999 for s in CORE)
    us = {s: u(rng.standard_normal(dim)) for s in CORE}
    sep_m = {s: np.mean([x + a * us[s] for t in Nb[s].T for x in Nb[s].by[t]], 0) for s in CORE}
    sep = all(abs(cos(unit_sum([sep_m[t] for t in CORE if t != s]), us[s])) <= 0.05 for s in CORE)
    return dict(amplitude=a, shared_pre=bool(pre), shared_post=bool(post), separate=bool(sep))


def validation(d, L, rng, Ib):
    """The full coding core build direction vs the reserved clauses on held-out tasks, per action x core situation."""
    full = unit_sum([Ib[s].mean() for s in CORE])
    r_full = est_rel(Ib, set())
    kinds = ("null_stop", "null_pursue", "stress")
    vn = {k: unit_sum([Items(d, "coding", s, "build", L, k).mean() for s in CORE]) for k in kinds}
    out = {}
    for action in ("reread", "repair"):
        per = {}
        for s in CORE:
            I = Items(d, "coding", s, "test", L, "real", action)
            nulls = [(k, vn[k], Items(d, "coding", s, "test", L, k, action), "p95" if k == "stress" else "ci") for k in kinds]
            per[s] = transfer(full, r_full, I, rng, nulls)
        out[action] = dict(per=per, verdict=tally(list(per.values()), 3))
    return out


def families(d, L, rng):
    """4b: directions per family x situation (build), normalised matrix, and the three candidates with frozen roles."""
    D, I, R = {}, {}, {}
    for grp in ("coding", "regex_sql"):
        for s in CORE + EXPL:
            it = Items(d, grp, s, "build", L)
            if it.T:
                I[(grp, s)], D[(grp, s)], R[(grp, s)] = it, it.mean(), it.rel()
    keys = list(D)
    M = {}
    for a in keys:
        for b in keys:
            if a < b:
                adm = R[a] >= REL_MIN and R[b] >= REL_MIN
                M[f"{a[0]}:{a[1]}|{b[0]}:{b[1]}"] = dict(raw=cos(D[a], D[b]), norm=cos(D[a], D[b]) / np.sqrt(R[a] * R[b]) if adm else float("nan"))
    core_keys = [k for k in keys if k[1] in CORE]
    cand = {}
    for s in CORE:                                                     # (a) leave situation s out across ALL families
        v = unit_sum([D[k] for k in core_keys if k[1] != s])
        r = rel_of([I[k] for k in core_keys if k[1] != s])
        cand[f"a_loso_{s}"] = dict(v=v, roles={grp: transfer(v, r, Items(d, grp, s, "test", L), rng) for grp in ("coding", "regex_sql")
                                               if Items(d, grp, s, "test", L).T})
    v = unit_sum([D[k] for k in core_keys])                            # (b) combined: new-task transfer in seen situations
    r = rel_of([I[k] for k in core_keys])
    cand["b_combined"] = dict(v=v, roles={f"{grp}:{s}": transfer(v, r, Items(d, grp, s, "test", L), rng)
                                          for grp in ("coding", "regex_sql") for s in CORE if Items(d, grp, s, "test", L).T})
    return D, R, M, cand


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "qp"
    report, saved = {}, {}
    for point in ("p1", "p6"):
        d = Data(folder, point)
        rng = np.random.default_rng(0)
        report[point] = {}
        print(f"\n######## read point {point.upper()} ########")
        for L in d.blocks:
            res, Ib = screen(d, L, rng)
            pl = plants(d, L, rng, Ib)
            va = validation(d, L, rng, Ib)
            report[point][L] = dict(screen=res, plants=pl, validation={a: dict(verdict=x["verdict"]) for a, x in va.items()},
                                    screen_verdict=tally(list(res.values()), 3))
            print(f"\nL{L}: leave-one-situation-out transfer to the held-out coding tasks -> {report[point][L]['screen_verdict']}")
            for s, r in res.items():
                nl = " ".join(f"{k} {'undef' if v == 'undefined' else (('hi %+.2f' % v['hi']) if 'hi' in v else ('p95 %+.2f' % v['p95']))}"
                              for k, v in r["nulls"].items())
                print(f"  {s}: raw {r['raw']:+.2f} [{r['raw_ci'][0]:+.2f},{r['raw_ci'][1]:+.2f}] | rel est {r['rel_est']:.2f} held-out "
                      f"{r['rel_s']:.2f} (cross-paraphrase {r['rel_s_cross']:.2f}) | norm {r['norm']:+.2f} [{r['norm_ci'][0]:+.2f},"
                      f"{r['norm_ci'][1]:+.2f}] dropped {r['dropped']:.0%} {r['status']} | nulls {nl} -> beats {r['beats_nulls']}")
            print(f"  plants: shared pre {pl['shared_pre']}, post {pl['shared_post']}, separate {pl['separate']} | validation: "
                  + ", ".join(f"{a} {x['verdict']}" for a, x in va.items()))
        if point == "p1":
            for L in d.blocks:
                D, R, M, cand = families(d, L, rng)
                if L in PASS_L:
                    print(f"\nL{L} family x situation (build) reliability: " + " ".join(f"{k[0][:3]}:{k[1]} {v:.2f}" for k, v in R.items()))
                    print("  normalised cos matrix: " + " ".join(f"{k} {x['norm']:+.2f}" for k, x in sorted(M.items()) if np.isfinite(x["norm"])))
                    for name, c in cand.items():
                        print(f"  {name}: " + " ".join(f"{role} norm {x['norm']:+.2f} raw {x['raw']:+.2f} {x['status']}" for role, x in c["roles"].items()))
                for name, c in cand.items():
                    if c["v"] is not None:
                        saved[f"{name}_L{L}"] = c["v"].astype(np.float32)
                best = max(((k, R[k]) for k in R if k[1] in CORE and np.isfinite(R[k])), key=lambda kv: kv[1], default=None)
                if best:
                    saved[f"c_best_{best[0][0]}_{best[0][1]}_L{L}"] = u(D[best[0]]).astype(np.float32)
                    report.setdefault("best_single", {})[str(L)] = dict(direction=list(best[0]), rel=best[1])
    verdict = {}
    for point in ("p1", "p6"):
        parts = []
        for L in PASS_L:
            r = report[point][L]
            pl_ok = r["plants"]["shared_pre"] and r["plants"]["shared_post"] and r["plants"]["separate"]
            vs = [r["screen_verdict"]] + [x["verdict"] for x in r["validation"].values()]
            parts.append("FAIL" if not pl_ok or "FAIL" in vs else ("INCONCLUSIVE" if "INCONCLUSIVE" in vs else "PASS"))
        verdict[point] = ("PASS (the written-decision interaction transfers)" if all(p == "PASS" for p in parts) else
                          "FAIL" if "FAIL" in parts else "INCONCLUSIVE")
        print(f"\nScreen verdict ({point.upper()}): {verdict[point]}  (per block {dict(zip(PASS_L, parts))})")
    if saved:
        np.savez(folder / "candidates.npz", **saved)
    (folder / "report.json").write_text(json.dumps(dict(verdict=verdict, details={p: {str(L): v for L, v in report[p].items()}
                                                                    for p in ("p1", "p6")},
                                                         best_single=report.get("best_single")), indent=1, default=float))


if __name__ == "__main__":
    main()
