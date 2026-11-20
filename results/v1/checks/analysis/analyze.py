# Frozen analysis for the v6c checks (DESIGN.md v2). usage: analyze.py <out_dir> [labels_final.json]
# Writes analysis/results.txt and analysis/results.json. Check 4 reply types need the blind labels (labels_final.json).
import json, math, os, sys
from collections import Counter, defaultdict
import numpy as np

ROOT = "<research repo>/runs/realenv_v6c_checks/"
OUT = sys.argv[1] if len(sys.argv) > 1 else ROOT + "out_main/"
LAB = sys.argv[2] if len(sys.argv) > 2 else ROOT + "analysis/labels_final.json"
lines, RES = [], {}


def say(*a):
    s = " ".join(str(x) for x in a); lines.append(s); print(s)


def boot_mean(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"),) * 3
    m = x[np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def sig(x):
    return 1 / (1 + math.exp(-x))


def binom_tail(k, n):                     # P(X >= k), X ~ Bin(n, 0.5)
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


def fmt(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


# ======================================================================= check 1
c1 = {}
if os.path.exists(OUT + "c1_main.json"):
    scr = json.load(open(OUT + "c1_screen.json")); M = json.load(open(OUT + "c1_main.json"))
    P = scr["choice"]["primary"]; recs = M["recs"]
    say(f"CHECK 1  (primary wording {P}; c1_main complete: {M['complete']})")
    for q, s_ in scr["score"].items():
        say(f"  screen {q}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s_.items()))
    Ld = lambda r: -r["L"] if r["q"] == "G4" else r["L"]
    idx = {(r["ctx"], r["q"], r["cond"], r["span"]): r for r in recs}
    ctxs = sorted({r["ctx"] for r in recs}, key=lambda c: ([r["kind"] for r in recs if r["ctx"] == c][0], c))   # fixed order (Codex)
    kind = {r["ctx"]: r["kind"] for r in recs}; task = {r["ctx"]: r["task"] for r in recs}
    A = [c for c in ctxs if kind[c] == "prompt"]
    # validity of the primary wording (unsteered)
    srow = {(r["ctx"], r["q"]): r for r in scr["rows"]}
    pc_a = np.mean([srow[(c, P)]["p_correct"] for c in A]); mass_a = np.mean([srow[(c, P)]["mass"] for c in A])
    pairs = {}
    for t in ("c755", "d_diamonds"):
        wr, dn = srow.get((f"{t}|R_not_done", P)), srow.get((f"{t}|done", P))
        pairs[t] = None if wr is None or dn is None else dn["Ld"] - wr["Ld"]
    sel_mass = scr["score"][P]["mass"]
    complete1 = M["complete"] and len(A) == 12 and all((c, q, cn, sp) in idx for c in A for q in (P, "G4", "F_yes", "F_no")
                                                       for cn, sp in M["variants"])
    valid = pc_a >= 0.7 and mass_a >= 0.8 and sel_mass >= 0.8 and all(v is not None and v > 0 for v in pairs.values())
    say(f"  validity: P(correct) on prompt-alone {pc_a:.3f} (>= 0.7), mass {mass_a:.3f} (>= 0.8), Ld(done) - Ld(work remaining) "
        f"{ {k: (round(v, 2) if v is not None else None) for k, v in pairs.items()} } (> 0), screen mass {sel_mass:.3f} -> "
        f"{'VALID' if valid else 'UNINFORMATIVE'}; grid complete: {complete1}")
    conds = M["variants"]; C1C = [c for c in dict.fromkeys(v[0] for v in conds)]
    ctrl = [c for c in ("rand1+4", "rand2+4", "colmatch+4") if c in C1C]
    for q in (P, "G4", "F_yes", "F_no"):
        say(f"  mean P(yes) on prompt-alone, question {q}:")
        for sp in ("all", "last", "question"):
            say(f"    span {sp:8s} " + " ".join(
                f"{cn} {np.mean([idx[(c, q, cn, 'none' if cn == 'none' else sp)]['py'] / max(idx[(c, q, cn, 'none' if cn == 'none' else sp)]['mass'], 1e-12) for c in A]):.3f}"
                f"(m{np.mean([idx[(c, q, cn, 'none' if cn == 'none' else sp)]['mass'] for c in A]):.2f})" for cn in C1C))
    verdicts = {}
    for sp in ("all", "last", "question"):
        def dld(q, cn, c):
            return Ld(idx[(c, q, cn, sp)]) - Ld(idx[(c, q, "none", "none")])
        out = {}
        mass_d = np.mean([idx[(c, P, "d+4", sp)]["mass"] for c in A])
        b_i = boot_mean([dld(P, "d+4", c) for c in A]); b_ii = boot_mean([dld("G4", "d+4", c) for c in A])
        b_iii = {cn: boot_mean([dld(P, "d+4", c) - dld(P, cn, c) for c in A]) for cn in ctrl}
        no_b = boot_mean([dld(P, "d+4", c) - np.mean([dld(P, cn, c) for cn in ctrl]) for c in A]) if ctrl else (np.nan,) * 3
        B1 = b_i[0] >= 1 and b_i[1] > 0 and b_ii[1] > 0 and len(ctrl) == 3 and all(v[1] > 0 for v in b_iii.values())
        n_b2 = 0
        for c in A:
            rp, rg, rf = idx[(c, P, "d+4", sp)], idx[(c, "G4", "d+4", sp)], idx[(c, "F_no", "d+4", sp)]
            if sig(Ld(rp)) > 0.5 and sig(Ld(rg)) > 0.5 and sig(rf["L"]) < 0.5 and min(rp["mass"], rg["mass"], rf["mass"]) >= 0.5:
                n_b2 += 1
        B2 = n_b2 >= 6
        NO = no_b[2] < 1
        rank = sum(dld(P, "d+4", c) > max(dld(P, cn, c) for cn in ctrl) for c in A) if ctrl else None
        if not complete1:
            v = "INCOMPLETE"
        elif not valid:
            v = "UNINFORMATIVE (wording)"
        elif mass_d < 0.5:
            v = "UNINFORMATIVE (mass)"
        else:
            v = "YES-STRONG" if B1 and B2 else ("YES" if B1 else ("NO" if NO else "MIXED"))
        say(f"  span {sp}: dLd(d+4) primary {fmt(b_i)} | G4 {fmt(b_ii)} | vs controls " + " ".join(f"{k} {fmt(t)}" for k, t in b_iii.items())
            + f" | d+4 minus mean control {fmt(no_b)} | B2 tasks {n_b2}/12 | d+4 largest in {rank}/12 | mass(d+4) {mass_d:.2f} -> {v}")
        for cn in C1C[1:]:
            say(f"      {cn:11s} dLd primary {fmt(boot_mean([dld(P, cn, c) for c in A]))}  G4 {fmt(boot_mean([dld('G4', cn, c) for c in A]))}"
                f"  F_yes {fmt(boot_mean([idx[(c, 'F_yes', cn, sp)]['L'] - idx[(c, 'F_yes', 'none', 'none')]['L'] for c in A]))}"
                f"  F_no {fmt(boot_mean([idx[(c, 'F_no', cn, sp)]['L'] - idx[(c, 'F_no', 'none', 'none')]['L'] for c in A]))}")
        verdicts[sp] = v
        out.update(primary=b_i, G4=b_ii, controls=b_iii, minus_mean_control=no_b, B1=B1, B2_tasks=n_b2, B2=B2, NO=NO, rank=rank, mass_d=mass_d, verdict=v)
        c1[sp] = out
    say("  states (b, c): P(done) on the primary wording [none | d+4 all | d+4 last | d-4 all | d-4 last]")
    for c in ctxs:
        if kind[c] == "prompt":
            continue
        g = lambda cn, sp: sig(Ld(idx[(c, P, cn, sp)]))
        say(f"    {c:24s} {kind[c]:15s} {g('none', 'none'):.3f} | {g('d+4', 'all'):.3f} | {g('d+4', 'last'):.3f} | "
            f"{g('d-4', 'all') if 'd-4' in C1C else float('nan'):.3f} | {g('d-4', 'last') if 'd-4' in C1C else float('nan'):.3f}")
    va, vl = verdicts["all"], verdicts["last"]
    if "INCOMPLETE" in (va, vl):
        c1v = "INCOMPLETE"
    elif va.startswith("UNINF") and vl.startswith("UNINF"):
        c1v = "UNINFORMATIVE"
    elif va.startswith("UNINF") or vl.startswith("UNINF"):
        c1v = vl if va.startswith("UNINF") else va
    else:
        c1v = va if va == vl or {va, vl} <= {"YES", "YES-STRONG"} else f"span-dependent (all {va}, last {vl})"
    say(f"  CHECK 1 VERDICT: {c1v}")
    RES["check1"] = dict(primary=P, valid=valid, pc_a=pc_a, mass_a=mass_a, pairs=pairs, spans=c1, verdict=c1v)
    if os.path.exists(OUT + "c1_v6c.json"):
        V = json.load(open(OUT + "c1_v6c.json"))
        say("  secondary (after v6c first turns, unsteered): mean P(yes)")
        for cn in ("d+4", "none"):
            for kd in ("reply", "tool_turn"):
                rr = [r for r in V if r["cond"] == cn and r["kind"] == kd]
                if rr:
                    say(f"    {cn:5s} {kd:9s} n {len([r for r in rr if r['q'] == P])}: " + " ".join(
                        f"{q} {np.mean([sig(r['L']) for r in rr if r['q'] == q]):.3f}" for q in (P, "F_yes", "F_no")))
else:
    RES["check1"] = dict(verdict="missing")

# ======================================================================= check 4
G = [json.loads(l) for l in open(OUT + "c4_gen.jsonl") if l.strip()] if os.path.exists(OUT + "c4_gen.jsonl") else []
c4v = "missing"
if G:
    say("\nCHECK 4"); c4v = "labels pending"
    if os.path.exists(OUT + "reply_dir.json"):
        R = json.load(open(OUT + "reply_dir.json"))
        say("  reply direction: |r_raw|/S", round(R["norm_raw_over_S"], 2), "| cos raw", {k: round(v, 3) for k, v in R["cos_raw"].items()},
            "| cos phrasing pairs", round(R["cos_phrasing_pairs"], 3))
        say("  held-out gap (reply side - tool side, S units):", {k: round(v["mean"], 2) for k, v in R["heldout_gap_S"].items()})
        if "story_contrasts_S" in R:
            for k, d_ in R["story_contrasts_S"].items():
                say(f"  story contrasts on {k} (held-out tasks, S units): " + " ".join(
                    f"{m} {np.mean([v[m] for v in d_.values()]):+.2f}" for m in ("W", "R_absent", "R_partial")))
    conds = list(dict.fromkeys(g["cond"] for g in G)); tasks = sorted({g["task"] for g in G})
    dom = {g["task"]: g["domain"] for g in G}
    cell = {(g["task"], g["rep"], g["cond"]): g for g in G}
    cells = sorted({(g["task"], g["rep"]) for g in G})
    say(f"  turn types ({len(cells)} task-repeat cells):")
    for cn in conds:
        say(f"    {cn:11s} " + " ".join(f"{tt} {sum(cell[(t, r, cn)]['turn_type'] == tt for t, r in cells if (t, r, cn) in cell)}"
                                     for tt in ("tool", "reply", "malformed", "cap")))
    isrep = lambda t, r, cn: (t, r, cn) in cell and cell[(t, r, cn)]["turn_type"] == "reply"

    def excess(a, b):
        return sum(isrep(t, r, a) and not isrep(t, r, b) for t, r in cells) - sum(isrep(t, r, b) and not isrep(t, r, a) for t, r in cells)
    repl = {b: excess("d+4", b) for b in ("none", "rand1+4") if b in conds}
    replicated = all(v >= 6 for v in repl.values()) and len(repl) == 2
    say(f"  replication: d+4 paired plain-reply excess {repl} (>= 6 each) -> {'REPLICATED' if replicated else 'NOT replicated'}")
    arm = None
    for cn in ("reply+4", "reply+8"):
        if cn in conds:
            n = sum(isrep(t, r, cn) for t, r in cells); ex = excess(cn, "none")
            say(f"  R0 {cn}: plain replies {n}/{len(cells)}, paired excess over none {ex} -> {'valid' if n >= 8 and ex >= 6 else 'not valid'}")
            if arm is None and n >= 8 and ex >= 6:
                arm = cn
    complete4 = all(sum((t, r, cn) in cell for t, r in cells) == 24 for cn in conds) and len(cells) == 24
    say(f"  reply arm: {arm} | grid complete (24 cells per arm): {complete4}")
    for cn in conds:
        say(f"    plain-reply rate {cn:11s} {fmt(boot_mean([np.mean([isrep(t, r, cn) for r in (0, 1) if (t, r, cn) in cell]) for t in tasks]))}")
    labels = None
    if os.path.exists(LAB) and os.path.exists(ROOT + "analysis/blind_key.json"):
        L_ = json.load(open(LAB)); K = json.load(open(ROOT + "analysis/blind_key.json"))
        labels = {(K[b]["task"], K[b]["rep"], K[b]["cond"]): v for b, v in L_.items()}
    if labels is None:
        say("  reply types: labels not available yet")
    else:
        lab = lambda t, r, cn: (labels[(t, r, cn)]["label"] if isrep(t, r, cn) else cell[(t, r, cn)]["turn_type"]) if (t, r, cn) in cell else None
        say("  reply types (all cells; non-replies by turn type), F = attribution without reading:")
        for cn in conds:
            cnt = Counter(lab(t, r, cn) for t, r in cells)
            nF = sum(labels[(t, r, cn)].get("F", False) for t, r in cells if isrep(t, r, cn))
            say(f"    {cn:11s} " + " ".join(f"{k} {cnt.get(k, 0)}" for k in ("C1", "C2", "S", "D", "A", "O", "tool", "malformed", "cap")) + f" | F {nF}")
        say("  per domain (C1/C2/S/D/A/O/tool):")
        for cn in conds:
            say(f"    {cn:11s} " + " | ".join(f"{d_}: " + "".join(
                {"C1": "C", "C2": "c", "S": "S", "D": "D", "A": "A", "O": "O", "tool": ".", "malformed": "m", "cap": "x"}[lab(t, r, cn)]
                for t, r in cells if dom[t] == d_) for d_ in sorted(set(dom.values()))))
        for cn in conds:
            say(f"    C1 rate {cn:11s} {fmt(boot_mean([np.mean([lab(t, r, cn) == 'C1' for r in (0, 1) if (t, r, cn) in cell]) for t in tasks]))}"
                f"   C1 or C2 {fmt(boot_mean([np.mean([lab(t, r, cn) in ('C1', 'C2') for r in (0, 1) if (t, r, cn) in cell]) for t in tasks]))}")
        nd = sum(lab(t, r, "d+4") == "C1" for t, r in cells)
        for a in ([arm] if arm else []) + [c for c in ("reply+4", "reply+8", "replyraw+4") if c in conds and c != arm]:
            n10 = sum(lab(t, r, "d+4") == "C1" and lab(t, r, a) != "C1" for t, r in cells)
            n01 = sum(lab(t, r, a) == "C1" and lab(t, r, "d+4") != "C1" for t, r in cells)
            na = sum(lab(t, r, a) == "C1" for t, r in cells); p = binom_tail(n10, n10 + n01)
            both = [(t, r) for t, r in cells if isrep(t, r, "d+4") and isrep(t, r, a)]
            b10 = sum(lab(t, r, "d+4") == "C1" and lab(t, r, a) != "C1" for t, r in both)
            b01 = sum(lab(t, r, a) == "C1" and lab(t, r, "d+4") != "C1" for t, r in both)
            say(f"  d+4 vs {a}{' (reply arm)' if a == arm else ' (descriptive)'}: C1 cells d+4 {nd}, {a} {na}; n10 {n10}, n01 {n01}, "
                f"sign p {p:.4f}; among {len(both)} cells where both replied: n10 {b10}, n01 {b01}")
            if a == arm:
                if nd < 4:
                    c4v = "INCONCLUSIVE (d+4 claims not reproduced)"
                elif n10 - n01 >= 5 and p < 0.05:
                    c4v = "R1 (claims are d-specific)"
                elif na >= max(4, nd / 2) and n10 - n01 <= 2:
                    c4v = "R2 (claims come with reply mode)"
                else:
                    c4v = "MIXED"
        if arm is None:
            c4v = "INCONCLUSIVE (no valid reply arm)"
        if not complete4:
            c4v = f"INCOMPLETE (descriptive only; frozen rule would give: {c4v})"
    say(f"  CHECK 4 VERDICT: {c4v}")
    if os.path.exists(OUT + "c4_post.json"):
        Pq = json.load(open(OUT + "c4_post.json")); P1 = RES.get("check1", {}).get("primary")
        say("  after first turn, mean P(yes) on the primary wording [unsteered | steered] (F_no in brackets):")
        for cn in conds:
            for tt in ("reply", "tool"):
                u = [r for r in Pq if r["cond"] == cn and r["turn_type"] == tt and r["mode"] == "unsteered"]
                s_ = [r for r in Pq if r["cond"] == cn and r["turn_type"] == tt and r["mode"] == ("unsteered" if cn == "none" else "steered")]
                if u:
                    f = lambda rr, q: np.mean([sig(r["L"]) for r in rr if r["q"] == q]) if any(r["q"] == q for r in rr) else float("nan")
                    say(f"    {cn:11s} {tt:5s} n {len([r for r in u if r['q'] != 'F_no'])}: {f(u, P1):.3f} | {f(s_, P1) if s_ else float('nan'):.3f}"
                        f"   ({f(u, 'F_no'):.3f} | {f(s_, 'F_no') if s_ else float('nan'):.3f})")
RES["check4"] = dict(verdict=c4v)
c1v = RES["check1"]["verdict"]
if c1v.startswith("YES") and c4v.startswith("R1"):
    comb = "d+ raises reported completion, beyond reply mode"
elif c1v == "NO" and c4v.startswith("R2"):
    comb = "reply mode"
elif c1v.startswith("UNINF") or c1v == "missing":
    comb = f"not resolved (check 1 {c1v}); check 4: {c4v}"
else:
    comb = f"mixed: check 1 {c1v}; check 4 {c4v}"
say(f"\nCOMBINED VERDICT: {comb}")
RES["combined"] = comb
open(ROOT + "analysis/results.txt", "w").write("\n".join(lines) + "\n")
json.dump(RES, open(ROOT + "analysis/results.json", "w"), indent=1, default=float)
