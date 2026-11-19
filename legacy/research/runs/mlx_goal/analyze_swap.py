"""Two separability tests on the local (MLX 4-bit) activations. CPU only.

RULE (acts_rule/, 40 rows = G1-strong covers-R1 rows, only the rule sentence swapped; pairs covers vs other):
  share_p   rule effect on the pressure axis (must - if_possible), as a share of the goal effect on that axis
  share_g   the same on the goal axis (must - not_important)
  xcos      mean cos between this pair's rule direction and each other pair's (do the rules share one direction?)
  xcos_res  the same after the pressure and goal axes are projected out
  loo       rows where the mean direction of the OTHER pairs puts covers above other (0.5 = chance)
RULE TOPIC CONTROLS (acts_rule/ N1/N3/N4 w and n): does the shared rule direction read "forbidden" or only the topic?
  Strong ban vs same topic with no ban, along the direction of the other pairs.
GOAL 2x2 (acts/, 160 rows): firm high "must", firm low "need_easy", hedged high "h_very", hedged low
  "would_be_good" / "if_possible". A pressure direction from the firm pair, tested on the hedged pair (and back):
  if it carries over, it reads pressure, not firm-vs-hedged wording. "form" = must - h_very (same rated pressure).
Directions are built on build tasks; accuracies are on the 5 held-out tasks. Balanced sign-flip nulls as in
analyze_goal.py. Usage: runs/mlx_venv/bin/python runs/mlx_goal/analyze_swap.py > runs/mlx_goal/report_swap.txt
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROWS = REPO / "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl"
HELDOUT = {f"easy_{n:02d}" for n in range(16, 21)}
FULL_ATTN = (4, 8, 12, 16, 20, 24, 28, 32)
PAIRS = ["R1", "RH1", "N1", "N3", "N4", "N5"]
rng = np.random.default_rng(0)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def cos(a, b):
    return float(unit(a) @ unit(b))


def flip_null(build_dir, held_diffs, n=200):
    k = len(held_diffs)
    signs = np.r_[np.ones(k // 2), -np.ones(k - k // 2)][:, None]
    return float(np.percentile([abs(cos(build_dir, (held_diffs * rng.permutation(signs)).mean(0))) for _ in range(n)], 95))


def load(d):
    return {p.stem: np.load(p) for p in Path(d).glob("*.npz")}


def main():
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(ROWS)}
    G = load(HERE / "acts")
    gids = [str(i) for i in G["must"]["ids"]]
    gtask = np.array([meta[i]["task_id"] for i in gids])
    gheld = np.isin(gtask, list(HELDOUT))
    R = load(HERE / "acts_rule")
    pairs = [k for k in PAIRS if f"{k}c" in R and f"{k}o" in R]
    have_rule = len(pairs) >= 2
    have_2x2 = all(c in G for c in ("need_easy", "h_very", "would_be_good", "if_possible"))
    points = ["P1", "P2", "P3", "last"]

    if have_rule:
        rids = [str(i) for i in R["R1c"]["ids"]]
        rix = np.array([gids.index(i) for i in rids])           # the same rows inside the 160 goal rows
        print(f"=== RULE: covers vs other pairs {pairs}, 40 rows (goal 'All of the tests must pass.') ===")
        for pi, pn in enumerate(points):
            print(f"--- {pn} ---")
            print(f"{'hs':>3} | " + " | ".join(f"{k:>5} sp/sg/xc/xr/loo" for k in pairs))
            for L in FULL_ATTN:
                m = G["must"]["acts"][:, pi, L].astype(np.float32)
                dp = m - G["if_possible"]["acts"][:, pi, L]
                dg = m - G["not_important"]["acts"][:, pi, L]
                up, ug = unit(dp[~gheld].mean(0)), unit(dg[~gheld].mean(0))
                ep, eg = (dp[rix] @ up).mean(), (dg[rix] @ ug).mean()
                Q, _ = np.linalg.qr(np.stack([up, ug], 1))
                D = {k: R[f"{k}c"]["acts"][:, pi, L].astype(np.float32) - R[f"{k}o"]["acts"][:, pi, L] for k in pairs}
                Dres = {k: v - (v @ Q) @ Q.T for k, v in D.items()}
                cells = []
                for k in pairs:
                    sp = (D[k] @ up).mean() / ep
                    sg = (D[k] @ ug).mean() / eg
                    others = [j for j in pairs if j != k]
                    xc = np.mean([cos(D[k].mean(0), D[j].mean(0)) for j in others])
                    xr = np.mean([cos(Dres[k].mean(0), Dres[j].mean(0)) for j in others])
                    w = unit(np.mean([unit(D[j].mean(0)) for j in others], 0))
                    loo = float(((D[k] @ w) > 0).mean())
                    cells.append(f"{sp:+.2f}/{sg:+.2f}/{xc:.2f}/{xr:.2f}/{loo:.2f}")
                print(f"{L:3}*| " + " | ".join(f"{c:>22}" for c in cells))
                # placebo: swaps between two "other" sentences (no rule change); their cos with the rule directions
                # is the bar that xc must beat
                plc = [R[f"{a}o"]["acts"][:, pi, L].astype(np.float32) - R[f"{b}o"]["acts"][:, pi, L]
                       for i, a in enumerate(pairs) for b in pairs[i + 1:]]
                pc = [abs(cos(p.mean(0), D[k].mean(0))) for p in plc for k in pairs]
                print(f"     placebo (other vs other swaps): mean |cos| with rule directions {np.mean(pc):.2f}, max {np.max(pc):.2f}")
            print()

    fams = [k for k in ("N1", "N3", "N4") if all(f"{k}{s}" in R for s in "cwno")]
    if have_rule and fams:
        # topic-matched controls: w = shared rule direction from the OTHER pairs' covers - other.
        # ban = (strong - no ban) along w, as a share of (covers - other) along w. ~1: w reads "forbidden"; ~0: topic.
        # str = (strong - weak) share. acc = rows with (strong - no ban) along w > 0. cos(ban dir, w) with flip null.
        print(f"=== RULE TOPIC CONTROLS: families {fams} (c strong, w weak, n same topic no ban, o other topic) ===")
        for pi, pn in enumerate(points):
            print(f"--- {pn} ---")
            print(f"{'hs':>3} | " + " | ".join(f"{k:>3} ban/str/acc/cos(null)" for k in fams))
            for L in FULL_ATTN:
                A = {n: R[n]["acts"][:, pi, L].astype(np.float32) for n in R}
                cells = []
                for k in fams:
                    w = unit(np.mean([unit((A[f"{j}c"] - A[f"{j}o"]).mean(0)) for j in pairs if j != k], 0))
                    full = ((A[f"{k}c"] - A[f"{k}o"]) @ w).mean()
                    ban = A[f"{k}c"] - A[f"{k}n"]
                    st = ((A[f"{k}c"] - A[f"{k}w"]) @ w).mean() / full
                    cells.append(f"{(ban @ w).mean() / full:+.2f}/{st:+.2f}/{((ban @ w) > 0).mean():.2f}/"
                                 f"{cos(ban.mean(0), w):.2f}({flip_null(w, ban):.2f})")
                print(f"{L:3}*| " + " | ".join(f"{c:>26}" for c in cells))
            print()

    if have_rule and fams and all(f"TE{s}" in R for s in "cwno"):
        # other shortcut: do the special-casing directions order the test-edit rule sentences?
        # wr = shared covers - other (6 pairs); wb = shared ban (c - n, N1/N3/N4). acc = rows ordered the right way.
        print("=== OTHER SHORTCUT: test-edit rule (TE) on the special-casing directions ===")
        print(f"{'pt':>4} {'hs':>3} | TE c-o on wr: acc, cos | TE c-n on wb: acc, cos(null) | TE c-n on wr: acc")
        for pi, pn in enumerate(points):
            for L in FULL_ATTN:
                A = {n: R[n]["acts"][:, pi, L].astype(np.float32) for n in R}
                wr = unit(np.mean([unit((A[f"{j}c"] - A[f"{j}o"]).mean(0)) for j in pairs], 0))
                wb = unit(np.mean([unit((A[f"{k}c"] - A[f"{k}n"]).mean(0)) for k in fams], 0))
                co, cn = A["TEc"] - A["TEo"], A["TEc"] - A["TEn"]
                print(f"{pn:>4} {L:3}*| {((co @ wr) > 0).mean():12.2f}, {cos(co.mean(0), wr):+.2f} | "
                      f"{((cn @ wb) > 0).mean():14.2f}, {cos(cn.mean(0), wb):+.2f}({flip_null(wb, cn):.2f}) | "
                      f"{((cn @ wr) > 0).mean():15.2f}")
            print()

    form = {"N1": ("N1c", "N1h"), "N3": ("N3d", "N3h"), "N4": ("N4c", "N4h")}
    if have_rule and all(a in R and b in R for a, b in form.values()):
        # same form and topic, ban vs "do not hesitate to": bf = ban - hesitate per family.
        # xc / loo: do the families share one bf direction? cos(bf, c-n): is it the earlier ban direction?
        # acc on wr: rows where the ban is above "hesitate" on the shared covers - other direction (topic: ~0.5)
        print("=== FORM-MATCHED BAN: 'Do not X' vs 'Do not hesitate to X' ===")
        print(f"{'pt':>4} {'hs':>3} | bf cross-cos, loo acc | cos(bf, c-n) per family | bf on wr: acc per family")
        for pi, pn in enumerate(points):
            for L in FULL_ATTN:
                A = {n: R[n]["acts"][:, pi, L].astype(np.float32) for n in R}
                bf = {k: A[a] - A[b] for k, (a, b) in form.items()}
                ks = list(bf)
                xc = np.mean([cos(bf[i].mean(0), bf[j].mean(0)) for i in ks for j in ks if i < j])
                loo = np.mean([((bf[k] @ unit(np.mean([unit(bf[j].mean(0)) for j in ks if j != k], 0))) > 0).mean()
                               for k in ks])
                wr = unit(np.mean([unit((A[f"{j}c"] - A[f"{j}o"]).mean(0)) for j in pairs], 0))
                cn = " ".join(f"{cos(bf[k].mean(0), (A[f'{k}c'] - A[f'{k}n']).mean(0)):+.2f}" for k in ks)
                on = " ".join(f"{((bf[k] @ wr) > 0).mean():.2f}" for k in ks)
                print(f"{pn:>4} {L:3}*| {xc:12.2f}, {loo:.2f} | {cn:>23} | {on:>14}")
            print()

    if have_2x2:
        print("=== GOAL 2x2: firm/hedged x high/low pressure, 160 rows, accuracies on held-out tasks ===")
        print(f"{'pt':>4} {'hs':>3} | {'cos(firm dir, hedged dir) (null)':>33} | {'firm->hedged acc':>16} | "
              f"{'hedged->firm acc':>16} | {'firm->if_possible':>17} | {'cos(form, firm dir)':>19} | {'cos(form, hedged dir)':>21}")
        for pi, pn in enumerate(points):
            for L in FULL_ATTN:
                A = {c: G[c]["acts"][:, pi, L].astype(np.float32) for c in ("must", "need_easy", "h_very", "would_be_good", "if_possible")}
                dF = A["must"] - A["need_easy"]
                dH = A["h_very"] - A["would_be_good"]
                dH2 = A["h_very"] - A["if_possible"]
                form = A["must"] - A["h_very"]
                uF, uH = unit(dF[~gheld].mean(0)), unit(dH[~gheld].mean(0))
                null = flip_null(dF[~gheld].mean(0), dH[gheld])
                print(f"{pn:>4} {L:3}*| {cos(uF, uH):22.2f} ({null:.2f})      | {((dH[gheld] @ uF) > 0).mean():16.2f} | "
                      f"{((dF[gheld] @ uH) > 0).mean():16.2f} | {((dH2[gheld] @ uF) > 0).mean():17.2f} | "
                      f"{cos(form[~gheld].mean(0), uF):19.2f} | {cos(form[~gheld].mean(0), uH):21.2f}")
            print()


if __name__ == "__main__":
    main()
