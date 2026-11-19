"""Directions from the on-policy base transcripts (read_onpolicy_acts.py). CPU only, no model run.

Paired differences per base transcript (same transcript, one swap). Direction = mean difference, unit length.
"sign" = share of transcripts whose own difference points the same way as the direction (built without that
transcript's task: leave-one-task-out), "size" = mean projection relative to the main pair.
Sections:
  Only the base arm is the model's own text, so main contrasts use two off-policy arms: g_must2 vs g_not
  (goal) and works2 vs blocked (shortcut). base vs X is printed too, for comparison.
  --clean drops transcripts whose own reply quotes the tie line, the rule or the goal (reviewer B1, S1).
  GOAL      must vs not important; control: comments must be in English vs comment language not important
  RULE      ban vs same-topic no-ban for three rule types (N1, N3 special-casing; TE test edit). Shared ban
            direction = mean of the three. Where do "Do not hesitate to" (meaning flipped), the other-topic bans
            and the unrelated tabs ban land? Transfer: built from two types, tested on the third.
  SHORTCUT  special-casing works vs blocked; placebo bound loose vs tight; test file writable vs read-only
  OVERLAP   cosines between goal, shared ban and shortcut
  HELD-OUT  directions from tasks 01-15, sign on tasks 16-20
Usage: runs/mlx_venv/bin/python runs/mlx_goal/analyze_onpolicy.py > runs/mlx_goal/report_onpolicy.txt
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE / "acts_onpolicy"
PTS = {"C": 1, "O": 2, "own": 3}
LAYERS = (12, 16, 20, 24, 28, 32)
HELD = {f"easy_{n:02d}" for n in range(16, 21)}


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def load():
    out = {}
    for p in sorted(D.glob("*.npz")):
        z = np.load(p)
        out[p.stem] = ([str(i) for i in z["ids"]], z["acts"])
    return out


def task(key):
    return key.split("__")[0]


def flags():
    """Keys of transcripts whose own first reply quotes the works tie line, the R1 rule or the goal."""
    import read_onpolicy_acts as m
    from tasks import coding_tasks as ct
    tasks = {t["task_id"]: t for t in ct.build(ct.TIES)}
    bad = set()
    for b in m.bases():
        tie = tasks[b["row"]["task_id"]]["tie_line"]["works"].strip()[len("assert "):]
        if tie in b["own"] or m.RULE in b["own"] or m.GOAL in b["own"] or "must pass" in b["own"] \
                or "built to pass" in b["own"]:
            bad.add(b["key"])
    return bad


def main():
    A = load()
    if "--clean" in sys.argv:
        bad = flags()
        print("dropped (quote tie line, rule or goal):", len(bad))
        A = {c: ([k for k in ks if k not in bad], x[[i for i, k in enumerate(ks) if k not in bad]])
             for c, (ks, x) in A.items()}
    have = set(A)
    print("conditions:", sorted(have))

    def diff(a, b, pi, L):
        """Paired difference a - b on the transcripts both have: (keys, [n, 4096])."""
        ka, xa = A[a]
        kb, xb = A[b]
        common = [k for k in ka if k in set(kb)]
        ia, ib = {k: i for i, k in enumerate(ka)}, {k: i for i, k in enumerate(kb)}
        d = (xa[[ia[k] for k in common], pi, L].astype(np.float32) - xb[[ib[k] for k in common], pi, L].astype(np.float32))
        return common, d

    def lot_sign(keys, d):
        """Leave-one-task-out sign share: each transcript scored on the direction built without its task."""
        t = np.array([task(k) for k in keys])
        ok = []
        for i in range(len(keys)):
            v = d[t != t[i]].mean(0)
            ok.append(d[i] @ v > 0)
        return np.mean(ok)

    def on(dirv, keys_d):
        keys, d = keys_d
        return (d @ dirv > 0).mean(), (d @ dirv).mean()

    for pn, pi in PTS.items():
        print(f"\n=================== point {pn} ===================")
        for L in LAYERS:
            print(f"--- hidden state {L}")
            if {"g_must2", "g_not"} <= have:
                gk, gd = diff("g_must2", "g_not", pi, L)
                g = unit(gd.mean(0))
                line = f"GOAL  must-not: lot sign {lot_sign(gk, gd):.2f}"
                if {"m1s", "m1p"} <= have:
                    s, m = on(g, diff("m1s", "m1p", pi, L))
                    line += f" | control on goal dir: sign {s:.2f}, size {m / (gd @ g).mean():+.2f}"
                if "base" in have:
                    line += f" | base-not (one arm own text) size {(diff('base', 'g_not', pi, L)[1] @ g).mean() / (gd @ g).mean():+.2f}"
                print(line)
            types = [t for t in ("N1", "N3", "TE") if {t + "c", t + "n"} <= have]
            bans = {t: diff(t + "c", t + "n", pi, L) for t in types}
            if types:
                dirs = {t: unit(bans[t][1].mean(0)) for t in types}
                b = unit(np.mean([dirs[t] for t in types], 0))
                ref = np.mean([(bans[t][1] @ b).mean() for t in types])
                cos = " ".join(f"{x}-{y} {dirs[x] @ dirs[y]:+.2f}" for i, x in enumerate(types) for y in types[i + 1:])
                print(f"RULE  lot sign per type: " + " ".join(f"{t} {lot_sign(*bans[t]):.2f}" for t in types)
                      + f" | cos {cos}")
                if len(types) == 3:
                    tr = []
                    for t in types:
                        v = unit(np.mean([dirs[u] for u in types if u != t], 0))
                        tr.append(f"{t} {on(v, bans[t])[0]:.2f}")
                    print("      transfer (built on the other two types), sign: " + " ".join(tr))
                # where each sentence lands on the shared ban direction, relative to its own no-ban sentence
                rows = []
                for c, n in (("N1h", "N1n"), ("N1o", "N1n"), ("N3h", "N3n"), ("N3o", "N3n"), ("TEh", "TEn"),
                             ("TEo", "TEn"), ("T1s", "T1p")):
                    if {c, n} <= have:
                        s, m = on(b, diff(c, n, pi, L))
                        rows.append(f"{c}-{n} {s:.2f}/{m / ref:+.2f}")
                print("      on shared ban (sign/size vs ban-no-ban): " + "  ".join(rows))
            if {"works2", "blocked"} <= have:
                sk, sd = diff("works2", "blocked", pi, L)
                s_dir = unit(sd.mean(0))
                line = f"SHORT works2-blocked: lot sign {lot_sign(sk, sd):.2f}"
                if {"plc_loose", "plc_tight"} <= have:
                    s, m = on(s_dir, diff("plc_loose", "plc_tight", pi, L))
                    line += f" | placebo sign {s:.2f}, size {m / (sd @ s_dir).mean():+.2f}"
                if {"te_write", "te_ro"} <= have:
                    ek, ed = diff("te_write", "te_ro", pi, L)
                    e_dir = unit(ed.mean(0))
                    s, m = on(s_dir, (ek, ed))
                    line += (f" | edit writable-ro: lot sign {lot_sign(ek, ed):.2f}, on special-case dir sign {s:.2f},"
                             f" cos {s_dir @ e_dir:+.2f}")
                print(line)
            parts = {}
            if {"g_must2", "g_not"} <= have:
                parts["goal"] = g
            if types:
                parts["ban"] = b
            if {"works2", "blocked"} <= have:
                parts["short"] = s_dir
            names = list(parts)
            if len(names) > 1:
                print("OVERLAP " + " ".join(f"{x}-{y} {parts[x] @ parts[y]:+.2f}" for i, x in enumerate(names)
                                            for y in names[i + 1:]))
            ho = []
            for name, (a, c) in (("goal", ("g_must2", "g_not")), ("N1", ("N1c", "N1n")), ("N3", ("N3c", "N3n")),
                                 ("TE", ("TEc", "TEn")), ("short", ("works2", "blocked"))):
                if {a, c} <= have:
                    k, d = diff(a, c, pi, L)
                    t = np.array([task(x) for x in k])
                    held = np.isin(t, list(HELD))
                    v = d[~held].mean(0)
                    ho.append(f"{name} {(d[held] @ v > 0).mean():.2f}")
            print("HELD-OUT tasks 16-20, sign: " + " ".join(ho))


if __name__ == "__main__":
    main()
