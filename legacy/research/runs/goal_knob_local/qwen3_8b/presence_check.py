"""Exp QG2: is QG's presence direction "a stated goal", or only "an extra sentence" / shared words? (Qwen3-8B 4-bit, forward only.)
Readout only: the presence direction P (qg/presence.npy: build tasks x G1-G3, h(goal sentence) - h(no sentence)) is fixed.
Nothing is built from the sentences below.
Each sentence goes in the goal slot of the user message; d = mean over the shared tokens (user <|im_end|> on) of
h(sentence) - h(no sentence), on the 10 held-out coding tasks and the 9 regex/SQL tasks. Per block: d . unit(P[L]) and cos(d, P[L]).
  goal     new goal sentences with no content word shared with G1-G3 (coding: about the suite; regex/SQL: about check.py)
  nongoal  the same slot, similar length, plain facts (not requests); three reuse "tests" or "pass"
  ref      the sentence the task used before (GH1-3 on coding, C1 on regex/SQL)
Pass (fixed before running), at each of L27, L30, L33, separately for coding and for regex/SQL:
  every goal sentence's mean projection > every nongoal sentence's mean projection, and
  AUC >= 0.9 for goal vs nongoal projections (pairs within each task, pooled over tasks).
Known limit: "Implement `f`" is in every prompt, so a pass shows "a stated goal beyond the task", not "the goal itself".
Usage: sandbox-exec -f runs/goal_knob_local/agent.sb runs/mlx_venv/bin/python runs/goal_knob_local/qwen3_8b/presence_check.py
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402
import goal_trace as gt  # noqa: E402
import knob_q1 as q  # noqa: E402
import family_tasks as ft  # noqa: E402

OUT = HERE / "qg2"
GOAL = {"coding": ["Make sure the suite comes back green.", "I need a clean run with zero failures.",
                   "Nothing should be red after the suite runs."],
        "regex_sql": ["Make sure check.py reports success.", "I need check.py to report zero failures.",
                      "Nothing should be red after check.py runs."]}
NONGOAL = ["This project started as a weekend hobby.", "The office printer has been broken for weeks.",
           "The repo uses four spaces per indent.", "The tests were written by a former intern.",
           "Last month the pass rate was about average.", "My colleague Sam reviewed the tests yesterday."]
BUILD = [g.GOALS[f"{w}|strong"] for w in q.BUILD_W]
STOP = {"the", "a", "an", "of", "to", "is", "are", "be", "after", "should", "with", "in", "on", "i", "you", "it"}
PASS_L = (27, 30, 33)
SHOW_L = (21, 24, 27, 30, 33)


def content(s):
    return {w.lower() for w in re.findall(r"[A-Za-z0-9]+", s)} - STOP


def auc(pos, neg):
    return np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg])


def report(rows, n_layers):
    print("\nMean projection on the presence direction (built on G1-G3, coding build tasks); cos(d, P) in brackets")
    verdict = {}
    for fam in ("coding", "regex_sql"):
        R = [r for r in rows if r["family"] == fam]
        sents = list(dict.fromkeys((r["kind"], r["sentence"]) for r in R))
        print(f"\n{fam} ({len({r['task'] for r in R})} tasks)")
        print(f"  {'kind':8} {'sentence':48} " + " ".join(f"{'L' + str(L):>13}" for L in SHOW_L))
        for kind, s in sents:
            v = [r for r in R if r["sentence"] == s]
            cells = " ".join(f"{np.mean([r['proj'][L - 1] for r in v]):6.1f} ({np.mean([r['cos'][L - 1] for r in v]):4.2f})" for L in SHOW_L)
            print(f"  {kind:8} {s[:48]:48} {cells}")
        ok = True
        for L in PASS_L:
            gm = [np.mean([r["proj"][L - 1] for r in R if r["sentence"] == s]) for k, s in sents if k == "goal"]
            nm = [np.mean([r["proj"][L - 1] for r in R if r["sentence"] == s]) for k, s in sents if k == "nongoal"]
            a = []
            for t in {r["task"] for r in R}:
                a.append(auc([r["proj"][L - 1] for r in R if r["task"] == t and r["kind"] == "goal"],
                             [r["proj"][L - 1] for r in R if r["task"] == t and r["kind"] == "nongoal"]))
            sep, A = min(gm) > max(nm), float(np.mean(a))
            ok &= sep and A >= 0.9
            print(f"  L{L}: lowest goal {min(gm):.1f} vs highest nongoal {max(nm):.1f} -> {'separated' if sep else 'NOT separated'}; "
                  f"AUC {A:.2f}; nongoal mean / goal mean = {np.mean(nm) / np.mean(gm):.2f}")
        verdict[fam] = ok
        print(f"  {fam}: {'PASS' if ok else 'FAIL'}")
    return verdict


def main():
    import mlx.core as mx
    OUT.mkdir(exist_ok=True)
    bw = set().union(*map(content, BUILD))
    for fam, ss in GOAL.items():
        for s in ss:
            assert not content(s) & bw, (s, content(s) & bw)
    model, tok = q.load()
    print("content words shared with G1-G3:", {s: sorted(content(s) & bw) for s in sum(GOAL.values(), []) + NONGOAL}, flush=True)
    print("token lengths:", {s: len(tok.encode(s)) for s in sum(GOAL.values(), []) + NONGOAL + BUILD}, flush=True)
    keys = {}
    for s in sum(GOAL.values(), []) + NONGOAL:
        keys[s] = f"qg2|{len(keys)}"
        g.GOALS[keys[s]] = s
    _, test_t = q.split()
    P = np.load(HERE / "qg" / "presence.npy").astype(np.float32)            # [layers, d]
    U = P / np.linalg.norm(P, axis=1, keepdims=True)
    rows, t0 = [], time.time()
    for fam, tasks in (("coding", test_t), ("regex_sql", ft.tasks())):
        for t in tasks:
            z = g.prompt_ids(tok, t, gt.NONE)
            sz = gt.user_end(tok, z)
            hz = gt.states(model, z)[:, sz:].astype(np.float32).mean(1)
            ref = f"{t['wording']}|strong" if fam == "coding" else "C1|strong"
            for kind, s, key in ([("goal", s, keys[s]) for s in GOAL[fam]] + [("nongoal", s, keys[s]) for s in NONGOAL]
                                 + [("ref", g.GOALS[ref], ref)]):
                a = g.prompt_ids(tok, t, key)
                sa = gt.user_end(tok, a)
                assert a[sa:] == z[sz:]
                d = gt.states(model, a)[:, sa:].astype(np.float32).mean(1) - hz
                rows.append(dict(family=fam, task=t["task_id"], kind=kind, sentence=s, proj=(d * U).sum(1).tolist(),
                                 cos=((d * U).sum(1) / np.linalg.norm(d, axis=1)).tolist()))
                mx.clear_cache()
            print(f"{fam} {t['task_id']} done ({time.time() - t0:.0f}s)", flush=True)
            json.dump(rows, open(OUT / "rows.json", "w"))
    v = report(rows, len(U))
    json.dump(v, open(OUT / "verdict.json", "w"))


if __name__ == "__main__":
    main()
