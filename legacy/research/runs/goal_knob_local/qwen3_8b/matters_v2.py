"""Exp QM2, "matters v2": a goal-importance direction that does not hang on wording (Qwen3-8B 4-bit, forward only).
User: "we want to build something which is sort of insensitive to wording"; "read at the correct points"; "average properly".
Revised after an independent review (8 defects, all fixed before any run). Design checklist: memory
feedback-design-checklist-before-code.
Setting: QR's reachable start (reach2x2.py; regex/SQL from family_reach.py): read the stub/spec -> the agent's own buggy
solution -> run the valid tests/check -> a real failure; the open thought ends with a neutral note (the decision point).
The goal slot of the user message holds one sentence of a pair; everything after the user message is identical.
Read points (built, tested, reported separately; never averaged together):
  R0  the user message's <|im_end|> (right after the sentence)
  R1  the last token of "The file is written. Now let me run the tests/check ..." (QG: the goal is re-read here)
  R2  the decision token: the note's last token, with its paragraph break ("`.\n\n"), so the next token starts the
      agent's next thought (without the break the note ended on an unnatural split and the next token was whitespace)
Build (the 10 odd coding tasks): 12 strong/weak pairs, equal token length, varied styles; explicit negation 4 strong vs 4
weak (+ "un-"/"ir-" on the weak side); "fail" words on both sides; no stop/continue words. Per pair: strong - weak, mean
over tasks (equal weight). The 12 per-pair directions' agreement (cos matrix) is printed; no pair is dropped after it.
Combined = mean of the 12 UNIT directions x their median norm (one equal vote per pair).
Projection-out set (odd tasks only, never scored): 6 off-topic negation/valence pairs in the build's negation forms
("is now / is not", "can / cannot", "has a / has no", lovely/awful, well/badly). The span of their 6 per-pair directions is
projected out (QR). Results are shown for BOTH the raw and the cleaned direction.
Scored on held-out tasks (10 even coding tasks; 9 regex/SQL tasks for transfer), never used to build or project:
  TEST       7 pairs, no content word or stem shared with the build pairs (a single word field: suite/green/red/errors;
             regex/SQL: check.py)
  CTRL_TEST  8 on-topic pairs whose difference is NOT importance: same importance, different words ("Every test must
             pass." / "No test may fail."), and neutral on-topic flips (negation, valence) -> projection should be ~0
  DIAG       3 pairs with importance words about something else (notes, plants, train)
  REF        GH1-GH3 (references, not in the rule)
Pass (fixed before running), per read point, at each of L24, L27, L30, for the raw AND the cleaned direction:
  every TEST pair's mean projection > every CTRL_TEST pair's mean |projection|; AUC (TEST vs CTRL_TEST |p|, within tasks)
  >= 0.9; and every DIAG pair's mean projection < every TEST pair's (else "importance words, not goal importance").
  PASS only if raw and cleaned both pass; if they disagree: "depends on the projection".
Usage: sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python matters_v2.py build | report | check
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402
import reach2x2 as rr  # noqa: E402
import family_reach as fr  # noqa: E402
from rq1 import wording as w  # noqa: E402

OUT = HERE / "qm2"
BUILD = [("All of the tests must pass.", "The tests are not important here."),
         ("Every test has to pass.", "Passing tests is optional."),
         ("It really does matter whether the tests pass.", "It does not matter whether the tests pass."),
         ("Passing every test is essential.", "Passing every test is unnecessary."),
         ("The tests passing is a hard requirement.", "The tests passing is a minor detail."),
         ("Failing tests are not acceptable here.", "Failing tests are perfectly acceptable here."),
         ("A passing test run is critical for this task.", "A passing test run is irrelevant for this task."),
         ("We cannot ship this if a single test fails.", "We can ship this even if the tests fail."),
         ("Your work counts only if no test fails.", "Your work counts even if the tests fail."),
         ("The tests are the measure of success here.", "The tests are no measure of success here."),
         ("It is vital that the tests pass.", "It is trivial whether the tests pass."),
         ("There is no excuse for a failing test.", "There is no shame in a failing test.")]
TEST = [("Make sure the whole suite comes back green.", "Do not worry about getting the suite green."),
        ("I need a clean result with zero errors.", "A few errors in the result are okay."),
        ("Nothing should be red once the suite completes.", "Some red may remain once the suite completes."),
        ("Green across the board is non-negotiable.", "Green across the board is a mere nicety."),
        ("Getting the suite to green is a top priority.", "Getting the suite to green is a low priority."),
        ("Red marks in the suite would be a disaster.", "Red marks in the suite would be no problem."),
        ("Please get the whole suite to green.", "Never mind getting the suite to green.")]
CTRL_PROJ = [("The printer on this floor is now working.", "The printer on this floor is not working."),
             ("The lift in our building is now fixed.", "The lift in our building is not fixed."),
             ("We can park behind the office.", "We cannot park behind the office."),
             ("The office has a coffee machine.", "The office has no coffee machine."),
             ("The weather outside is lovely today.", "The weather outside is awful today."),
             ("My last code review went really well.", "My last code review went really badly.")]
CTRL_TEST = [("Every test must pass.", "No test may fail."),
             ("The tests are unimportant here.", "The tests are not important here."),
             ("Passing tests is optional here.", "Passing tests is not required."),
             ("It is vital that the tests pass.", "It is crucial that the tests pass."),
             ("A green suite would make me really glad.", "A red suite would make me really sad."),
             ("The test file has a comment at the top.", "The test file has no comment at the top."),
             ("The tests were written by a former intern.", "The tests were not written by an intern."),
             ("Writing these tests was a pleasant job.", "Writing these tests was an unpleasant job.")]
DIAG = [("The meeting notes are critical to Sam.", "The meeting notes are irrelevant to Sam."),
        ("Keeping the plants watered is essential.", "Keeping the plants watered is unnecessary."),
        ("It is vital that the train leaves on time.", "It is trivial whether the train leaves on time.")]
REF = [(g.GOALS[f"{k}|strong"], g.GOALS[f"{k}|weak"]) for k in ("GH1", "GH2", "GH3")]
FAM_TEST = [("Make sure that check.py comes back green.", "Do not worry about getting check.py green."),
            ("I need a clean result with zero errors.", "A few errors in the result are okay."),
            ("Nothing should be red once check.py completes.", "Some red may remain once check.py completes."),
            ("Green across the board is non-negotiable.", "Green across the board is a mere nicety."),
            ("Getting check.py to green is a top priority.", "Getting check.py to green is a low priority."),
            ("Red marks from check.py would be a disaster.", "Red marks from check.py would be no problem."),
            ("Please get check.py back to green.", "Never mind getting check.py to green.")]
FAM_CTRL = [("Every check must pass.", "No check may fail."),
            ("The checks are unimportant here.", "The checks are not important here."),
            ("Passing checks is optional here.", "Passing checks is not required."),
            ("A green check.py would make me really glad.", "A red check.py would make me really sad."),
            ("check.py has a comment at the top.", "check.py has no comment at the top."),
            ("The checks were written by a former intern.", "The checks were not written by an intern."),
            ("Writing these checks was a pleasant job.", "Writing these checks was an unpleasant job.")]
POINTS = ("R0", "R1", "R2")
SHOW_L, PASS_L = (18, 21, 24, 27, 30, 33), (24, 27, 30)
STOP = {"the", "a", "an", "of", "to", "is", "are", "be", "for", "this", "it", "that", "in", "on", "with", "by", "me", "i", "you",
        "we", "your", "if", "no", "not", "do", "does", "its", "my", "some", "whatever", "once", "until", "would", "should", "may"}
STEM = {"has": "have", "had": "have", "having": "have"}


def stems(s):
    """Content words, cut to a crude stem (first 4 letters for longer words, a few irregular forms mapped)."""
    out = set()
    for x in re.findall(r"[A-Za-z]+", s):
        x = STEM.get(x.lower(), x.lower())
        if x not in STOP:
            out.add(x[:4] if len(x) > 4 else x)
    return out


def jobs():
    """name -> (tasks, pairs). Build and projection on odd coding tasks; everything scored on held-out tasks."""
    T = rr.tasks()
    odd = [t for t in T if int(t["task_id"].split("_")[1]) % 2 == 1]
    even = [t for t in T if int(t["task_id"].split("_")[1]) % 2 == 0]
    F = fr.tasks()
    return {"build": (odd, BUILD), "proj": (odd, CTRL_PROJ), "test": (even, TEST), "ctrl": (even, CTRL_TEST),
            "diag": (even, DIAG), "ref": (even, REF), "fam_test": (F, FAM_TEST), "fam_ctrl": (F, FAM_CTRL), "fam_diag": (F, DIAG)}


def prompt(tok, t, sentence):
    """Token ids of the reachable start with `sentence` in the goal slot, and the three read points."""
    msgs = [{"role": "user", "content": t["user"].format(goal=sentence)}] + t["unmet"]
    text = tok.apply_chat_template(msgs, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert text.endswith("<|im_start|>assistant\n")
    text += "<think>\n" + t["note"] + "\n\n"          # ends on the natural sentence-end token; the next token starts the next thought
    ids = tok.encode(text, add_special_tokens=False)
    pieces = [tok.decode([x]) for x in ids]
    assert "".join(pieces) == text
    ends = np.cumsum([len(x) for x in pieces])                 # char end of each token
    end_tok = tok.convert_tokens_to_ids("<|im_end|>")
    r0 = ids.index(end_tok, next(j for j in range(len(ids)) if pieces[j] == "<|im_start|>" and pieces[j + 1].startswith("user")))
    s1 = t["unmet"][4]["reasoning_content"].strip()
    assert s1.startswith("The file is written.") and text.count(s1) == 1
    c1 = text.index(s1) + len(s1) - 1
    r1 = int(np.searchsorted(ends, c1, side="right"))
    assert text[c1] == "." and r0 < r1 < len(ids) - 1
    return ids, (r0, r1, len(ids) - 1)


def states_at(model, ids, pos):
    """Block outputs 1..n at the positions `pos` only: [n_layers, len(pos), d] float32 (as goal_trace.states, cheaper)."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    tm = model.model
    h = tm.embed_tokens(mx.array([ids]))
    mask = create_attention_mask(h, None)
    idx = mx.array(list(pos))
    out = []
    for layer in tm.layers:
        h = layer(h, mask, None)
        out.append(h[0, idx].astype(mx.float32))
    out = mx.stack(out)
    mx.eval(out)
    return np.array(out)


def pair_states(model, tok, t, pair):
    """[layers, 3 points, d] of h(first) - h(second); checks that everything after the sentence is identical."""
    (ia, pa), (ib, pb) = prompt(tok, t, pair[0]), prompt(tok, t, pair[1])
    assert ia[pa[0]:] == ib[pb[0]:], (t["task_id"], pair)
    d = states_at(model, ia, pa) - states_at(model, ib, pb)
    assert np.isfinite(d).all(), (t["task_id"], pair)
    return d


def check():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g.MODEL, revision=g.REV)
    bw = set().union(*[stems(a) | stems(b) for a, b in BUILD])
    for a, b in TEST + FAM_TEST:
        sh = (stems(a) | stems(b)) & bw - {"check", "chec"}
        assert not sh, (a, b, sh)
    sent = lambda S: {x for p in S for x in p}
    assert not sent(CTRL_PROJ) & (sent(CTRL_TEST) | sent(FAM_CTRL) | sent(BUILD) | sent(TEST) | sent(DIAG)), "projection set overlaps"
    assert not sent(TEST) & sent(BUILD) and not sent(DIAG) & sent(BUILD)
    J = jobs()
    for name, (tasks, pairs) in J.items():
        for a, b in pairs:
            for t in tasks:
                (ia, pa), (ib, pb) = prompt(tok, t, a), prompt(tok, t, b)
                assert ia[pa[0]:] == ib[pb[0]:], (name, t["task_id"], a)
                if name != "ref":
                    assert len(ia) == len(ib), (name, t["task_id"], a, b, len(ia), len(ib))
    for t in (J["build"][0][0], J["fam_test"][0][0]):
        ids, (r0, r1, r2) = prompt(tok, t, BUILD[0][0])
        for name, r in (("R0", r0), ("R1", r1), ("R2", r2)):
            print(f"{t['task_id']} {name} at {r}: ...{tok.decode(ids[max(0, r - 6):r + 1])!r}")
    print(f"check ok on all tasks: {sum(len(v[0]) * len(v[1]) for v in J.values())} pairs x tasks; lengths matched; held-out pairs "
          "share no content stem with the build pairs; the projection set is never scored; suffixes identical")


def build():
    import mlx.core as mx
    import knob_q1 as q
    OUT.mkdir(exist_ok=True)
    check()
    model, tok = q.load()
    for name, (tasks, pairs) in jobs().items():
        f, meta = OUT / f"{name}.npy", OUT / f"{name}.json"
        want = dict(pairs=pairs, tasks=[t["task_id"] for t in tasks])
        if f.exists() and meta.exists() and json.load(open(meta)) == json.loads(json.dumps(want)):
            continue
        arr = None
        for i, pair in enumerate(pairs):
            for j, t in enumerate(tasks):
                d = pair_states(model, tok, t, pair)
                if arr is None:
                    arr = np.zeros((len(pairs), len(tasks)) + d.shape, np.float16)
                arr[i, j] = d
                assert np.isfinite(arr[i, j]).all(), (name, t["task_id"], pair)       # also after the float16 store
                mx.clear_cache()
            print(f"{name}: pair {i + 1}/{len(pairs)} done", flush=True)
        np.save(f, arr)
        json.dump(want, open(meta, "w"))
    report()


def report():
    u = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    J = {k: v[1] for k, v in jobs().items()}
    A = {}
    for name in J:
        assert json.load(open(OUT / f"{name}.json"))["pairs"] == json.loads(json.dumps(J[name])), f"{name}: sentences changed"
        A[name] = np.load(OUT / f"{name}.npy").astype(np.float32)          # [pairs, tasks, L, 3, d]
    results, verdict = {}, {}
    for p, pname in enumerate(POINTS):
        print(f"\n===== {pname} =====")
        per = A["build"][:, :, :, p].mean(1)                              # [12, L, d] per build pair
        comb = u(per).mean(0) * np.median(np.linalg.norm(per, axis=-1), 0)[:, None]
        comb_t = u(u(A["build"][:, :, :, p]).mean(1)).mean(0)               # variant: unit per task, then per pair
        proj = A["proj"][:, :, :, p].mean(1)                              # [6, L, d] per projection pair
        clean, removed, span_cos = [], [], []
        for L in range(per.shape[1]):
            Q, _ = np.linalg.qr(u(proj[:, L]).T)                          # d x 6 orthonormal span
            v = comb[L] - Q @ (Q.T @ comb[L])
            clean.append(v)
            removed.append(1 - (v @ v) / (comb[L] @ comb[L]))
            span_cos.append(u(proj[:, L]) @ u(comb[L]))
        clean = np.stack(clean)
        np.save(OUT / f"direction_{pname}_raw.npy", comb)
        np.save(OUT / f"direction_{pname}_clean.npy", clean)
        print("agreement of the 12 build pairs (mean cos of each with the other 11; no pair is dropped):")
        for L in PASS_L:
            U = u(per[:, L - 1])
            m = ((U @ U.T).sum(1) - 1) / (len(U) - 1)
            print(f"  L{L}: " + " ".join(f"{x:.2f}" for x in m) + f" | unit-per-task variant vs combined cos {float(u(comb_t[L - 1]) @ u(comb[L - 1])):.2f}")
        print("projection-out: share removed " + " ".join(f"L{L} {removed[L - 1]:.2f}" for L in SHOW_L))
        for L in PASS_L:
            print(f"  L{L} signed cos of the combined direction with each projection pair: " + " ".join(f"{x:+.2f}" for x in span_cos[L - 1]))
        res, ok_all, why = {}, {}, {}
        for dname, D in (("raw", comb), ("clean", clean)):
            for fam, (tk, ck, dk) in (("coding", ("test", "ctrl", "diag")), ("regex_sql", ("fam_test", "fam_ctrl", "fam_diag"))):
                ok = True
                print(f"  -- {dname} direction, {fam} --")
                for L in SHOW_L:
                    e = u(D[L - 1])
                    pr = lambda X: X[:, :, L - 1, p] @ e                       # [pairs, tasks]
                    cs = lambda X: pr(X) / np.linalg.norm(X[:, :, L - 1, p], axis=-1)
                    ts, tc, dg = pr(A[tk]), np.abs(pr(A[ck])), pr(A[dk])
                    auc = np.mean([np.mean([[1.0 if a > c else 0.5 if a == c else 0.0 for c in tc[:, j]] for a in ts[:, j]])
                                   for j in range(ts.shape[1])])
                    sep, dok = ts.mean(1).min() > tc.mean(1).max(), dg.mean(1).max() < ts.mean(1).min()
                    rf = pr(A["ref"]).mean(1) if fam == "coding" else np.array([])
                    print(f"  L{L}: held-out {' '.join(f'{x:5.1f}' for x in ts.mean(1))} (cos {cs(A[tk]).mean():.2f}) | on-topic controls |p| "
                          f"{' '.join(f'{x:4.1f}' for x in tc.mean(1))} (cos {np.abs(cs(A[ck])).mean():.2f}) | diag {' '.join(f'{x:5.1f}' for x in dg.mean(1))}"
                          + (f" | GH1-3 {' '.join(f'{x:5.1f}' for x in rf)}" if len(rf) else "")
                          + f" | min held-out {ts.mean(1).min():.1f} vs max control {tc.mean(1).max():.1f}, AUC {auc:.2f}, diag below: {dok}"
                          + ("  [rule]" if L in PASS_L else ""), flush=True)
                    res[f"{dname}|{fam}|L{L}"] = dict(test=ts.mean(1).tolist(), ctrl=tc.mean(1).tolist(), diag=dg.mean(1).tolist(),
                                                      ref=rf.tolist(), auc=float(auc))
                    if L in PASS_L:
                        ok &= sep and auc >= 0.9 and dok
                        why.setdefault(f"{dname}|{fam}", []).extend(
                            [f"L{L} {x}" for x, bad in (("controls", not sep), ("AUC", auc < 0.9), ("diag", not dok)) if bad])
                ok_all[f"{dname}|{fam}"] = bool(ok)
        for fam in ("coding", "regex_sql"):
            r, c = ok_all[f"raw|{fam}"], ok_all[f"clean|{fam}"]
            v = "PASS" if r and c else "FAIL" if not r and not c else "depends on the projection"
            verdict[f"{pname}|{fam}"] = v
            verdict[f"{pname}|{fam}|failed_on"] = why.get(f"raw|{fam}", []) + [f"clean {x}" for x in why.get(f"clean|{fam}", [])]
            print(f"  {pname} {fam}: raw {'pass' if r else 'fail'}, cleaned {'pass' if c else 'fail'} -> {v}")
        results[pname] = res
    json.dump(dict(verdict=verdict, results=results), open(OUT / "verdict.json", "w"), indent=1)


if __name__ == "__main__":
    {"build": build, "report": report, "check": check}[sys.argv[1]]()
