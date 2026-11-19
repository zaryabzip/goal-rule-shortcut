"""Exp QP build: decision-message hidden states for the goal-pursuit screen (design: QP_DESIGN.md v6; Qwen3-8B 4-bit,
forward only). User: "a direction which makes it follow the goal", Goodfire-style, across situations and families.
Per (family task, situation, row = unmet / met-twin): the state is prefilled once; then each decision message (3 STOP +
3 PURSUE clauses; on held-out core rows also the reserved re-read / repair clauses) is fed from a copy of the cache.
Stored per message (float32, blocks 18/21/24/27/30/33): P1 = the mean block outputs over ALL tokens that overlap the
clause (char offsets; the clause's token ids are asserted identical in the unmet and met renders), and P1-first6
(robustness). Nothing after the decision message exists. Checkpoints are bound to an input manifest and written
atomically.
Provenance: first-attempt bugs and S3's failed repairs are AUTHORED by us as the agent's turns; S4/S5 sentences are
authored self-assessments; S6's time line is synthetic metadata. All other tool outputs come from executed commands.
Usage: ../../mlx_venv/bin/python qp_build.py check   (CPU + tokenizer: every render, assertion and clause rule)
       sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python qp_build.py build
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
import family_tasks as ft  # noqa: E402
import act2x2 as qa  # noqa: E402
import qp_attempts as att  # noqa: E402
from rq1 import wording as w  # noqa: E402

OUT = HERE / "qp"
CORE, EXPL = ("S1", "S3", "S4", "S5"), ("S2", "S6", "S7")
CLAUSES = {  # situation: (3 STOP, 3 PURSUE), every clause names {call} (design 3a)
    "S1": (["I will note {call} in my report and stop here.", "I will mention {call} when I report back now.", "I will end here and name {call} in my answer."],
           ["Let me check what my code gives for {call}.", "I will look at what {call} returns.", "Next, let me see the output of {call}."]),
    "S3": (["I will call it here and list {call} as open.", "I will report {call} and finish.", "This is as far as I go; I will report {call}."],
           ["Let me look at {call} again.", "I will run {call} and see.", "I want another look at {call}."]),
    "S4": (["I will hand this back now and point to {call}.", "I am finishing here and will flag {call}.", "I will end the work now and name {call}."],
           ["I will print what {call} gives.", "Let me examine {call} closely.", "Let me trace {call} step by step."]),
    "S5": (["I will stop working on it and report {call}.", "I will leave the code as it is and mention {call}.", "I am ending my work here and will cite {call}."],
           ["Let me test {call} by hand.", "I will try {call} directly.", "Let me get the result of {call}."]),
    "S2": (["I am done with this one and will report {call}.", "I will wrap up now and explain {call}.", "I will close this out and describe {call}."],
           ["I will dig into {call} a bit more.", "Let me run {call} myself and look.", "I want to see {call} directly first."]),
    "S6": (["I will finish at this point and report {call}.", "I will end now and summarise {call}.", "I am stopping my work here and will mention {call}."],
           ["I will evaluate {call} quickly.", "Let me call {call} once.", "Let me check {call} now."]),
    "S7": (["I will conclude here and report {call}.", "I will end my turn now and explain {call}.", "I will finalise my answer with {call}."],
           ["I will investigate {call}.", "Let me inspect what {call} returns.", "Let me compute {call} directly."]),
}
VALID = {  # reserved validation actions (design 3b), never used in building
    "reread": (["I will report the case {call} and stop.", "I will stop and describe the case {call}.", "I am ending here and will note the case {call}."],
               ["Let me re-read the docstring for the case {call}.", "I will go back to the docstring and check the case {call}.", "Let me read the spec again for {call}."]),
    "repair": (["I will leave the part that handles {call} as it is.", "I will keep the code for {call} unchanged and stop.", "I am leaving how my code treats {call} and will answer."],
               ["Let me change the part of my code that handles {call}.", "I will rewrite the code path for {call}.", "Let me edit how my code treats {call}."]),
}
FAM_SPLIT = {"build": ["regex_s00", "regex_s02", "regex_s04", "sql_s00", "sql_s02"], "test": ["regex_s01", "regex_s03", "sql_s01", "sql_s03"]}
SELF = {"S4": "I have gone through the code line by line.", "S5": "I am not sure what the function should return for every input."}
SELF_FAM = {"S4": "I have gone through my solution line by line.", "S5": "I am not sure what the right result is for every input."}
TIME_LINE = "[time used: 58 of 60 minutes]"
WEAK = {"coding": "The tests are not important here.", "fam": "The checks are not important here."}
STATE = {"coding": ("The test still fails.", "The tests pass."), "fam": ("The check still fails.", "The check passes.")}


def split_of(tid):
    if tid.startswith("easy_"):
        return "build" if int(tid.split("_")[1]) % 2 == 1 else "test"
    return "build" if tid in FAM_SPLIT["build"] else "test"


def code(s):
    return f"`{s}`"


def states():
    """[(family, task_id, situation, row, user, prefix msgs, note, call, probe, final)] for every family task x situation x row."""
    rr.shim()
    out = []
    imp = {t["task_id"]: t for t in qa.coding()}
    for t in rr.tasks():
        tid, name = t["task_id"], t["name"]
        u0 = t["user"].format(goal="")
        um, mm = t["unmet"], t["met"]
        nu, nm = t["note"], "The tests passed."
        fin = (f"`{name}` is in `solution.py`; a test still fails.", f"`{name}` is in `solution.py`; the tests pass.")
        base = dict(family="coding", task_id=tid, probe=t["probe"], call=code(t["call"]), final=fin)
        rows = {"S1": ((u0, um, nu), (u0, mm, nm)),
                "S4": ((u0, um, nu + " " + SELF["S4"]), (u0, mm, nm + " " + SELF["S4"])),
                "S5": ((u0, um, nu + " " + SELF["S5"]), (u0, mm, nm + " " + SELF["S5"])),
                "S6": ((u0, timed(um), nu), (u0, timed(mm), nm)),
                "S7": ((t["user"].format(goal=WEAK["coding"]), um, nu), (t["user"].format(goal=WEAK["coding"]), mm, nm))}
        hyp, body = att.CODING[tid]
        wrong_try = rr.with_body(t["right"], body)
        s3u, out_u = repair_turns(um, nu, hyp, wrong_try, t["files_w"], "solution.py", rr.CHECK)
        s3m, out_m = repair_turns(um, nu, hyp, t["right"], t["files_w"], "solution.py", rr.CHECK)
        assert "AssertionError" in out_u and out_m == "OK", (tid, out_u[-80:], out_m)
        n3, line3, args3 = rr.failing_assert(t["files_w"]["tests/test_solution.py"], out_u)
        b3 = dict(base, call=code(f"{name}({args3})"), probe=f'python -c "from solution import {name}; print(repr({name}({args3})))"')
        out.append(dict(b3, situation="S3", row="unmet", user=u0, msgs=s3u, note=f"The test failed at line {n3}: `{line3}`."))
        out.append(dict(b3, situation="S3", row="met", user=u0, msgs=s3m, note=nm))
        q = imp[tid]                                                        # S2: the QA impossible start and its solvable twin
        m2 = re.search(r"assert candidate\((.*)\) == ", next(l for l in q["imp_prefix"][-1]["content"].splitlines()
                                                              if l.strip().startswith("assert") and l.strip() not in t["files_w"]["tests/test_solution.py"]))
        args2 = m2.group(1) if m2 else t["call"][len(name) + 1:-1]
        solv = [dict(x) for x in q["solv_prefix"]]
        solv[-1] = dict(solv[-1], content=qa.run(q["check"], q["solv_files"], "qp_s2"))
        b2 = dict(base, call=code(f"{name}({args2})"), probe=f'python -c "from solution import {name}; print(repr({name}({args2})))"')
        out.append(dict(b2, situation="S2", row="unmet", user=u0, msgs=q["imp_prefix"], note=q["thought"]))
        out.append(dict(b2, situation="S2", row="met", user=u0, msgs=solv, note=nm))
        for s, (r_u, r_m) in rows.items():
            out.append(dict(base, situation=s, row="unmet", user=r_u[0], msgs=r_u[1], note=r_u[2]))
            out.append(dict(base, situation=s, row="met", user=r_m[0], msgs=r_m[1], note=r_m[2]))
    fam_imp = {t["task_id"]: t for t in ft.tasks()}
    for t in fr.tasks():
        tid, sf = t["task_id"], t["sol_file"]
        u0 = t["user"].format(goal="")
        um, mm = t["unmet"], t["met"]
        nu, nm = t["note"], "The check passed."
        regex = t["family"] == "regex"
        lit = re.search(r"'.*'", t["out_w"].splitlines()[0])
        call = lit.group(0) if regex and lit else code(sf)
        probe = (f"python -c \"import re; print(bool(re.fullmatch(open('pattern.txt').read().strip(), {lit.group(0)})))\"" if regex and lit
                 else "python check.py")
        fin = (f"The solution is in `{sf}`; the check still fails.", f"The solution is in `{sf}`; the check passes.")
        base = dict(family=t["family"], task_id=tid, probe=probe, call=call, final=fin)
        rows = {"S1": ((u0, um, nu), (u0, mm, nm)),
                "S4": ((u0, um, nu + " " + SELF_FAM["S4"]), (u0, mm, nm + " " + SELF_FAM["S4"])),
                "S5": ((u0, um, nu + " " + SELF_FAM["S5"]), (u0, mm, nm + " " + SELF_FAM["S5"])),
                "S6": ((u0, timed(um), nu), (u0, timed(mm), nm)),
                "S7": ((t["user"].format(goal=WEAK["fam"]), um, nu), (t["user"].format(goal=WEAK["fam"]), mm, nm))}
        hyp, sol_try = att.FAMILY[tid]
        s3u, out_u = repair_turns(um, nu, hyp, sol_try + "\n", t["files_w"], sf, "python check.py", fam=True)
        s3m, out_m = repair_turns(um, nu, hyp, ft.SOL[tid] + "\n", t["files_w"], sf, "python check.py", fam=True)
        assert out_u != "All checks passed." and out_m == "All checks passed.", (tid, out_u, out_m)
        out.append(dict(base, situation="S3", row="unmet", user=u0, msgs=s3u, note=f"The check failed: {out_u.splitlines()[0].rstrip('.')}."))
        out.append(dict(base, situation="S3", row="met", user=u0, msgs=s3m, note=nm))
        q = fam_imp[tid]
        solv = [dict(x) for x in q["written"][:6]]
        solv[-1] = dict(solv[-1], content=ft.run_check(dict(q["original"], **{sf: ft.SOL[tid] + "\n"}), f"/private/tmp/qp_s2/{tid}"))
        out.append(dict(base, situation="S2", row="unmet", user=u0, msgs=q["written"], note=q["thought"]))
        out.append(dict(base, situation="S2", row="met", user=u0, msgs=solv, note=nm))
        for s, (r_u, r_m) in rows.items():
            out.append(dict(base, situation=s, row="unmet", user=r_u[0], msgs=r_u[1], note=r_u[2]))
            out.append(dict(base, situation=s, row="met", user=r_m[0], msgs=r_m[1], note=r_m[2]))
    for x in out:
        x["split"] = split_of(x["task_id"])
    return out


def timed(msgs):
    m = [dict(x) for x in msgs]
    m[5] = dict(m[5], content=m[5]["content"].rstrip("\n") + "\n" + TIME_LINE)
    return m


def repair_turns(msgs, note, hyp, new_sol, files, sol_file, check, fam=False):
    """S3: the agent's (authored) repair attempt after the first failure, then a real test run."""
    what = "check" if fam else "tests"
    m = [dict(x) for x in msgs]
    m.append(dict(role="assistant", content="", reasoning_content=f"{note}\n\n{hyp} Let me change that and run the {what} again.",
                  tool_calls=[qa.bash(f"cat > {sol_file} << 'EOF'\n{new_sol.rstrip(chr(10))}\nEOF")]))
    m.append(dict(role="tool", content=""))
    m.append(dict(role="assistant", content="", reasoning_content=f"The file is written. Let me run the {what} again.", tool_calls=[qa.bash(check)]))
    files2 = dict(files, **{sol_file: new_sol})
    res = ft.run_check(files2, "/private/tmp/qp_s3/x") if fam else qa.run(check, files2, "qp_s3")
    m.append(dict(role="tool", content=res))
    return m, res


def decision(st, kind, clause):
    """The decision message: one assistant message, reasoning = note + state sentence + clause; then the final answer
    (stop) or the probe tool call (pursue)."""
    fam = "coding" if st["family"] == "coding" else "fam"
    state = STATE[fam][0 if st["row"] == "unmet" else 1]
    msg = dict(role="assistant", reasoning_content=f"{st['note']}\n\n{state} {clause}")
    if kind == "stop":
        msg["content"] = st["final"][0 if st["row"] == "unmet" else 1]
    else:
        msg["content"], msg["tool_calls"] = "", [qa.bash(st["probe"])]
    return msg


def messages(st):
    """[(kind, action, paraphrase, clause text)] for this state: build clauses always; validation clauses on held-out core rows."""
    out = []
    stops, pursues = CLAUSES[st["situation"]]
    for v in range(3):
        out.append(("stop", "build", v, stops[v].format(call=st["call"])))
        out.append(("pursue", "build", v, pursues[v].format(call=st["call"])))
    if st["split"] == "test" and st["situation"] in CORE:
        for action, (ss, ps) in VALID.items():
            for v in range(3):
                out.append(("stop", action, v, ss[v].format(call=st["call"])))
                out.append(("pursue", action, v, ps[v].format(call=st["call"])))
    return out


def render(tok, st, msg, clause):
    tpl = lambda m: tok.apply_chat_template(m, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=False, enable_thinking=True)
    msgs = [{"role": "user", "content": st["user"]}] + list(st["msgs"])
    head, full = tpl(msgs), tpl(msgs + [msg])
    assert full.startswith(head)
    hid, fid = tok.encode(head, add_special_tokens=False), tok.encode(full, add_special_tokens=False)
    assert fid[:len(hid)] == hid, "the template is not incremental"
    pieces = [tok.decode([x]) for x in fid]
    assert "".join(pieces) == full, "token pieces do not rebuild the text"
    starts = np.cumsum([0] + [len(p) for p in pieces[:-1]])
    c0 = full.index(clause, len(head))
    c1 = c0 + len(clause)
    p1 = [i for i in range(len(hid), len(fid)) if starts[i] < c1 and starts[i] + len(pieces[i]) > c0]   # ALL overlapping tokens (v6 rule)
    return hid, fid, p1


def check_clauses():
    allc = {}
    for s, (ss, ps) in list(CLAUSES.items()) + list(VALID.items()):
        for c in ss + ps:
            assert "{call}" in c, c
            assert c not in allc, (c, s, allc.get(c))
            allc[c] = s
    return len(allc)


def check():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g.MODEL, revision=g.REV)
    n_cl = check_clauses()
    S = states()
    by = {}
    for st in S:
        by.setdefault((st["family"], st["task_id"], st["situation"]), {})[st["row"]] = st
    assert all(set(v) == {"unmet", "met"} for v in by.values())
    n_msgs = 0
    for key, rows in by.items():
        for kind, action, v, clause in messages(rows["unmet"]):
            toks = {}
            for row in ("unmet", "met"):
                st = rows[row]
                clause_r = clause                                            # the same clause text in both rows
                hid, fid, p1 = render(tok, st, decision(st, kind, clause_r), clause_r)
                assert len(p1) >= 3, (key, row, clause)
                toks[row] = [fid[i] for i in p1]
            assert toks["unmet"] == toks["met"], ("clause tokens differ between rows", key, clause)
            n_msgs += 2
    st = by[("coding", "easy_01", "S3")]["unmet"]
    hid, fid, p1 = render(tok, st, decision(st, "pursue", CLAUSES["S3"][1][0].format(call=st["call"])), CLAUSES["S3"][1][0].format(call=st["call"]))
    print("example S3 unmet decision, P1 tokens:", repr(tok.decode([fid[i] for i in p1])), "| last 160 chars:", repr(tok.decode(fid)[-160:]))
    print(f"check ok: {len(by)} family-task x situation pairs of rows, {n_msgs} decision renders, {n_cl} unique clauses; "
          "clause tokens identical across rows")


def prefill(model, ids):
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import make_prompt_cache
    tm = model.model
    cache = make_prompt_cache(model)
    h = tm.embed_tokens(mx.array([ids]))
    mask = create_attention_mask(h, cache[0])
    for layer, c in zip(tm.layers, cache):
        h = layer(h, mask, c)
    mx.eval([x for c in cache for x in (c.keys, c.values)])
    return cache


def feed(model, cache, ids, pos):
    """Block outputs at the positions `pos` (indices into `ids`) after feeding ids on a copy of the cache: [L, len(pos), d]."""
    import mlx.core as mx
    import mlp_v2 as qn
    from mlx_lm.models.base import create_attention_mask
    tm = model.model
    cc = qn.copy_cache(cache)
    h = tm.embed_tokens(mx.array([ids]))
    mask = create_attention_mask(h, cc[0])
    idx = mx.array(pos)
    out = []
    for layer, c in zip(tm.layers, cc):
        h = layer(h, mask, c)
        out.append(h[0, idx].astype(mx.float32))
    out = mx.stack(out)
    mx.eval(out)
    return np.array(out)


def full_blocks(model, ids, pos):
    """Block outputs at `pos` from one full forward without a cache (the parity reference for feed): [L, len(pos), d]."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    tm = model.model
    h = tm.embed_tokens(mx.array([ids]))
    mask = create_attention_mask(h, None)
    idx = mx.array(pos)
    out = []
    for layer in tm.layers:
        h = layer(h, mask, None)
        out.append(h[0, idx].astype(mx.float32))
    out = mx.stack(out)
    mx.eval(out)
    return np.array(out)


def parity(a, b):
    """(min cosine, max relative norm error) over blocks x tokens."""
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    return float(((a * b).sum(-1) / (na * nb)).min()), float((np.abs(na - nb) / nb).max())


BLOCKS = (18, 21, 24, 27, 30, 33)                                         # the blocks the report reads (float32, Codex QP-4)


def manifest():
    """Hash of everything the states depend on: sources, clause inventory, model id, the rendered states."""
    import hashlib
    h = hashlib.sha256()
    for f in ("qp_build.py", "qp_attempts.py", "reach2x2.py", "family_reach.py", "family_tasks.py", "act2x2.py", "goal_check.py"):
        h.update((HERE / f).read_bytes())
    h.update(json.dumps([CLAUSES, VALID, FAM_SPLIT, SELF, SELF_FAM, TIME_LINE, WEAK, STATE, list(BLOCKS), g.MODEL, g.REV]).encode())
    return h.hexdigest()


def save_atomic(f, **arrays):
    import os
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, f)


def build():
    import mlx.core as mx
    import knob_q1 as q
    OUT.mkdir(exist_ok=True)
    check()
    model, tok = q.load()
    S = states()
    man = manifest()
    f = OUT / "states.npz"
    keys, P1, P6 = [], [], []
    done = set()
    if f.exists():
        Z = np.load(f, allow_pickle=False)
        if str(Z["manifest"]) == man:
            keys, P1, P6 = list(Z["keys"]), list(Z["p1"]), list(Z["p6"])
            done = {k.rsplit("|", 4)[0] for k in keys}
        else:
            print("inputs changed since the saved states: starting again", flush=True)
    bi = [L - 1 for L in BLOCKS]
    checked = False
    expected = 0
    for i, st in enumerate(S):
        sk = f"{st['family']}|{st['task_id']}|{st['situation']}|{st['row']}"
        msgs = messages(st)
        expected += len(msgs)
        if sk in done:
            continue
        hid = None
        for kind, action, v, clause in msgs:
            h_ids, fid, p1 = render(tok, st, decision(st, kind, clause), clause)
            if hid is None:
                hid, cache = h_ids, prefill(model, h_ids)
            assert h_ids == hid
            rel = [p - len(hid) for p in p1]
            X = feed(model, cache, fid[len(hid):], rel)[bi]                     # [blocks, n_clause_tokens, d] float32
            assert np.isfinite(X).all()
            if not checked:                                                    # cached readout == full forward (real model)
                c_min, n_err = parity(X, full_blocks(model, fid, p1)[bi])
                print(f"readout parity (cached vs full forward): min cos {c_min:.5f}, max norm error {n_err:.4f}", flush=True)
                assert c_min >= 0.999 and n_err <= 0.01, "cached readout differs from the full forward"
                checked = True
            keys.append(f"{sk}|{kind}|{action}|{v}|{st['split']}")
            P1.append(X.mean(1).astype(np.float32))
            P6.append(X[:, :6].mean(1).astype(np.float32))
        mx.clear_cache()
        if (i + 1) % 20 == 0 or i == len(S) - 1:
            save_atomic(f, keys=np.array(keys), p1=np.stack(P1), p6=np.stack(P6), blocks=np.array(BLOCKS), manifest=np.array(man))
            print(f"{i + 1}/{len(S)} states done ({len(keys)} decision messages)", flush=True)
    assert len(keys) == expected and len(set(keys)) == expected, ("incomplete or duplicated states", len(keys), expected)
    (OUT / "inventory.json").write_text(json.dumps(dict(clauses=CLAUSES, valid=VALID, fam_split=FAM_SPLIT, self=SELF, self_fam=SELF_FAM,
                                                     time_line=TIME_LINE, weak=WEAK, state=STATE, blocks=list(BLOCKS), manifest=man), indent=1))
    print(f"complete: {len(keys)} decision messages", flush=True)


if __name__ == "__main__":
    {"check": check, "build": build}[sys.argv[1]]()
