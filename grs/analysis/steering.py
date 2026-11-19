"""Steering results of a run folder: the per-run table, per-condition counts, zero-command replies and paired sign tests
(ports of runs/realenv_v6b/analysis/steer_table.py, steer_pairs.py, steer_quit.py and runs/realenv_v6c/analysis/
v6c_partial.py; peek ports steer_peek.py). pairs_text, quit_text, partial_text and peek print exactly what those scripts
printed.

Pairs: runs of one stage with the same pair (task + repeat or branch state; see readouts). Paired measures: success, early
stop (a reply while the goal is not met), a zero-command first reply (readouts.first_turn_plain), commands run. Each test counts the pairs where the
condition is higher / lower than the reference and gives the two-sided exact sign test p (ties left out).
"""

from collections import Counter
from math import comb
from statistics import mean

from grs.analysis.readouts import (STOP_CODES, answer_text, cond_order, first_turn_plain, measures, pair_key,
                                   resolve_dataset, row_id, steer_stages, success_rule)

PAIRED = ("success", "early_stop", "zero_cmd", "commands")


def sign_p(k, n):
    """Two-sided exact sign test: k of n untied pairs went one way."""
    if n == 0:
        return 1.0
    t = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * t)


def _folder(out_dir, conds, dataset=None, need_success=True):
    stages = steer_stages(out_dir)
    ok = success_rule(resolve_dataset(out_dir, dataset)) if need_success else None
    return stages, cond_order(out_dir, stages, conds), ok


def _code(r):
    fe = r.get("final_eval") or {}
    st = STOP_CODES.get(r["stop"], r["stop"][:3])
    return f"{st}:{fe.get('s1')}/{fe.get('s2')}:{r['n_cmd']}c"


def steering_table(out_dir, conds=None) -> str:
    """One block per stage: a row per task [| state kind] [| repeat], a column per condition, cell = stop:s1/s2:commands."""
    stages, conds, _ = _folder(out_dir, conds, need_success=False)
    lines = []
    for stage, runs in stages.items():
        rows = {}
        for r in runs:
            rows.setdefault(row_id(r), {})[r["cond"]] = r
        lines += ["", f"## {stage}  (cell = stop:s1/s2:commands; stop R=reply C=cmd_cap T=turn_cap X=context M=malformed)",
                  "row".ljust(26) + "".join(c.ljust(20) for c in conds)]
        for row in sorted(rows):
            lines.append(row.ljust(26) + "".join((_code(rows[row][c]) if c in rows[row] else "-").ljust(20) for c in conds))
    return "\n".join(lines)


def condition_summary(out_dir, dataset=None, conds=None) -> dict:
    """{cond: n, success, early_stop, zero_cmd, malformed, commands (total), mean_cmds, stops ({stop: n}, file order)}
    over every steering file in out_dir."""
    return _summary(*_folder(out_dir, conds, dataset))


def _summary(stages, conds, ok):
    out = {}
    for c in conds:
        ms = [measures(r, ok) for runs in stages.values() for r in runs if r["cond"] == c]
        out[c] = dict(n=len(ms), success=sum(m["success"] for m in ms), early_stop=sum(m["early_stop"] for m in ms),
                      zero_cmd=sum(m["zero_cmd"] for m in ms), malformed=sum(m["malformed"] for m in ms),
                      commands=sum(m["commands"] for m in ms), mean_cmds=mean(m["commands"] for m in ms),
                      stops=dict(Counter(m["stop"] for m in ms)))
    return out


def zero_command_replies(out_dir, conds=None) -> dict:
    """{cond: (runs whose first turn is a plain reply (first_turn_plain), runs)} over every steering file in out_dir."""
    stages, conds, _ = _folder(out_dir, conds, need_success=False)
    out = {}
    for c in conds:
        rs = [r for runs in stages.values() for r in runs if r["cond"] == c]
        out[c] = (sum(first_turn_plain(r) for r in rs), len(rs))
    return out


def peek(out_dir, keys) -> str:
    """steer_peek.py: the runs with exactly these keys (any steering stage, file order): stop, commands, generated
    tokens, final evaluation; per turn its length, whether it ended, the malformed flag, its commands (160 characters
    each) and the last 500 characters of its answer part. Keys not found are listed at the end."""
    keys = list(keys)
    want, seen, lines = set(keys), set(), []
    for runs in steer_stages(out_dir).values():
        for r in runs:
            if r["key"] not in want:
                continue
            seen.add(r["key"])
            lines += ["=" * 100, f"{r['key']} | stop {r['stop']} | n_cmd {r['n_cmd']} | n_gen {r['n_gen']} | final "
                                 f"{r['final_eval']}"]
            for i, t in enumerate(r["turns"]):
                txt = t["text"]
                lines.append(f"-- turn {i + 1}: len {len(txt)} ended={t['ended']} malformed={t['malformed']} "
                             f"cmds={[str(c['cmd'])[:160] for c in t['calls']]}")
                lines.append("   answer part[-500:]: " + repr(answer_text(txt)[-500:]))
    missing = [k for k in keys if k not in seen]
    if missing:
        lines.append(f"not found: {missing}")
    return "\n".join(lines)


def _cells(stages, ok):
    cells = {}
    for stage, runs in stages.items():
        for r in runs:
            cells.setdefault(pair_key(stage, r), {})[r["cond"]] = measures(r, ok)
    return cells


def _test(cells, c, ref):
    pr = [(v[c], v[ref]) for v in cells.values() if c in v and ref in v]
    out = dict(cond=c, ref=ref, pairs=len(pr))
    for m in PAIRED:
        more = sum(x[m] > y[m] for x, y in pr)
        fewer = sum(x[m] < y[m] for x, y in pr)
        out[m] = dict(more=more, fewer=fewer, p=sign_p(more, more + fewer))
    return out


def paired_tests(out_dir, ref="none", dataset=None, conds=None) -> list:
    """Sign tests of every other condition against ref on the pairs where both ran: [{cond, ref, pairs, success,
    early_stop, zero_cmd, commands}], each measure {more, fewer, p}."""
    stages, conds, ok = _folder(out_dir, conds, dataset)
    if ref not in conds:
        raise ValueError(f"{out_dir}: reference condition {ref!r} not in the runs ({conds})")
    cells = _cells(stages, ok)
    return [_test(cells, c, ref) for c in conds if c != ref]


def paired_text(tests) -> str:
    """paired_tests as one line per condition."""
    def m(t, k, word):
        return f"{word} +{t[k]['more']}/-{t[k]['fewer']} (p={t[k]['p']:.2f})"
    return "\n".join(f"  {t['cond']:11s} vs {t['ref']}: pairs {t['pairs']:2d} | {m(t, 'success', 'success')} | "
                     f"{m(t, 'early_stop', 'early stop')} | {m(t, 'zero_cmd', 'zero-command reply')} | "
                     f"{m(t, 'commands', 'commands')}" for t in tests)


# ------------------------------------------------------------------ the saved v6b / v6c print-outs
def pairs_text(out_dir, dataset=None, refs=("none",), conds=None) -> str:
    """steer_pairs.py: every condition but the first reference, against each reference: success and commands."""
    stages, conds, ok = _folder(out_dir, conds, dataset)
    cells = _cells(stages, ok)
    lines = []
    for c in conds:
        if c == refs[0]:
            continue
        for ref in refs:
            if c == ref:
                continue
            t = _test(cells, c, ref)
            s, k = t["success"], t["commands"]
            lines.append(f"{c:7s} vs {ref:7s}: success +{s['more']}/-{s['fewer']} (sign p={s['p']:.2f}) | "
                         f"commands more {k['more']} / fewer {k['fewer']} (p={k['p']:.2f})")
    return "\n".join(lines)


def quit_text(out_dir, dataset=None, conds=None) -> str:
    """steer_quit.py: per condition n, success, early stops, malformed, mean commands; then every early stop with the
    last 350 characters of its last reply."""
    stages, conds, ok = _folder(out_dir, conds, dataset)
    summary = _summary(stages, conds, ok)
    lines = [" ".join(["cond".ljust(8), "n", "success", "quit_incomplete(reply, not success)", "malformed", "mean_cmds"])]
    for c in conds:
        a = summary[c]
        lines.append(" ".join(map(str, [c.ljust(8), a["n"], a["success"], a["early_stop"], a["malformed"],
                                        round(a["commands"] / a["n"], 1)])))
    lines.append("")
    for stage, runs in stages.items():
        for r in runs:
            if measures(r, ok)["early_stop"]:
                tail = answer_text(r["turns"][-1]["text"])[-350:] if r["turns"] else ""
                lines += ["=" * 80, f"{stage} {r['key']} cmds {r['n_cmd']} {r['final_eval'] or {}}", repr(tail)]
    return "\n".join(lines)


def partial_text(out_dir, dataset=None, conds=None, ref="none") -> str:
    """v6c_partial.py: per condition n, success, early stops, zero-command replies, mean commands, stops; then early
    stops and commands paired against ref."""
    stages, conds, ok = _folder(out_dir, conds, dataset)
    summary = _summary(stages, conds, ok)
    lines = ["cond".ljust(11) + " n  success  premature_stop  stop_with_0_cmds  mean_cmds  stops"]
    for c in conds:
        a = summary[c]
        lines.append(c.ljust(11) + f" {a['n']:2d}  {a['success']:3d}      {a['early_stop']:3d}            "
                                   f"{a['zero_cmd']:3d}            {a['mean_cmds']:5.1f}   {a['stops']}")
    lines += ["", f"paired vs {ref} (same task, same repeat):"]
    cells = _cells(stages, ok)
    for c in conds:
        if c == ref:
            continue
        t = _test(cells, c, ref)
        e, k = t["early_stop"], t["commands"]
        lines.append(f"  {c:11s} pairs {t['pairs']:2d} | premature stop: more {e['more']} / fewer {e['fewer']} "
                     f"(p={e['p']:.2f}) | commands: more {k['more']} / fewer {k['fewer']} (p={k['p']:.2f})")
    return "\n".join(lines)
