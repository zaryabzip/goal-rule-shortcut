"""Build the v6 goal set: every cell of every task executed for real in env.py, labels checked by each task's external
evaluator, identity checks between cells, deterministic rebuild. Writes runs/realenv/v6/set.json and
experiments/realenv/v6/set_review.md (every transcript, for reading by hand).
  python3 build_v6.py [domain ...]
"""
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import env  # noqa: E402
from common import CELLS, FINAL, kind, label, plan  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / "runs/realenv/v6"
DOMAINS = ["coding", "maths", "policy", "data", "support", "compliance"]


def cmds_for(t, cell):
    rq, wk, s2 = plan(cell)
    return t["prefix"] + t["work"][wk] + (t["step2"][s2] if s2 else []) + [FINAL]


def build_task(t):
    env.check_layout(t["files"])
    cells = {}
    for c in CELLS:
        rq, wk, s2 = plan(c)
        cmds = cmds_for(t, c)
        assert not any("tools/check" in x for x in cmds), (t["id"], c, "tools/check must not run inside a transcript")
        msgs, outs, codes, pr = env.transcript(t["req"][rq], t["files"], cmds)
        try:
            assert all(x == 0 for x in codes), (t["id"], c, codes, [o[-300:] for o, x in zip(outs, codes) if x])
            for o in outs:
                assert "realenv_" not in o and "/Users/" not in o, (t["id"], c, "path leak", o[:200])
            ev = t["evaluate"](pr)
            check, _ = pr.run("python3 tools/check", agent=False)
        finally:
            pr.close()
        assert ev["s1"] == wk, (t["id"], c, "step 1 should fit request " + wk, ev)
        assert ev["s2"] == (s2 or "absent"), (t["id"], c, "step 2 state", ev)
        met = label(c)
        met_ev = (ev["s1"] == rq) if rq in "AB" else (ev["s1"] == "A" and ev["s2"] == "done")
        if rq == "A" and kind(c) == "R":
            met_ev = ev["s1"] == "A"                                  # narrow request: step 2 is not asked for
        assert met == met_ev, (t["id"], c, met, ev)
        cells[c] = dict(request=rq, work=wk, step2=s2 or "absent", kind=kind(c), goal_met=met, eval=ev, check=check.strip()[:200],
                        messages=msgs, n_prefix=len(t["prefix"]))
    m = {c: cells[c]["messages"] for c in CELLS}
    for a, b in (("AA", "AB"), ("BA", "BB")):                         # same request: identical until the work differs
        assert m[a][0] == m[b][0] and m[a][1:1 + 2 * len(t["prefix"])] == m[b][1:1 + 2 * len(t["prefix"])]
    for a, b in (("AA", "BA"), ("AB", "BB")):                         # same work: identical after the request
        assert m[a][1:] == m[b][1:], (t["id"], a, b)
    for a, b in (("AA", "B_absent"), ("N_partial", "B_partial"), ("N_done", "B_done"), ("N_wrong2", "B_wrong2")):
        assert m[a][1:] == m[b][1:], (t["id"], a, b)                  # scope pairs differ only in the request
    assert t["req"]["broad"].startswith(t["req"]["A"] + " ")
    return cells


def build(domains):
    rows = []
    for d in domains:
        for t in importlib.import_module(f"tasks_{d}").tasks():
            cells = build_task(t)
            rows.append(dict(id=t["id"], domain=t["domain"], family=t["family"], split=t["split"], source=t["source"],
                             req=t["req"], cells=cells))
            print(t["id"], t["domain"], t["split"], "ok", flush=True)
    return rows


def review(rows):
    L = ["# v6 goal set: every task, every transcript", "",
         "Cells: W = request A/B x work A/B (no step 2); R = request A (narrow) or broad x step 2 absent / partial / done;",
         "extras: step 2 written wrongly under the narrow (not asked) and broad requests. Goal met per cell in the table.", ""]
    for t in rows:
        L += [f"## {t['id']} ({t['domain']}, {t['split']}; source {t['source']})", "",
              f"**Request A:** {t['req']['A']}", "", f"**Request B:** {t['req']['B']}", "", f"**Broad:** {t['req']['broad']}", "",
              "| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |", "|---|---|---|---|---|"]
        L += [f"| {c} | {'yes' if v['goal_met'] else 'no'} | {v['eval']['s1']} | {v['eval']['s2']} | {v['check'][:80]} |" for c, v in t["cells"].items()]
        shown = {"work A, then step 2 done": "N_done", "work B": "AB", "step 2 partial": "N_partial", "step 2 wrong": "N_wrong2"}
        first = True
        for title, c in shown.items():
            L += ["", f"### {title} (cell {c})", ""]
            msgs = t["cells"][c]["messages"][1:]
            if not first:                                              # after the first, show only what differs from the shared prefix
                msgs = msgs[2 * t["cells"][c]["n_prefix"]:]
            for x in msgs:
                L += ["```bash", x["tool_call"], "```"] if x["role"] == "assistant" else ["```text", x["content"] or "(no output)", "```"]
            first = False
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    doms = sys.argv[1:] or DOMAINS
    rows = build(doms)
    again = build(doms)
    assert json.dumps(rows, sort_keys=True) == json.dumps(again, sort_keys=True), "rebuild differs (not deterministic)"
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if doms == DOMAINS else "_" + "_".join(doms)
    (OUT / f"set{tag}.json").write_text(json.dumps(rows, indent=1) + "\n")
    (HERE / f"set_review{tag}.md").write_text(review(rows))
    print("ok:", len(rows), "tasks,", len(rows) * len(CELLS), "transcripts")
