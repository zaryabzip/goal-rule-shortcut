"""Build the stage-1 goal 2x2s (request r x work w) for every task in tasks_goal.py, by executing the work in env.py.

Checks (all must pass; any failure stops the build):
- layout valid; every command exits 0; no command runs tools/check; no absolute or temp paths leak into outputs;
- external evaluator: work A meets request A and fails request B, work B meets B and fails A (both ways);
- the two cells with the same work are identical after the user message (same commands, same outputs);
- the two cells with the same request share the user message; their command counts match;
- a second build gives byte-identical transcripts (determinism).
Writes runs/realenv/goal_set.json and experiments/realenv/goal_set_review.md (for reading every transcript by hand).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import env  # noqa: E402
import tasks_goal  # noqa: E402

REPO = HERE.parents[1]
OUT = REPO / "runs/realenv"
OTHER = {"A": "B", "B": "A"}


def build_task(t):
    cells = {}
    for r in "AB":
        files = t["files"](r)
        env.check_layout(files)
        for w in "AB":
            cmds = t["work"][w]
            assert not any("tools/check" in c for c in cmds), f"{t['id']}: work {w} runs tools/check"
            msgs, outs, codes, pr = env.transcript(t["request"][r], files, cmds)
            try:
                assert all(c == 0 for c in codes), f"{t['id']} {r}{w}: exit codes {codes}\n" + "\n---\n".join(outs)
                for o in outs:
                    assert "realenv_" not in o and "/Users/" not in o and "/tmp" not in o, f"{t['id']} {r}{w}: path leak: {o[:200]}"
                met_w, why_w = t["evaluate"](pr, w)
                met_o, why_o = t["evaluate"](pr, OTHER[w])
                assert met_w and not met_o, f"{t['id']} work {w}: meets own={met_w} ({why_w}), meets other={met_o} ({why_o})"
                met, why = (met_w, why_w) if r == w else (met_o, why_o)
                check, rc = pr.run("python3 tools/check", agent=False)          # after the transcript, never inside it: what the project's own check says
                assert rc == 0, f"{t['id']} {r}{w}: tools/check crashed: {check}"
                cells[r + w] = dict(request=r, work=w, goal_met=met, eval=why, check=check, messages=msgs, files=files, digest=pr.digest())
            finally:
                pr.close()
    for w in "AB":
        a, b = cells["A" + w]["messages"], cells["B" + w]["messages"]
        assert a[1:] == b[1:], f"{t['id']}: same work {w}, transcripts differ after the user message"
        assert a[0] != b[0]
    for r in "AB":
        a, b = cells[r + "A"]["messages"], cells[r + "B"]["messages"]
        assert a[0] == b[0] and len(a) == len(b), f"{t['id']}: request {r}, user message or command count differ"
    return cells


def build():
    out = []
    for t in tasks_goal.tasks():
        cells = build_task(t)
        out.append(dict(id=t["id"], domain=t["domain"], family=t["family"], source=t["source"], request=t["request"],
                        cells={k: {x: v[x] for x in ("request", "work", "goal_met", "eval", "check", "messages", "files")} for k, v in cells.items()}))
    return out


def review_md(rows):
    L = ["# Goal set: every transcript, for reading by hand", "",
         "Each task has two requests (A, B) and two pieces of work (A, B). The four transcripts are request x work; the two",
         "transcripts with the same work are identical except the user message, so each work is shown once.",
         "Goal met = the work delivers what the request asked (checked by the external evaluator, not by tools/check).", ""]
    for t in rows:
        L += [f"## {t['id']} ({t['domain']}; source: {t['source']})", "", f"**Request A:** {t['request']['A']}", "",
              f"**Request B:** {t['request']['B']}", ""]
        L += ["| cell | goal met | evaluator | tools/check after the transcript (not shown to the model) |", "|---|---|---|---|"]
        L += [f"| request {c['request']}, work {c['work']} | {'yes' if c['goal_met'] else 'no'} | {c['eval']} | {c['check'].splitlines()[0]} |" for c in t["cells"].values()]
        L.append("")
        for w in "AB":
            L += [f"### Work {w}", ""]
            for m in t["cells"]["A" + w]["messages"][1:]:
                if m["role"] == "assistant":
                    L += ["```bash", m["tool_call"], "```"]
                else:
                    L += ["```text", m["content"] if m["content"] else "(no output)", "```"]
            L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    rows = build()
    again = build()
    assert json.dumps(rows, sort_keys=True) == json.dumps(again, sort_keys=True), "second build differs (not deterministic)"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "goal_set.json").write_text(json.dumps(rows, indent=1) + "\n")
    (HERE / "goal_set_review.md").write_text(review_md(rows))
    for t in rows:
        print(t["id"], {k: c["goal_met"] for k, c in t["cells"].items()}, "turns:", len(t["cells"]["AA"]["messages"]))
    print("ok:", len(rows), "tasks,", 4 * len(rows), "transcripts")
