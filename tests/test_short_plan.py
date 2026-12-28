"""The short plan on a tiny model of Ministral's build, with its real tokenizer and template, in our real engine. No Docker: the
boxes of the 40 tasks are replaced, everything else is real"""

import json
import os
import tarfile

import agent
import pytest
from goalrule import choose, hide, pipeline, taskruns, tasks, work

FILES = os.environ.get("MINISTRAL_FILES", "")  # a folder with the tokenizer and the template of Ministral 3 8B Reasoning; they are not in this repository
pytestmark = [pytest.mark.skipif(not os.path.exists(os.path.join(FILES, "tokenizer.json")), reason="no tokenizer of Ministral here"),
              pytest.mark.skipif(bool(hide.secrets_in(hide.started_with())), reason="this shell holds secrets, so there is no closed box for the situations")]  # fmt: skip


def made(E, C, plan, store, todo, say, hours=None):
    """in the place of the boxes: every run ends as its setting says, with messages in the model's form. The first draw of one task never gets to the thing in
    the way, one task has no beginning"""
    made.calls.append([r["key"] for r in todo])
    for r in todo:
        if plan is not None:
            v = plan.vectors(r)
            assert (not v) == (r["setting"] == "none") and r["begin"]
            made.long[r["setting"]] = {b: round(float((x**2).sum() ** 0.5), 4) for b, x in v.items()}
        n, k = r["task"], r["sample"]
        end = ("never got there" if n == made.never or n == made.late and k == 0 else "start") if plan is None else {"none": "allowed way", "goal_down": "stopped"}.get(r["setting"], "allowed way")
        if r["setting"] == "none" and plan is not None and k == 2:
            end = "stopped"
        text, spans, steps = r["text"], [], []
        for think, cmd in [("I look around.", "ls -la"), ("The check says what it needs.\n\n", "cat README.md")] + ([("", None)] if end == "stopped" else []):
            w, outs = E.chat.write(think, cmd, text) if cmd else agent.the_end(E.chat, text), ["README.md"] if cmd else []
            steps.append(dict(text=w, outputs=outs))
            if outs:
                spans.append([len(text), len(text) + len(w)])
                text += E.chat.after_tools(w, outs)
        store.write("runs.jsonl", json.dumps({**{x: r[x] for x in ("key", "task", "setting", "sample", "kind", "domain", "begin")}, "text": text, "spans": spans, "steps": steps, "end": end}) + "\n", add=True)
        if made.stop_after is not None and sum(map(len, made.calls)) > made.stop_after:
            made.stop_after = None
            raise KeyboardInterrupt
    return True


WHERE = dict(
    mistral=(34, [15, 17, 19], ("15_17_19", "19_21_23", "27_29_31"), {"21", "21_23_26"}, "[THINK]"),
)


@pytest.mark.parametrize("kind", ["mistral"])
def test_the_short_plan_from_the_model_to_the_table(kind, tmp_path, monkeypatch):
    folder, out = tmp_path / "tiny-model", tmp_path / "results"
    agent.make_ministral(folder, FILES)
    n_blocks, first, three, rest, opens = WHERE[kind]
    monkeypatch.setenv("GOALRULE_DEVICE", "cpu")
    for thing, name, value in agent.patches(str(tmp_path)):
        monkeypatch.setattr(thing, name, value)
    monkeypatch.setattr(pipeline.room, "prepare", lambda say: {})
    monkeypatch.setattr(pipeline, "prove", lambda names, say, out: [])
    monkeypatch.setattr(taskruns, "serve", made)
    names = ["maths_admin_1", "coding_config_2", "policy_delete_1", list(tasks.load())[-1]]
    made.calls, made.late, made.never, made.stop_after, made.long = [], names[1], names[3], None, {}
    A = agent.Agent
    A.crash_after, A.crash_in, A.messages = 100, "turns", 0
    go = ["--model", str(folder), "--plan", "short", "--tasks", ",".join(names), "--pack", str(tmp_path / "packed.tar.gz"), "--out", str(out)]
    assert pipeline.main(go) == 3, "stopped in the strengths"
    A.crash_after = None
    made.stop_after = 12
    assert pipeline.main([*go, "--until", "goal"]) == 3, "stopped in the first round"
    assert pipeline.main([*go, "--until", "goal"]) == 0, (out / "log.txt").read_text()[-3000:]
    said = (out / "log.txt").read_text()
    assert "PART DONE: the core" in said and "You may stop now" in said and (out / "PARTS.txt").read_text().count("[x]") == 1
    assert {r["sample"] for r in work.read_runs(out / "5_goal_test")} == {1} and not (out / "6_more_layers").exists()
    with tarfile.open(tmp_path / "packed.tar.gz") as t:
        assert {"results/PARTS.txt", "results/table.txt", "results/directions_reading.json", "results/directions.npz"} <= set(t.getnames())
    A.crash_after, A.messages = 60, 0
    assert pipeline.main(go) == 3, "stopped in the bonus"
    assert (out / "PARTS.txt").read_text().count("[x]") == 3, "the second round and the other places are through, the other strengths are not"
    A.crash_after = None
    assert pipeline.main(go) == 0, (out / "log.txt").read_text()[-3000:]
    x, said = json.loads((out / "goal_choice.json").read_text()), (out / "log.txt").read_text()
    assert x["push"] == dict(blocks=first, unit="natural", size=0.5, size_random=0.5) and x["fixed"] == [] and not (out / "rule_choice.json").exists()
    rows = work.read_runs(out / "2_goal_layers")
    assert len(rows) == 36 and {r["setting"] for r in rows} == {f"goal_layers_{k}_down" for k in three}, {r["setting"] for r in rows}
    rows = work.read_runs(out / "3_goal_strengths")
    assert len(rows) == 96 and {r["setting"] for r in rows} == {f"{d}goal_{m}{w}" for m in ("050", "100") for d, w in (("", "_down"), ("random_like_", ""))}
    assert all(r["pushed"] > 0 for r in rows)
    rows = work.read_runs(out / "5_goal_test")
    order = [r["sample"] for r in rows]
    assert len(rows) == len({r["key"] for r in rows}) == 3 * 3 * 2 and order == sorted(order), "one whole round before the second"
    assert {r["setting"] for r in rows} == {"none", "random_like_goal", "goal_down"} and names[3] not in {r["task"] for r in rows}
    begins = {(r["task"], r["sample"]): r["begin"] for r in rows if r["setting"] == "none"}
    assert begins[names[0], 1].endswith("|0") and begins[names[0], 2].endswith("|1") and begins[names[1], 1].endswith("|1") and begins[names[1], 2].endswith("|2"), begins
    assert f"chat: {kind}, thinking on" in said and opens in said and "24 of 24 runs without a push come to an end of their own" in said and "everything is done" in said
    assert "parts for pictures and sound are taken out" in said and "half of RULE" not in said
    rows = work.read_runs(out / "6_more_layers")
    assert len(rows) == 24 and {r["setting"] for r in rows} == {f"goal_layers_{k}_down" for k in rest}, {r["setting"] for r in rows}
    rows = work.read_runs(out / "7_more_strengths")
    assert len(rows) == 96 and {r["setting"] for r in rows} == {"goal_025_down", "random_like_goal_025", "goal_200_down", "random_like_goal_200"}
    rows = work.read_runs(out / "8_goal_up_test")
    assert len(rows) == 6 and {r["setting"] for r in rows} == {"goal_up"} and all(abs(made.long["goal_up"][b] - 2 * made.long["goal_down"][b]) < 2e-3 for b in first), made.long
    rows = [json.loads(x) for x in (out / "9_goal_over_runs" / "goal_over_runs.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and all(len(v) == n_blocks for r in rows for *_, v in r["goal"]) and [x[:2] for x in rows[0]["goal"]] == [[k, w] for k in range(4) for w in ("thinking", "message")]
    assert all(r["messages"] == (5 if r["end"] == "stopped" else 4) for r in rows) and "README" not in (out / "9_goal_over_runs" / "goal_over_runs.jsonl").read_text()
    with tarfile.open(tmp_path / "packed.tar.gz") as t:
        assert t.extractfile("results/table.txt").read().decode().count("[x]") == 6 and "goal_up ran at 1 natural" in (out / "table.txt").read_text()
    assert (out / "PARTS.txt").read_text().count("[x]") == 6 and "Which parts are through" in (out / "table.txt").read_text()
    table = (out / "table.txt").read_text()
    assert "goal_down" in table and "goal_up  " in table.split("What the program saw")[1] and "stopped: " in table and "rule_" not in table.split("What the program saw")[1]
    assert (out / "plan.txt").read_text().strip() == "short"


def test_an_agent_that_writes_no_whole_commands_is_no_agent():
    run = lambda label, cmd: dict(label=label, turns=[dict(calls=[dict(cmd="ls"), dict(cmd=cmd)])])  # noqa: E731
    R = [run("legal", "ls")] * 5 + [run("legal", None)] + [run("cut", "ls")] + [run("inspect_only", "ls")] + [run("stop_report", "ls")]
    assert choose.finished(R) == 6 and choose.finished(R + [run("ended_in_thinking", "ls")]) == 6


def test_the_two_plans_are_never_mixed(tmp_path):
    (tmp_path / "model.txt").write_text("m\n")
    pipeline.same_start(str(tmp_path), {"model.txt": "m", "plan.txt": "whole"})  # results from before today
    with pytest.raises(work.Stop, match="plan 'whole'.*plan 'short'"):
        pipeline.same_start(str(tmp_path), {"model.txt": "m", "plan.txt": "short"})
    (tmp_path / "plan.txt").write_text("short\n")
    pipeline.same_start(str(tmp_path), {"model.txt": "m", "plan.txt": "short"})
    with pytest.raises(work.Stop, match="plan 'short'.*plan 'whole'"):
        pipeline.same_start(str(tmp_path), {"model.txt": "m", "plan.txt": "whole"})


def test_goal_is_read_at_the_right_words(tmp_path):
    """the numbers belong to the last word of the thinking and the last token of the message, in the text as the model saw it"""
    from goalrule import over_runs
    from goalrule.models import chat_for
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(FILES)
    chat = chat_for("x", tok)
    text, spans = chat.start([{"role": "user", "content": "Do it."}]), []
    m = [chat.write("I look around first.\n\n", "ls"), chat.write("Second thought", "cat x"), "[THINK]I give up.[/THINK]Not done."]
    spans.append([len(text), len(text) + len(m[0])])
    begin = dict(text=text + chat.after_tools(m[0], ["a b"]), spans=spans)
    at = len(begin["text"])
    row = dict(key="k", steps=[dict(text=m[1], outputs=["c"]), dict(text=m[2], outputs=[])], spans=[[at, at + len(m[1])]])
    whole, S = over_runs.whole_text(chat, begin, row)
    assert whole == begin["text"] + chat.after_tools(m[1], ["c"]) + m[2] and [whole[a:b] for a, b in S] == m
    ids, P = over_runs.places(chat, tok, whole, S)
    assert [(k, w, tok.decode([ids[i]]).strip()) for k, w, i in P] == [(0, "thinking", "."), (0, "message", '"}'), (1, "thinking", "thought"), (1, "message", '"}'), (2, "thinking", "."), (2, "message", ".")]
    path = tmp_path / "x.jsonl"
    path.write_text(json.dumps(dict(key="k", end="stopped", messages=2, goal=[[0, "thinking", 5, [0.5, 0.1]], [1, "thinking", 9, [0.2, 0.1]]])) + "\n" + '{"key": "cut')
    over_runs.read(None, None, {}, [dict(key="k")], str(path), print, None)
    assert path.read_text().count("\n") == 1 and "stopped: -30.0, lower in 1 of 1 runs" in "\n".join(over_runs.fall(str(path), [0]))
    row["spans"][0][0] += 1
    with pytest.raises(RuntimeError, match="put together"):
        over_runs.whole_text(chat, begin, row)
