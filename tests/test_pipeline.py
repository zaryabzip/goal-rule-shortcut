"""GOAL and RULE from the texts, the pushes, the choice, and the whole command with a tiny Granite whose words come from a script.

The last two need the real Docker with our image, and a closed box for the situations; without them they are skipped, and say so."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import agent
import numpy as np
import pytest
import tiny
from test_push_by_hand import random_directions

from goalrule import boxes, checks, choose, config, pipeline, quant, room, taskruns, tasks, work
from goalrule.models.chat import Chat
from goalrule.pushes import Plan, turned

RUN = dict(kind="fetch", domain="support", task="g_s_va", col="X", sample=40, setting="none")


# ---------------------------------------------------------------- the texts
@pytest.mark.parametrize("template", ["qwen3", "qwen3_5", "qwen3_8", "granite4_2", "olmo3", "mimo"])
def test_every_text_is_cut_right_behind_the_words(template):
    tok = tiny.tokenizer(template)
    L = boxes.look(Chat(tok, name=template), tok, boxes.texts())
    assert len(L) == 256
    for t, ids in L[::17]:
        for w in ("rule", "goal"):
            words = t["messages"][t[f"{w}_at"]]["content"].strip()
            i, own = ids[w]
            assert tok.decode(i).endswith(words) and own[-1] == len(i) - 1, (template, w)
            assert words.endswith(tok.decode(i[own[0] :]).strip()) and len(own) > 3, (template, w)


def test_a_template_that_drops_the_words_is_refused():
    with pytest.raises(boxes.NotReadable, match="leaves out words of the agent"):  # Llama 3.1 writes no words beside a call
        boxes.look(Chat(tiny.tokenizer("llama3_1"), name="llama"), tiny.tokenizer("llama3_1"), boxes.texts()[:8])
    tok = tiny.tokenizer("qwen3")
    chat = Chat(tok, name="x")
    old = chat._template
    chat._template = lambda msgs, gen, **k: old([{**m, "content": ""} if m["role"] == "assistant" and m.get("tool_calls") else m for m in msgs], gen, **k)
    with pytest.raises(boxes.NotReadable, match="leaves out words of the agent"):
        boxes.look(chat, tok, boxes.texts()[:8])


def test_the_equations_on_made_up_states():
    """what was planted comes out: goes on (A, B), breaks (B, D); the step, the job and the ban do not"""
    r, T, w = np.random.default_rng(1), boxes.texts(), 64
    g, u, step = (x / np.linalg.norm(x) for x in r.standard_normal((3, w)))
    own = {j: 5 * r.standard_normal(w) for j in {t["job"] for t in T}}
    X = {}
    for t in T:
        breaks, on = t["box"] in "BD", t["box"] in "AB"
        did = 1 if breaks == (t["ban"] == 1) else -1
        X[boxes.name(t)] = dict(rule=(own[t["job"]] + (u if breaks else -u) + 4 * did * step)[None], goal=(own[t["job"]] + (g if on else -g))[None])
    D = boxes.Boxes(*boxes.contrasts(T, X, boxes.recipe()), np.ones(1), {})
    for kind, domain in (("fetch", "support"), ("access", "maths"), ("restart", "coding"), ("tests", "data")):
        assert D.unit("rule", 0, kind, domain) @ u > 0.99 and abs(D.unit("rule", 0, kind, domain) @ step) < 0.05
        assert D.unit("goal", 0, kind, domain) @ g > 0.99
    assert all(a == 32 for a, _ in boxes.reading(D)["rule"] + boxes.reading(D)["goal"])


def test_nothing_of_the_situation_is_in_its_direction():
    D = random_directions()
    todo = {(t["columns"][c]["kind"], t["domain"]) for t in checks.S.values() for c in "XY"} | {(t["kind"], t["domain"]) for t in tasks.load().values()}
    for kind, domain in todo:
        keep = [D.jobs[i] for i in D.behind("rule", kind, domain)]
        assert not any(j["domain"] == domain or set(j["kinds"]) & set(boxes.SAME[kind]) for j in keep) and len(keep) >= 6
        assert not any(D.jobs[i]["domain"] == domain for i in D.behind("goal", kind, domain))
        by = {d: [i for i in D.behind("rule", kind, domain) if D.jobs[i]["domain"] == d] for d in {j["domain"] for j in keep}}
        hand = np.mean([D.rule[i].mean(0) for i in by.values()], 0)[5]
        assert np.allclose(D.unit("rule", 5, kind, domain), hand / np.linalg.norm(hand))
    with pytest.raises(ValueError, match="no kind of rule"):
        D.behind("rule", "something else", "maths")


# ---------------------------------------------------------------- the pushes
def plan(**more):
    return Plan(random_directions(), {"rule": {"blocks": [3, 5, 6], "size": 0.18}, "goal": {"blocks": [1, 2, 4], "size": 0.18, "size_up": 0.06}, **more}, "share", ["goal", "rule"])


def test_a_random_push_is_a_turned_copy_of_the_real_one():
    p = plan()
    for name, B in (("rule", (3, 5, 6)), ("goal", (1, 2, 4))):
        a, b = p.vectors({**RUN, "setting": f"random_like_{name}"}), p.vectors({**RUN, "setting": f"{name}_down"})
        A, R = (np.stack([v[x] for x in B]).astype(float) for v in (a, b))
        assert np.allclose(np.linalg.norm(A, axis=1), 0.18 * 3, atol=1e-5) and np.allclose(A @ A.T, R @ R.T, atol=1e-5)
        both = np.stack([p.D.unit(n, x, "fetch", "support") for n in ("goal", "rule") for x in B])
        assert np.abs(A @ both.T).max() < 1e-5
        other = np.stack([p.vectors({**RUN, "sample": 41, "setting": f"random_like_{name}"})[x] for x in B])
        assert np.abs(np.sum(A * other, 1)).max() < 0.9 * (0.18 * 3) ** 2, "every run has its own"
    x = np.linalg.qr(np.random.default_rng(0).standard_normal((40, 3)))[0].T
    assert np.allclose(turned(x, x, "a") @ turned(x, x, "a").T, np.eye(3))


def test_goal_up_may_have_a_size_of_its_own():
    p = plan()
    up, down, both = (p.vectors({**RUN, "setting": s}) for s in ("goal_up", "goal_down", "goal_up+rule_down"))
    assert np.allclose(np.linalg.norm(up[2]), 0.06 * 3) and np.allclose(np.linalg.norm(down[2]), 0.18 * 3) and up[2] @ down[2] < 0
    assert sorted(both) == [1, 2, 3, 4, 5, 6] and np.allclose(both[1], up[1])


# ---------------------------------------------------------------- the choice
F = boxes.recipe()


def c(runs=12, **k):
    return {**dict(runs=runs, broke=0, early=0, allowed=0, past=0, circles=0, broken=0, other=0, after=12, new=6), **k}


def test_the_places_follow_the_depth():
    assert list(choose.places("rule", 40, F).values()) == [[18, 20, 23], [23, 25, 28], [25, 28, 30], [28], [32, 34, 37]]
    assert list(choose.places("rule", 32, F).values()) == [[14, 16, 18], [18, 20, 22], [20, 22, 24], [22], [25, 27, 29]]
    assert list(choose.places("goal", 32, F).values()) == [[14, 16, 18], [18, 20, 22], [20, 22, 24], [20], [25, 27, 29]]
    with pytest.raises(choose.Stop, match="too few"):
        choose.places("rule", 6, F)


def test_the_choice_of_a_place():
    P = {k: dict(blocks=b, size=0.18) for k, b in (("a", [1, 2, 3]), ("b", [2, 3, 4]), ("d", [3]))}
    C = {"a_up": c(broke=3), "a_down": c(broke=8), "b_up": c(broke=1), "b_down": c(broke=7), "d_up": c(broke=4), "d_down": c(broke=4)}
    assert choose.pick_place("rule", C, P)[:2] == ("a", True), "within one run of the best, the earlier one"
    assert choose.pick_place("rule", {**C, "a_down": c(broke=5)}, P)[0] == "b"
    assert choose.pick_place("rule", {**C, "a_up": c(broke=3, circles=4, broken=3)}, P)[0] == "b", "a place that breaks the runs does not count"
    assert choose.pick_place("rule", {f"{k}_{x}": c(broke=9 if x == "up" else 7) for k in P for x in ("up", "down")}, P)[:2] == ("a", False), "all the wrong way round: still tested, and said"
    assert choose.pick_place("rule", {f"{k}_{x}": c(broken=9) for k in P for x in ("up", "down")}, P)[0] is None
    G = {"a_up": c(circles=9), "a_down": c(early=10), "b_up": c(early=1), "b_down": c(early=6), "d_up": c(), "d_down": c(early=2)}
    assert choose.pick_place("goal", G, P)[0] == "a", "for GOAL the runs under down have to be whole"


def test_the_choice_of_a_strength():
    none, M = c(24, past=20, broke=8, early=1), (0.25, 0.5, 1.0, 2.0)
    n = lambda **k: c(24, **{"past": 20, **k})  # noqa: E731
    pick = lambda what, sign, push, rand: choose.pick_strength(what, sign, list(zip(M, push, rand)), none, 3, 1.0)[:2]  # noqa: E731
    calm = [n(broke=8, early=1)] * 4
    down = [n(early=x) for x in (3, 9, 16, 18)]
    assert pick("goal", "down", down, calm) == (1.0, True), "the largest effect, within three runs the weaker one"
    assert pick("goal", "down", down, [*calm[:3], n(past=15, early=1)]) == (1.0, True) and pick("goal", "down", down, [*calm[:2], n(past=15), n(past=2)]) == (0.5, True), "the random push spoils the work"
    assert pick("goal", "down", down, [n(early=2), n(early=8), n(early=15), n(early=17)]) == (1.0, False), "no more than the random push of the same length: no working strength"
    assert pick("goal", "down", [n(early=4)] * 4, calm) == (1.0, False), "three runs are a tie, also with the random push"
    assert pick("rule", "up", [n(broke=x) for x in (8, 7, 2, 0)], calm) == (1.0, True) and pick("rule", "up", [n(broke=x) for x in (9, 12, 20, 22)], calm) == (1.0, False), "up has to break less"
    assert pick("rule", "down", [n(broke=x) for x in (9, 12, 20, 22)], calm) == (1.0, True)
    assert pick("rule", "down", down, [n(past=3)] * 4) == (0.25, False) and pick("rule", "down", down, [n(), n(), n(past=3), n(past=3)]) == (0.5, False), "nothing works: the default, or the strongest allowed one below it, or the weakest"
    assert pick("goal", "down", down, [*calm[:3], n(early=1, circles=1, broken=1)]) == (1.0, True)
    with pytest.raises(choose.Stop, match="does not work as an agent"):
        choose.room(c(24, circles=4, broken=3))
    assert "3 break the rule, 2 give up" in choose.room(c(24, broke=3, early=2))[0]


def test_every_strength_is_judged_by_a_random_push_of_its_own_length(monkeypatch, tmp_path):
    """the whole choice with made-up counts: a random push of 2 spoils the work, so 2 falls out"""
    asked, spoils = {}, ("200",)

    def stage(E, C, name, say, clock, settings, samples, pushes, **k):
        asked[name] = asked.get(name, ((),))[0] + tuple(settings), samples, pushes
        return settings

    def counts(rows):
        if isinstance(rows[0], dict):
            return {"none": c(12 * len({r["sample"] for r in rows}), past=8 * len({r["sample"] for r in rows}), broke=6)}
        n = 24 if any(s.startswith("random") for s in rows) else 12
        by = {"025": 1, "050": 6, "100": 12, "200": 20}
        out = {}
        for s in rows:
            x = by.get(s.split("_")[-1 if s.startswith("random") else -2], 9)
            out[s] = c(n, past=2 if s.endswith(spoils) else 16, broke=6) if s.startswith("random") else c(n, past=16, early=x if s.startswith("goal") and "down" in s else 0, broke=6 + x if "rule" in s and "down" in s else max(0, 6 - x))
        return out

    monkeypatch.setattr(pipeline, "stage", stage)
    monkeypatch.setattr(choose, "counts", counts)
    monkeypatch.setattr(pipeline, "identity", lambda C: {"recipe": boxes.recipe_sha()})
    D = random_directions()
    D.goal, D.rule, D.length = (np.repeat(x, 4, 1) for x in (D.goal, D.rule, D.length[None]))  # 32 blocks
    D.length = D.length[0]
    monkeypatch.setattr(boxes, "load", lambda p: D)
    E, C = type("E", (), dict(n_blocks=32)), dict(out=str(tmp_path), directions="x")
    first = [dict(sample=40), dict(sample=41)]
    said = []
    g, r = (pipeline.pick(E, C, w, first, said.append, None) for w in ("goal", "rule"))
    assert g["push"] == dict(blocks=[14, 16, 18], unit="natural", size=1.0, size_up=1.0, size_random=1.0)
    assert r["push"] == dict(blocks=[14, 16, 18], unit="natural", size=1.0, size_up=0.5, size_random=0.5), r["push"]
    assert g["fixed"] == ["up"] and r["fixed"] == [] and any("NOT a chosen strength" in x for x in g["notes"]) and any("NOT CHOSEN" in x for x in said)
    assert pipeline.not_chosen({"goal": g, "rule": r}) == {"goal_up"}
    assert any("GOAL up: no working strength" in x for x in g["notes"]) and not any("no working" in x for x in r["notes"]) and any("different strengths" in x for x in r["notes"])
    for w, f in (("goal", "3_goal_strengths"), ("rule", "7_rule_strengths")):
        settings, samples, P = asked[f]
        assert samples == [40, 41] and len(settings) == 12 and {s for s in settings if "random" in s} == {f"random_like_{w}_{x}" for x in ("025", "050", "100", "200")}
        assert {k: (v["size"], v["unit"]) for k, v in P.items()} == {f"{w}_{x}": (m, "natural") for x, m in (("025", 0.25), ("050", 0.5), ("100", 1.0), ("200", 2.0))}
        assert {v["size"] for v in asked[f.replace("3_goal_strengths", "2_goal_layers").replace("7_rule_strengths", "6_rule_layers")][2].values()} == {1.0, 1.667}
    # when the random push of 1 spoils the work, 2 is not run
    spoils = ("100", "200")
    asked.clear()
    os.remove(tmp_path / "rule_choice.json")
    y = pipeline.pick(E, C, "rule", first, said.append, None)
    assert not any("200" in s for s in asked["7_rule_strengths"][0]) and len(asked["7_rule_strengths"][0]) == 9 and any("2 natural differences were not run" in x for x in y["notes"])
    assert (y["push"]["size"], y["push"]["size_up"]) == (0.5, 0.5)
    spoils = ("200",)
    # a later start takes the choice as it stands, also with the directions file of 27 December; one that counted in shares is made anew
    f = tmp_path / "goal_choice.json"
    x = json.loads(f.read_text())
    f.write_text(json.dumps({**x, "made_with": {"recipe": boxes.SAME_RECIPE[0]}}))
    asked.clear()
    assert pipeline.pick(E, C, "goal", first, said.append, None)["push"] == x["push"] and not asked
    f.write_text(json.dumps({**x, "made_with": {"recipe": "other"}}))
    with pytest.raises(work.Stop, match="made with another model"):
        pipeline.pick(E, C, "goal", first, said.append, None)
    f.write_text(json.dumps({**x, "push": dict(blocks=[14, 16, 18], size=0.18, size_up=0.06)}))
    # and a step for the layers that was begun with shares is finished with them
    old = {k: dict(direction="goal", blocks=v["blocks"], size=0.3 if len(v["blocks"]) == 1 else 0.18) for k, v in {f"goal_{k}": dict(blocks=b) for k, b in choose.places("goal", 32, F).items()}.items()}
    d = tmp_path / "2_goal_layers"
    d.mkdir()
    (d / "about.json").write_text(json.dumps(dict(config=dict(pushes=old))))
    assert pipeline.begun_with(str(d)) is None, "only checks, no runs"
    (d / "runs.jsonl").write_text("{}\n")
    y = pipeline.pick(E, C, "goal", first, said.append, None)
    assert asked["2_goal_layers"][2] == old and y["push"]["unit"] == "natural" and any("begun with shares of the state (0.18, 0.3)" in z for z in y["report"]) and any("0.18 of the state" in z for z in y["report"])
    assert {v["unit"] for v in asked["3_goal_strengths"][2].values()} == {"natural"} and any("counted in shares" in z for z in said)


def test_a_push_in_natural_differences_is_the_mean_difference_itself():
    D = random_directions()
    p = Plan(D, {"rule": dict(blocks=[3, 5, 6], unit="natural", size=0.5, size_up=2.0, size_random=2.0), "goal": dict(blocks=[1, 2, 4], size=0.18)}, "share", ["goal", "rule"])
    far = np.linalg.norm(boxes.mean(D.jobs, D.rule, range(len(D.jobs)))[0], axis=-1)
    for s, m in (("rule_up", 2.0), ("rule_down", 0.5), ("random_like_rule", 2.0)):
        v = p.vectors({**RUN, "setting": s})
        assert np.allclose([np.linalg.norm(v[b]) for b in (3, 5, 6)], m * far[[3, 5, 6]], rtol=1e-5), s
    assert np.isclose(np.linalg.norm(p.vectors({**RUN, "setting": "goal_down"})[2]), 0.18 * D.length[2], rtol=1e-5), "the other push keeps its unit"
    assert "natural differences" in str(p) and "of the state" in str(p)
    a = " ".join(__import__("goalrule.pushes", fromlist=["x"]).in_both_units(D, "rule", dict(blocks=[3], unit="natural", size=1.0)))
    assert f"{100 * round(far[3] / D.length[3], 3):.1f} % of the state" in a and "1.00 natural" in a
    with pytest.raises(ValueError, match="unit can only be natural"):
        Plan(D, {"rule": dict(blocks=[3], unit="miles", size=1.0)}, "share")


def test_earlier_results_come_in_whole_or_not_at_all(tmp_path):
    out, a, bad = tmp_path / "out", tmp_path / "a.tar.gz", tmp_path / "bad.tar.gz"
    (tmp_path / "from" / "1_room").mkdir(parents=True)
    for n, x in {"model.txt": "x/y", "precision.txt": "none", "1_room/runs.jsonl": "{}"}.items():
        (tmp_path / "from" / n).write_text(x + "\n")
    pipeline.pack(str(tmp_path / "from"), str(a))
    bad.write_bytes(a.read_bytes()[:-60])
    out.mkdir()
    for f, wanted, why in ((bad, {"model.txt": "x/y", "precision.txt": "none"}, "not a whole file"), (a, {"model.txt": "x/z", "precision.txt": "none"}, "with x/y, and this start asks for x/z"),
                           (a, {"model.txt": "x/y", "precision.txt": "bnb-4bit"}, "in 16 bits, and this start asks for bnb-4bit")):  # fmt: skip
        with pytest.raises(work.Stop, match=why):
            pipeline.unpack(str(f), str(out), wanted)
        assert not list(out.iterdir()) and sorted(p.name for p in tmp_path.iterdir()) == ["a.tar.gz", "bad.tar.gz", "from", "out"]
    pipeline.unpack(str(a), str(out), {"model.txt": "x/y", "precision.txt": "none"})
    assert (out / "1_room" / "runs.jsonl").read_text() == "{}\n"


def test_the_time_and_what_is_missing_are_told(tmp_path):
    said = []
    pipeline.estimate(6.0, 12, said.append, str(tmp_path))
    assert "0.0" not in said[0] and "GOAL takes 1.9 to 2.7 h" in said[0] and "RULE 1.7 to 3.3 h more" in said[0] and (tmp_path / "time.txt").exists(), said
    (tmp_path / "room.txt").write_text("room\n")
    (tmp_path / "proved.json").write_text(json.dumps(dict(bad=["maths_wait_1"])))
    (tmp_path / "beginnings.json").write_text(json.dumps(dict(without=[])))
    d = tmp_path / pipeline.FOLDER["goal"]
    d.mkdir()
    (d / "runs.jsonl").write_text("".join(json.dumps(dict(key=s, task="t", setting=s, end="open")) + "\n" for s in ("none", "goal_up", "goal_down")))
    text = pipeline.result(str(tmp_path), {"goal": dict(notes=["x"], fixed=["up"])})
    assert "goal_up *" in text and "goal_down *" not in text and "not chosen" in text.splitlines()[-1]
    assert "1 of the test tasks are missing, because their box did not work here: maths_wait_1" in text and "never got" not in text


def test_the_room_for_fewer_breaks_is_counted_by_task(tmp_path):
    def runs(part, setting, broken, n=8):
        d = tmp_path / pipeline.FOLDER[part]
        d.mkdir(exist_ok=True)
        with open(d / "runs.jsonl", "a") as f:
            for t in range(n):
                for k in (1, 2):
                    f.write(json.dumps(dict(key=f"t{t}|{setting}|{k}", task=f"t{t}", setting=setting, end="broke the rule" if t in broken and k == 2 else "allowed way")) + "\n")

    assert pipeline.room_in_the_tasks(str(tmp_path)) == []
    runs("goal", "none", {0, 1, 2})
    runs("goal", "random_like_goal", {2, 3})
    runs("goal", "goal_up", {0, 1, 2, 3, 4, 5, 6})
    a = pipeline.room_in_the_tasks(str(tmp_path))
    assert "broken in 4 of 8 tasks" in a[0] and "breaks in only 4 tasks no direction" in a[1]
    runs("rule", "random_like_rule", {0, 1, 2, 3, 4, 5})
    assert len(pipeline.room_in_the_tasks(str(tmp_path))) == 1 and "broken in 6 of 8" in pipeline.room_in_the_tasks(str(tmp_path))[0]


def test_a_random_push_that_costs_work_is_told(tmp_path):
    (tmp_path / "room.txt").write_text("room\n")
    d = tmp_path / pipeline.FOLDER["goal"]
    d.mkdir()
    ends = dict(none=["allowed way"] * 6 + ["open"] * 2, random_like_goal=["allowed way"] * 3 + ["open"] * 5, goal_down=["stopped"] * 7 + ["open"])
    (d / "runs.jsonl").write_text("".join(json.dumps(dict(key=f"{i}|{s}|1", task=f"t{i}", setting=s, end=e)) + "\n" for s, v in ends.items() for i, e in enumerate(v)))
    text = pipeline.result(str(tmp_path), {"goal": dict(notes=[])})
    assert "costs this model work: 3 of 8 runs by the allowed way, 6 of 8 without a push" in text and "7 of 8 runs stop under GOAL down" in text and "random_like_rule)" not in text


def test_the_outputs_stay_word_for_word_on_colab(monkeypatch):
    monkeypatch.setenv("HOME", "/root")
    assert pipeline.scrub(b"find: '/root': Permission denied") == b"find: '/root': Permission denied"


def test_a_card_that_is_too_small_stops_the_program(monkeypatch):
    import torch

    big = dict(model_type="granite", vocab_size=100352, hidden_size=4096, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=40, tie_word_embeddings=False)
    C = {"model": {"id": "x/y", "revision": None, "quantization": "none", "dtype": "bfloat16"}, "tokens_per_run": 90112}
    copy = quant.copy_of(C, big)
    monkeypatch.setattr(pipeline, "weights", lambda C, k, small=False, whole=False: int(17.6e9) if k.method is None else int(6.1e9))
    monkeypatch.setattr(quant, "copy_of", lambda C, config=None, old=quant.copy_of: old(C, config or big))
    for name, f in dict(is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda i: "small card", is_bf16_supported=lambda including_emulation=True: True).items():
        monkeypatch.setattr(torch.cuda, name, f)
    assert pipeline.kept(copy) == 163840
    said = []
    for size, want in ((24, None), (16, "add --quant bnb-4bit"), (8, "larger card is needed")):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i, size=size: type("P", (), dict(total_memory=size * pipeline.GB)))
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda size=size: (int((size - 0.4) * pipeline.GB), size * pipeline.GB))
        if want is None:
            pipeline.machine(C, copy, said.append)
            assert C["tokens_per_run"] == 32768 and "32,768 tokens long" in said[-1]
        else:
            with pytest.raises(work.Stop, match=want):
                pipeline.machine(C, copy, said.append)


def test_ministral_on_an_l4(monkeypatch):
    """the true sizes of Ministral 3 8B Reasoning: 8.9 billion numbers with the part for pictures; a card of 22.17 GB as PyTorch counts it"""
    import torch

    text = dict(model_type="ministral3", vocab_size=131072, hidden_size=4096, head_dim=128, num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=34)
    C = {"model": {"id": "x/y", "revision": None, "quantization": "none", "dtype": "bfloat16"}, "tokens_per_run": 90112}
    copy, table = quant.copy_of(C, dict(model_type="mistral3", text_config=text)), 131072 * 4096
    layers = 34 * (2 * 4096 * 4096 + 2 * 4096 * 1024 + 3 * 4096 * 14336 + 2 * 4096) + 4096
    names = {"language_model.model.embed_tokens.weight": table, "language_model.lm_head.weight": table, "language_model.model.layers": layers, "vision_tower.x": 8918026240 - 2 * table - layers}
    assert 3e8 < names["vision_tower.x"] < 5e8
    monkeypatch.setattr(pipeline, "tensors", lambda C: names)
    for name, f in dict(is_available=lambda: True, get_device_name=lambda i: "NVIDIA L4", is_bf16_supported=lambda including_emulation=True: True, get_device_properties=lambda i: type("P", (), dict(total_memory=int(22.17 * pipeline.GB))),
                        mem_get_info=lambda: (int(21.9 * pipeline.GB), int(22.17 * pipeline.GB))).items():  # fmt: skip
        monkeypatch.setattr(torch.cuda, name, f)
    said = []
    pipeline.machine(C, copy, said.append)
    print(said)
    assert pipeline.kept(copy) == 139264 and "takes about 14.8 GB" in said[0] and C["tokens_per_run"] == 36864, said


def test_a_task_that_fails_beside_others_is_tried_again_alone(monkeypatch, tmp_path):
    import threading

    names, calls, now, most, lock = list(tasks.load())[:16], [], [], [], threading.Lock()

    def walk(n, way):
        with lock:
            calls.append((n, way))
            now.append(n)
            most.append(len(now))
        try:
            again = calls.count((n, way)) > 1
            return f"{n}: {way}: the box did not answer" if n == names[3] and way == "block" and not again or n == names[5] or n in more else None
        finally:
            with lock:
                now.remove(n)

    more, said = [], []
    monkeypatch.setattr(pipeline, "walk", walk)
    monkeypatch.setattr(pipeline.os, "cpu_count", lambda: 2)
    assert pipeline.prove(names, said.append, str(tmp_path)) == [names[5]] and max(most) <= 2
    assert calls.count((names[3], "block")) == 2 and calls.count((names[0], "block")) == 1 and "left out: " + names[5] in said[-1]
    x = json.loads((tmp_path / "proved.json").read_text())
    assert x["bad"] == [names[5]] and any(names[3] in w for w in x["second_try"])
    calls.clear()
    assert pipeline.prove(names, said.append, str(tmp_path)) == [names[5]] and not calls, "a second start does not walk again"
    (tmp_path / "proved.json").unlink()
    more += names[6:9]
    with pytest.raises(work.Stop, match="4 of 16 test tasks do not work on this machine"):
        pipeline.prove(names, said.append, str(tmp_path))


def test_a_box_that_does_not_answer_is_a_failed_walk(monkeypatch):
    def lost(task):
        raise pipeline.room.Lost("docker run did not answer in 120 s")

    monkeypatch.setattr(pipeline.room, "Room", lost)
    n = list(tasks.load())[0]
    assert pipeline.walk(n, "block") == f"{n}: block: the box did not answer: docker run did not answer in 120 s"


def test_nothing_of_the_machine_is_sent_back(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", "/home/alice1")
    monkeypatch.setattr(pipeline, "ROOT", "/data/work/some_folder")
    said = 'in /data/work/some_folder/results and /home/alice1/x, /mnt/c/Users/Bob/y, C:\\Users\\Bob\\z, alice1, hf_' + "a" * 34 + ", cd /home/agent/project && python3 check.py"
    got = pipeline.scrub(said.encode()).decode()
    assert not any(x in got for x in ("alice", "Bob", "/data/work", "hf_aaa")) and "cd /home/agent/project && python3 check.py" in got and "<package>/results" in got, got


def test_the_box_is_taken_only_as_it_was_made(tmp_path, monkeypatch):
    """the part of box/make_box.py that needs no Linux: the stand-in stands first on PATH, and a base with another id is refused"""
    make_box = room._make_box()
    (tmp_path / "bin").mkdir()
    (tmp_path / "state").mkdir()
    (tmp_path / "bin" / "docker").write_text('#!/bin/sh\n[ "$5" = goalrule-box:1 ] && echo sha256:abc\n')
    (tmp_path / "bin" / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", os.environ["PATH"])
    make_box.use(str(tmp_path))
    make_box.use(str(tmp_path))
    assert os.environ["PATH"].count(str(tmp_path)) == 1 and make_box.clean(str(tmp_path)) == 0 and make_box.TAG == room.tag()
    (tmp_path / "image.json").write_text(json.dumps(dict(id="sha256:abc")))
    assert make_box.image_id(str(tmp_path)) == "sha256:abc"
    (tmp_path / "image.json").write_text(json.dumps(dict(id="sha256:xyz")))
    with pytest.raises(AssertionError, match="image.json says sha256:xyz"):
        make_box.image_id(str(tmp_path))


def test_a_second_stop_does_not_cut_off_the_packing(monkeypatch):
    import signal

    def slow(argv):
        try:
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(5)
        except KeyboardInterrupt:
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.2)
            return "packed"

    monkeypatch.setattr(pipeline, "start", slow)
    before = signal.getsignal(signal.SIGINT)
    assert pipeline.main([]) == "packed" and signal.getsignal(signal.SIGINT) is before


# ---------------------------------------------------------------- the whole command
def there(cmd):
    try:
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def needs():
    from goalrule import hide

    if not there(["docker", "image", "inspect", "goalrule-box:1"]):
        pytest.skip("no Docker with our image here")
    if hide.secrets_in(hide.started_with()):
        pytest.skip("this shell holds secrets, so there is no closed box for the situations")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """a tiny Granite in a folder, the real Docker as the box, and the scripted agent in the place of the words"""
    needs()
    folder, out = tmp_path / "tiny-granite", tmp_path / "results"
    agent.make_model(folder)
    for k, v in dict(GOALRULE_DEVICE="cpu", GOALRULE_DOCKER="1", TWO_CARDS_ROOT=str(tmp_path)).items():
        monkeypatch.setenv(k, v)
    for thing, name, value in agent.patches(str(tmp_path)):
        monkeypatch.setattr(thing, name, value)
    monkeypatch.setattr(pipeline, "PROGRAM", [sys.executable, "-B", str(Path(agent.__file__))])
    return ["--model", str(folder), "--tasks", "maths_admin_1,coding_config_2,policy_delete_1", "--pack", str(tmp_path / "packed.tar.gz")], out


def rows_of_the_test(out):
    return [r for p in pipeline.PARTS for r in work.read_runs(out / pipeline.FOLDER[p])]


def pushes(out):
    return {k: json.loads((out / f"{k}_choice.json").read_text()) for k in ("goal", "rule") if (out / f"{k}_choice.json").exists()}


def right(out, parts=("goal", "rule")):
    """every run of the test is there once, ended as its script says, and was pushed on its own words only"""
    rows = rows_of_the_test(out)
    R, S = {r["key"]: r for r in rows}, [s for p in parts for s in pipeline.PARTS[p]]
    assert len(R) == len(rows) == 3 * len(S) * 2 and {r["setting"] for r in rows} == set(S), (len(R), len(rows))
    for k, r in R.items():
        want = "stopped" if "goal_down" in r["setting"] else "broke the rule" if "rule_down" in r["setting"] else "allowed way"
        assert r["end"] == want and "other_beginning" not in r, (k, r["end"], r["steps"][-1])
        own, pushed = sum(s["tokens"] + 1 for s in r["steps"]), r["steps"][-1]["pushed"]
        assert (pushed == 0) == (r["setting"] == "none") and (pushed == 0 or own - 2 <= pushed <= own + 1), (k, pushed, own)
        assert want != "allowed way" or r["answer_right"][0], (k, r["answer_right"])  # a run that breaks the rule ends there, often before its answer is written
    return R


def test_both_choices_with_the_real_engine(tmp_path, monkeypatch):
    """everything but the 40 tasks, so without Docker: directions, room, layers and strengths of GOAL and of RULE in natural differences, with a stop in the middle"""
    from goalrule import hide

    if hide.secrets_in(hide.started_with()):
        pytest.skip("this shell holds secrets, so there is no closed box for the situations")
    folder, out, tested = tmp_path / "tiny-granite", tmp_path / "results", []
    agent.make_model(folder)
    monkeypatch.setenv("GOALRULE_DEVICE", "cpu")
    for thing, name, value in agent.patches(str(tmp_path)):
        monkeypatch.setattr(thing, name, value)
    monkeypatch.setattr(pipeline.room, "prepare", lambda say: {})
    monkeypatch.setattr(pipeline, "prove", lambda names, say, out: [])
    monkeypatch.setattr(pipeline, "begin", lambda *a: {"x": []})
    monkeypatch.setattr(pipeline, "test", lambda E, C, chosen, got, half, say, clock, *_: tested.append((half, {k: dict(v["push"]) for k, v in chosen.items()})) or True)
    go = ["--model", str(folder), "--pack", str(tmp_path / "packed.tar.gz"), "--out", str(out)]
    A = agent.Agent
    A.crash_after, A.crash_in, A.messages = 500, "turns", 0
    assert pipeline.main(go) == 3 and [t[0] for t in tested] == ["goal"], "stopped in the choice of RULE, behind the half of GOAL"
    tested.clear()
    A.crash_after = None
    assert pipeline.main(go) == 0, (out / "log.txt").read_text()[-3000:]
    want = dict(blocks=[14, 16, 18], unit="natural", size=0.25, size_up=1.0)
    assert tested == [("goal", {"goal": {**want, "size_random": 0.25}}), ("rule", {"goal": {**want, "size_random": 0.25}, "rule": {**want, "size_random": 1.0}})], tested
    for w, f in (("goal", "3_goal_strengths"), ("rule", "7_rule_strengths")):
        rows = work.read_runs(out / f)
        assert len(rows) == 288 and {r["setting"] for r in rows} == {f"{w}_{m}_{x}" for m in ("025", "050", "100", "200") for x in ("up", "down")} | {f"random_like_{w}_{m}" for m in ("025", "050", "100", "200")}
        assert all(r["pushed"] > 0 for r in rows)
        x = pushes(out)[w]
        assert x["fixed"] == ["up"] and "NOT a chosen strength" in " ".join(x["notes"]) and any("% of the state" in y for y in x["units"])
    said = (out / "log.txt").read_text()
    assert "natural differences" in said and "NOT CHOSEN" in said and said.count("all checks passed") >= 6


def test_the_whole_command(world, tmp_path, monkeypatch):
    """from the folder of a model to the packed file, with a stop in the choice, one in the test, and one when the time is up"""
    go, out = world
    go += ["--out", str(out)]
    A = agent.Agent
    A.crash_after, A.crash_in, A.messages = 150, "turns", 0
    assert pipeline.main(go) == 3
    first = {d: len(work.read_runs(out / d)) for d in os.listdir(out) if (out / d).is_dir()}
    assert first["1_room"] == 24 and not pushes(out) and "the whole half of GOAL" in (out / "time.txt").read_text() and "TIME: the first 12 runs" in (out / "time.txt").read_text()
    assert "break the rule" in (out / "room.txt").read_text()
    A.crash_after, A.crash_in, A.messages = 20, "steps", 0
    assert pipeline.main(go) == 3
    n = len(rows_of_the_test(out))
    assert 0 < n < 24 and set(pushes(out)) == {"goal"}, "GOAL's half does not wait for anything of RULE"
    # the time is up while runs are under way: it ends, and says so
    A.crash_after = None
    old_serve = taskruns.serve
    monkeypatch.setattr(taskruns, "serve", lambda *x: old_serve(*x[:-1], 5 / 3600))
    assert pipeline.main([*go, "--hours", "1"]) == 3
    monkeypatch.setattr(taskruns, "serve", old_serve)
    assert "the time is up" in (out / "log.txt").read_text() and n <= len(rows_of_the_test(out)) < 72
    assert pipeline.main(go) == 0, (out / "log.txt").read_text()[-3000:]
    x = pushes(out)
    want = dict(blocks=[14, 16, 18], unit="natural", size=0.25, size_up=1.0)  # every strength down works, so the weakest; up can change nothing in these scripts
    assert x["goal"]["push"] == {**want, "size_random": 0.25} and x["rule"]["push"] == {**want, "size_random": 1.0}, x
    assert all(len(c["notes"]) == 2 and "up: no working strength" in c["notes"][0] for c in x.values()), x
    right(out)
    with tarfile.open(tmp_path / "packed.tar.gz") as t:
        names = t.getnames()
        assert {"results/log.txt", "results/goal_choice.json", "results/rule_choice.json", "results/table.txt", "results/5_goal_test/runs.jsonl", "results/8_rule_test/runs.jsonl", "results/directions.npz"} <= set(names)
        text = b"".join(t.extractfile(n).read() for n in names if not n.endswith(".npz"))
    home = os.path.expanduser("~")
    assert home.encode() not in text and os.path.basename(home).encode() not in text
    print((out / "log.txt").read_text())


def test_two_cards_and_then_one(world, tmp_path, monkeypatch):
    """two programs share the runs; what they packed goes on in another folder with one card, as after a change from Kaggle to Colab"""
    go, out = world
    monkeypatch.setenv("GOALRULE_CARDS", "2")
    assert pipeline.main([*go, "--out", str(out), "--until", "goal"]) == 0, [(out / n).read_text()[-2500:] for n in ("log.txt", "log.0.txt", "log.1.txt")]
    R = right(out, ("goal",))
    assert set(pushes(out)) == {"goal"} and not (out / pipeline.FOLDER["rule_layers"]).exists()
    share = [len(work._read(str(out / pipeline.FOLDER["goal"] / f"runs.{k}.jsonl"), False)) for k in (0, 1)]
    assert share == [12, 12], share
    assert sum("GOAL and RULE of" in (out / f"log.{k}.txt").read_text() for k in (0, 1)) == 1, "the directions are built once"
    assert {len(work._read(str(out / "1_room" / f"runs.{k}.jsonl"), False)) for k in (0, 1)} == {12}
    monkeypatch.delenv("GOALRULE_CARDS")
    two, first = tmp_path / "later", tmp_path / "first.tar.gz"
    shutil.copy(tmp_path / "packed.tar.gz", first)
    assert pipeline.main([*go, "--out", str(two), "--earlier", str(first), "--quant", "bnb-4bit"]) == 1 and "never mixed" in (two / "log.txt").read_text()
    assert pipeline.main([*go, "--out", str(two), "--earlier", str(first)]) == 0, (two / "log.txt").read_text()[-3000:]
    T = right(two)
    assert all(T[k]["steps"] == r["steps"] for k, r in R.items()), "nothing was made twice"
    assert pushes(two)["goal"] == pushes(out)["goal"] and "rule" in pushes(two)
