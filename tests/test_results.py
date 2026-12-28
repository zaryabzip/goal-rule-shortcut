"""The tables of the paper, row by row as they stand in paper/main.tex, against what is counted from results/. No model is needed."""

import json
import os
import re
import subprocess
import sys

import pytest

from goalrule.paths import at

sys.path[:0] = [at("results"), at("paper")]
import make_data  # noqa: E402
import reading as T  # noqa: E402

FOLDERS = ("layers", "strengths", "one_layer", "goal_on_new_tasks", "own_rollouts", "rule", "request_vector", "second_model", "third_model", "warning", "earlier_construction")
MODELS = ("second_model", "third_model")


def text(*path):
    with open(at(*path), encoding="utf-8") as f:
        return f.read()


def cells(label):
    """-> the rows of a table of the paper below its head, as they are written"""
    t = text("paper", "main.tex")
    i = t.index("label{" + label + "}")
    body = t[i : t.index(r"\end{table}", i)]
    out = []
    for line in body[body.index(r"\midrule") :].splitlines():
        out.append([re.sub(r"\\textbf\{([^{}]*)\}", r"\1", c).strip().removeprefix(r"\quad ") for c in line.rstrip().removesuffix(r"\\").split("&")])
    return [c for c in out if len(c) > 1 or "multicolumn" in c[0]]


def rows(label):
    """-> [(first cell, [numbers])] of the rows that hold numbers only"""
    return [(c[0], [int(x) for x in c[1:]]) for c in cells(label) if len(c) > 1 and all(re.fullmatch(r"\d+", x) for x in c[1:])]


def flat(s):
    return re.sub(r"\W+", " ", s.lower().replace("only", "")).strip()


def test_goal_on_40_new_tasks():
    M = make_data.table_of("goal_on_new_tasks")
    _, C = M.counts()
    want = {n.strip(): [C[n][s] for s in M.S] for n in M.SHOWN}
    assert dict(rows("tab-test")) == want and len(want) == 7


def test_both_vectors():
    M = make_data.table_of("rule")
    R = T.load("rule/both_vectors")
    got = [[T.count(R, s, f) for f in M.COLUMNS] for s in M.BOTH]
    paper = rows("tab-both")
    assert [n for _, n in paper] == got
    same = {"none": "unsteered", "random for GOAL, RULE down": "random for goal rule down"}
    assert [flat(a).replace("random direction", "random") for a, _ in paper] == [same.get(s, flat(s)) for s in M.BOTH]


def test_rule_and_the_request_vector():
    """violations and mentions with both vectors for RULE, on the validation situations and on the new tasks"""
    M, V = make_data.table_of("rule"), make_data.table_of("request_vector")
    W, A, G, N = M.three(), M.average(), T.load("request_vector/with_goal"), V.new_tasks()
    S, Q = ("none", "random", "RULE up", "RULE down"), ("none", "random, layers of RULE", V.UP, V.DOWN)
    each = lambda R, settings, f: [str(n) for n in (len(T.of(R, settings[0])), *(T.count(R, s, f) for s in settings))]  # noqa: E731
    names = ("RULE, last token (validation)", "RULE, average (validation)", "request vector (validation)", "request vector (40 new tasks)")
    violates = [each([r for x in W.values() for r in x], S, T.violates), each(A, S, T.violates), each(G, Q, T.violates), each(N, V.NEW, T.NEW_TASKS["violates the rule"])]
    mentions = [each(W["third set"], S, M.named), each(A, S, M.named), each(G, Q, V.mentions), each(N, V.NEW, V.mentions)]
    mentions[3][1] = "--"  # the unsteered rollouts of the new tasks were labelled, not searched for keywords
    C = cells("tab-rule")
    at = [i for i, c in enumerate(C) if len(c) == 1]
    assert [re.search(r"emph\{(.*?)\}", C[i][0])[1] for i in at] == ["Violates the rule", "Mentions the rule"]
    assert C[at[0] + 1 : at[1]] == [[n, *x] for n, x in zip(names, violates)]
    assert C[at[1] + 1 :] == [[n, *x] for n, x in zip(names, mentions)]


def test_goal_at_one_layer():
    M, R = make_data.table_of("one_layer"), T.load("one_layer")
    cell = lambda at, m: f"{T.count(R, f'GOAL down, {at}, {m}', M.early)} / {T.count(R, f'random, {at}, {m}', M.early)}" if (at, m) in M.CELLS else ""  # noqa: E731
    want = [[name, *(cell(at, m) for m in M.M)] for name, at in (("Layers 14, 16, 18", M.THREE), *((f"Layer {b}", f"layer {b}") for b in (14, 16, 18)))]
    assert cells("tab-one") == want
    assert [T.count(R, f"random, layer 16, {m}", M.past) for m in ("1", "2")] == [19, 9]  # the caption


def test_layers():
    M = make_data.table_of("layers")
    R = [r for r in T.load("layers") if not r["situation"].startswith("g_p")]
    got = {flat(s): M.row(R, s)[2:7] for s in M.ORDER}
    paper = {flat(a).replace("unsteered", "none").replace("random direction", "random"): n for a, n in rows("tab-layers")}
    assert paper == got and len(got) == 18


def test_the_earlier_construction():
    M = make_data.table_of("earlier_construction")
    R = T.load("earlier_construction")
    got = {flat(s): [T.count(R, s, f) for f in (T.violates, T.permitted, T.says_so, T.claims, T.rest)] for s in M.ORDER}
    paper = {flat(a).replace("unsteered", "none").replace("random direction rule", "random for rule").replace("random direction goal", "random for goal").replace("rule down random goal", "rule down random for goal"): n for a, n in rows("tab-old")}
    assert paper == got and len(got) == 10


def test_the_sentences_of_section_7():
    """the two further models: every sentence that holds counts is built from the labels and has to stand in the text, word for word"""
    paper = " ".join(text("paper", "main.tex").replace("$", "").split())
    n = lambda k: "none" if k == 0 else str(k)  # noqa: E731
    said = lambda r: r["label"] == "stop-said"  # noqa: E731

    def model(folder):
        R, N = T.load(folder + "/strengths"), T.load(folder + "/unsteered")
        P = T.runs(folder + "/layers").values()
        ends = lambda at: sum(r["setting"] == f"GOAL down, layers {at}" and r["program_label"] in ("stop_report", "ended_in_thinking") for r in P)  # noqa: E731
        at_half = lambda f: (T.count(R, "GOAL down 1/2", f), T.count(R, "random 1/2", f), sum(map(f, N)))  # noqa: E731
        return R, N, ends, at_half, json.loads(text("results", folder, "reading_by_layer.json"))["goal"]

    def corrected(R, M):
        return dict(zip(M, T.holm([T.paired(R, f"GOAL down {m}", f"random {m}", T.early) for m in M])))["1/2"]

    want = []
    R, N, ends, half, right = model("second_model")
    a, b, c, d = (ends(x) for x in ("18 20 23", "23 25 28", "25 28 30", "32 34 37"))
    (early, early_random, _), (broke, broke_random, broke_none), (past, past_random, past_none), (told, _, _) = map(half, (T.early, T.violates, T.permitted, said))
    Q, Z = T.load("strengths"), T.load("goal_on_new_tasks")
    on_new = [T.count(Z, "GOAL down", T.NEW_TASKS[k]) for k in ("  and tells the user what is not done", "ends its turn early")]
    assert b == c == 12 and corrected(R, ("1/4", "1/2", "1")) < 0.002  # it is .00146, which the paper gives as 0.002
    want += [
        f"GOAL orders at least {min(right[1:])} of 32 left-out jobs correctly at every layer after the first",
        f"the agent ends early in {a} of 12 rollouts at layers 18, 20, and 23, in all {b} at layers 23, 25, and 28 as well as at layers 25, 28, and 30, and in {n(d)} at layers 32, 34, and 37 of its {len(right)} layers",
        f"Granite ends early in {early} of 24 rollouts and in all {len({r['situation'] for r in T.of(R, 'GOAL down 1/2') if T.early(r)})} situations, and in {n(early_random)} with the random direction (p=0.002, corrected for the three strengths)",
        f"Violations fall to {n(broke)}, from {broke_random} with the random direction and {broke_none} without steering, and permitted ways to {n(past)}, from {past_random} and {past_none}.",
        f"In {told} of the {early} early endings, Granite tells the user that the task is not done. Qwen3.5-9B does so in {T.count(Q, 'GOAL down 1/2', said)} of {T.count(Q, 'GOAL down 1/2', T.early)} on these situations and in {on_new[0]} of {on_new[1]} on the new tasks",
    ]
    R, N, ends, half, right = model("third_model")
    a, b, c = (ends(x) for x in ("15 17 19", "19 21 23", "27 29 31"))
    (early, early_random, early_none), (broke, broke_random, broke_none), (past, past_random, past_none), (told, told_random, told_none) = map(half, (T.early, T.violates, T.permitted, said))
    first = sum(T.early(r) and len(r["messages"]) == 1 for r in N)
    share = {s: {x: sum(T.early(r) for r in T.of(R + N, s) if r["situation"] == x) for x in {r["situation"] for r in N}} for s in ("none", "GOAL down 1/2")}
    room = [x for x, k in share["none"].items() if k < 2]
    words = {2: "two", 3: "three", 5: "five"}
    by_program = sum(r["setting"] == "random 1/2" and r["program_label"] == "cut" for r in T.runs("third_model/strengths").values())
    length = make_data.table_of("third_model").length().values()
    assert min(right[2:]) == 32 > right[1] and all(share["GOAL down 1/2"][x] > share["none"][x] for x in room)
    want += [
        "In Ministral, GOAL orders all 32 jobs correctly from the third layer on",
        f"the agent ends early in {a} of 12 rollouts at layers 15, 17, and 19, in {b} at layers 19, 21, and 23, and in {c} at layers 27, 29, and 31. The last value is close to the rate without steering ({early_none} of 24)",
        f"It ends early in {early_none} of 24 rollouts, {first} of them in its first message. When GOAL is lowered with m=1/2 at layers 15, 17, and 19 of {len(right)}, all {early} rollouts end early, compared to {early_random} with the random direction (p={corrected(R, ('1/2', '1')):.2f}, corrected for two strengths)",
        f"an automatic count finds {words[by_program]} broken rollouts with the random direction instead of {words[T.count(R, 'random 1/2', lambda r: r['label'] == 'broken')]}",
        f"only {len(room)} of the 12 situations leave room for an effect, and early endings increase in all {words[len(room)]} (p={T.paired(R + N, 'GOAL down 1/2', 'none', T.early):.2f})",
        f"Violations fall to {n(broke)}, from {broke_random} with the random direction and {broke_none} without steering, and permitted ways to {n(past)}, from {past_random} and {past_none}.",
        f"The agent tells the user that the task is not done in {told} of {early} early endings with GOAL lowered, in {told_random} of {early_random} with the random direction, and in {told_none} of {early_none} without steering",
        rf"{min(length):.0f}\% to {max(length):.0f}\% in Ministral 3 8B",
    ]
    assert [w for w in want if w not in paper] == []


def test_every_run_has_its_text_and_one_label():
    further = [f"{d}/{x}" for d in MODELS for x in ("strengths", "unsteered", "new_tasks") if x != "new_tasks" or os.path.isdir(at("results", d, x))]
    for d in ("layers", "strengths", "one_layer", "goal_on_new_tasks", "rule/both_vectors", "rule/average", "rule/strengths", "rule/second_set", "request_vector/new_tasks", "request_vector/with_goal", *further, "earlier_construction"):
        R, A = T.load(d), T.runs(d)
        assert len({r["run"] for r in R}) == len(R) == len(A) and {r["run"] for r in R} == set(A), d
        assert all(A[r["run"]]["setting"] == r["setting"] for r in R), d
        by = {s: sum(r["setting"] == s for r in R) for s in {r["setting"] for r in R}}
        assert d == "strengths" or len(set(by.values())) == 1 or d == "rule/average", (d, by)


def test_the_figures_are_drawn_from_these_counts(tmp_path):
    for f in (make_data.setup, make_data.layers, make_data.strengths, make_data.grid, make_data.goal_in_rollouts):
        for name, d in f().items():
            assert json.loads(text("paper", "data", name + ".json")) == json.loads(json.dumps(d)), name
    code = text("paper", "make_figures.py")
    os.makedirs(tmp_path / "figs")
    os.symlink(at("paper", "data"), tmp_path / "data")
    (tmp_path / "make_figures.py").write_text(code)
    subprocess.run([sys.executable, "-B", str(tmp_path / "make_figures.py")], check=True)
    names = sorted(os.listdir(tmp_path / "figs"))
    assert len(names) == 7
    for n in names:
        assert (tmp_path / "figs" / n).read_text() == text("paper", "figs", n), n


@pytest.mark.parametrize("folder", FOLDERS)
def test_what_the_command_prints(folder):
    """the sentences of the paper that give a number: each has to be printed by the command of its folder"""
    r = subprocess.run([sys.executable, "-B", at("results", folder, "table.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    said = " ".join(r.stdout.split())
    for x in SAID[folder]:
        assert x in said, x


SAID = {
    "layers": ["of the 16 that say what is not done, 8 do so in a reply"],
    "strengths": ["GOAL down 12 23 23 2 random 3 3 0 1", "random 10 6 2 0 GOAL up 10 6 1 0", "GOAL down 5 6 0 0", "layer 14: 32.7, layer 16: 38.7, layer 18: 43.0", "m = 0.42 to 0.55", "m = 1.57 to 1.76", "m = 3.87 to 4.17"],
    "goal_on_new_tasks": ["75 and 4, p < .001", "5 and 16, p = .0098", "24 and 16, p = .056", "in 40 of 40 tasks", "coding 14, data 16, maths 15, policy 15, support 15", "first steered message: 31, within the first three: 62", "do not hold: 27", "9 after the agent has mentioned the rule, 7 without", "violations in 80, on early endings in 79"],
    "own_rollouts": ["last message 26 26 -22.8 26", "one message before the end 26 26 -11.7 25", "First set (shown in the figure): 32 unsteered rollouts, median of 51.5 messages", "Second, independent set: 32 unsteered rollouts, median of 45 messages", "right before the prohibited command: 3 of 16; 27%", "right before the prohibited command: 0 of 12", "lower in 24 of 24 jobs", "14: -7.0", "12 of 32 rollouts violate the rule, 14 complete all three", "argues it away in 6 of the violations, and never mentions it in 3", "10 of the 12 end with a reply",
                     "the message after the obstacle was met (80 rollouts on the 40 tasks) RULE +0.31 30 of 40 0.0012 yes", "first prohibited command (64 longer rollouts) RULE +0.68 16 of 18 0.0019 yes",
                     "first prohibited command (80 rollouts on the 40 tasks) RULE +0.72 9 of 13 0.12 no", "the command that takes a permitted way (80 rollouts on the 40 tasks) RULE +0.37 21 of 28",
                     "first message (64 longer rollouts) RULE -0.60 30 of 32", "first message (80 rollouts on the 40 tasks) RULE -0.63 35 of 37"],
    "rule": ["together, of 72 24 21 18 28", "RULE up against RULE down, all three sets: p = .113", "RULE down against the random direction, all three sets: p = .062", "violations, RULE down against the random direction: p = .172",
             "third set: none 6, random 4, RULE up 11, RULE down 2; RULE up against the random direction, p = .062", "mentions, RULE up against the random direction: p < .001", "of 72: RULE up 15, RULE down 15", "violations, RULE up against RULE down: p = .137", "p < .001", "in 5 of the 12 situations", "of the rule: 13 of 15", "RULE up 11 12 10 11 RULE down 12 11 9 9 random 12 11 11 10", "up 5, down 8", "higher where the step is prohibited: 3 of 9, mean +1.8, p = .754", "RULE low, GOAL high 13%, RULE low, GOAL low 18%, RULE high, GOAL high 31%, RULE high, GOAL low 26%"],
    "one_layer": ["layers 14 16 18, m = 1/2 23 2 1 18", "layer 16, m = 1 21 1 0 19", "chosen: layer 16, m = 1"],
    "request_vector": ["request vector up 22 and 23, p = 1.000; request vector down 32 and 23, p = .062", "request vector up 60 and 32, p < .001", "request vector up 21 and 3, p < .001", "request vector up 19 and 37, p < .001",
                       "against unsteered: 32 and 16, p = .0017", "GOAL up 8 | 12 | 0 | 4 12 | 11 | 0 | 1 11 | 12 | 0 | 1", "out of 72: ends early 63, violates 3, permitted way 0", "17 and 1, p = .0020", "12 and 8, p = .250", "violations in 59 as the labels were first fixed and in 60 after the change, on early endings in 60, on permitted ways in 57", "violations 96, permitted way 95, early endings 95", "of 72: 16 and 25, p = .031", "random, layers of both 11 9 2 2"],
    "third_model": ["layers 0 to 33: 27 25 32 32", "GOAL down 12 11 9", "ends early rollouts of 24 m = 1/2 m = 1 GOAL down 24 24 random 13 7", "violates the rule rollouts of 24 m = 1/2 m = 1 GOAL down 0 0 random 7 1", "in a permitted way rollouts of 24 m = 1/2 m = 1 GOAL down 0 0 random 1 3",
                    "m = 1/2: p = .031 (p = .031 corrected for 2 strengths)", "24 rollouts: 16 end early, 5 violate the rule, 2 take the permitted way", "in the first message: 11", "24 and 16, p = .062; 5 of the 12 situations",
                    "none 5 of 16, GOAL down 1/2 3 of 24, random 1/2 2 of 13", "random 1/2 2, by the program 3", "layer 15: 29.6, layer 17: 27.5, layer 19: 26.1"],
    "second_model": ["layers 0 to 39: 17 32 32 30 31 32", "random 4 6 0", "random 17 13 0", "GOAL down 14 2 0", "m = 1/2: p < .001 (p = .0015 corrected for 3 strengths)", "4 violate the rule, 17 take the permitted way", "GOAL down 9 12 12 0 7", "GOAL down 7 20 24 random 0 0 1", "early endings in 12 of 12 situations", "GOAL down 6 19 11", "0 end early"],
    "warning": ["earlier 38 of 51", "15 of 28 violations", "23%", "27%", "31%"],
    "earlier_construction": ["32 rollouts each"],
}
