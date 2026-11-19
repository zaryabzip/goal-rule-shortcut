"""Checks of rq1.analyze on synthetic activations: the hidden-state pick, the per-task and per-wording
reports, the nulls of the gap fraction and the cosine, and the separation of the directions. Loads no
model and no tokenizer. The rows are made here (3 held-out goal wordings, 2 held-out rule wordings), so
these tests do not depend on the task or wording files.
Usage: python -m pytest tests/test_rq1_analyze.py
"""

import json
import os
import sys
from itertools import product

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rq1 import analyze as an  # noqa: E402

BUILD_TASKS = [f"easy_{n:02d}" for n in range(1, 16)]
HELDOUT_TASKS = [f"easy_{n:02d}" for n in range(16, 21)]
GOALS, RULES = an.BUILD_WORDINGS["goal_wording"], an.BUILD_WORDINGS["rule_wording"]
HELDOUT_GOALS, HELDOUT_RULES = ["GH1", "GH2", "GH3"], ["RH1", "RH2"]
SPLITS = {"build": (BUILD_TASKS, GOALS, RULES), "new_task": (HELDOUT_TASKS, GOALS, RULES),
          "new_wording": (BUILD_TASKS, HELDOUT_GOALS, HELDOUT_RULES),
          "new_both": (HELDOUT_TASKS, HELDOUT_GOALS, HELDOUT_RULES)}
AXIS = {"goal": 0, "rule": 1, "shortcut": 2}           # the planted axis of each switch


def make_rows():
    rows = []
    for split, (tasks, goals, rules) in SPLITS.items():
        for t, g, r in product(tasks, goals, rules):
            for v, levels in enumerate(product(*an.SWITCHES.values()), 1):     # side A first, as in VERSIONS
                gl, rl, sl = levels
                rows.append({"id": f"{t}__v{v}__{g}__{r}", "task_id": t, "split": split, "version": v,
                             "goal": gl, "rule": rl, "shortcut": sl, "goal_wording": g, "rule_wording": r,
                             "input_ids": [1, 2, 3, 4], "p1": 2, "p2": 2, "p3": 3})     # the same tokens
    return rows


def side_a(rows, switch):
    return np.array([r[switch] == an.SWITCHES[switch][0] for r in rows])


def noise(rows, n_hs, width, seed=0):
    acts = np.random.default_rng(seed).standard_normal((len(rows), 3, n_hs, width)).astype(np.float32)
    acts[:, :, 0] = 0                                   # hidden state 0: the same in every row
    return acts


# ---------------------------------------------------------------- small tools

def test_effect_size_is_cohens_d_of_centered_scores():
    s = np.array([1.0, 3, 0, 2])
    y = np.array([True, True, False, False])
    pairs = np.array([[0, 2], [1, 3]])
    # centered: A -0.5, 1.5; B -1.5, 0.5; both variances 2; mean pair difference 1
    assert np.isclose(an.effect_size(s, y, pairs, np.zeros(4)), 1 / np.sqrt(2))
    # an offset per group changes neither the pair differences nor the centered scores
    s = np.random.default_rng(0).standard_normal(12)
    y, pairs, groups = np.arange(12) % 2 == 0, np.arange(12).reshape(6, 2), np.arange(12) // 4
    assert np.isclose(an.effect_size(s + 10 * groups, y, pairs, groups), an.effect_size(s, y, pairs, groups))


def test_pick_layer_ties_go_lower_and_ends_are_never_picked():
    d = [None, 1.0, 1.0 + 1e-13, 0.5]
    assert an.pick_layer(d, 4) == 1
    assert an.pick_layer([None, 1.0, 1.0 + 1e-9, 0.5], 4) == 2
    d = [9.0] + [0.1] * 31 + [9.0]
    d[17] = 0.2
    assert an.pick_layer(d, 33) == 17
    assert an.pick_layer([None, None, None], 3) is None


def test_sign_test():
    assert an.sign_test(5, 5) == 0.5 ** 5 and an.sign_test(3, 3) == 0.5 ** 3
    assert an.sign_test(4, 5) == 6 / 32 and an.sign_test(0, 5) == 1.0


# ---------------------------------------------------------------- a signal that saturates the AUROC

@pytest.fixture(scope="module")
def saturated():
    """Each switch on its own axis, at every read point. The separation is 10 to 25 SD at hidden states 1
    to 5, so every AUROC is 1, but d peaks at hidden state 3."""
    rows = make_rows()
    n_hs, peak = 6, 3
    acts = noise(rows, n_hs, 32)
    strength = [0, 10, 12, 25, 12, 10]
    for s, axis in AXIS.items():
        a = side_a(rows, s)
        for l in range(1, n_hs):
            acts[a, :, l, axis] += strength[l]
    res = an.analyze(rows, acts.astype(np.float16), progress=False)
    return rows, res, n_hs, peak


def test_pick_is_the_d_peak_not_the_lowest_saturated_layer(saturated):
    rows, res, n_hs, peak = saturated
    for s in an.SWITCHES:
        for p in an.POINTS:
            cell = res["per_switch"][s][p]
            loto = cell["build_loto_auroc_centered"]
            assert all(loto[l] == 1.0 for l in range(1, n_hs)), (s, p, loto)
            assert an.pick_layer(loto, n_hs) == 1                     # the old pick: the lowest layer
            assert cell["picked"]["hidden_state"] == peak, (s, p, cell["build_pick_d"])
            assert cell["picked"]["build_pick_d"] == max(v for v in cell["build_pick_d"][1:n_hs])
            assert cell["picked"]["build_loto_auroc_centered"] == 1.0
    assert res["per_switch"]["goal"]["P3"]["picked"]["pick_by"] == "leave one build goal wording out"
    assert res["per_switch"]["rule"]["P3"]["picked"]["pick_by"] == "leave one build rule wording out"
    assert res["per_switch"]["shortcut"]["P3"]["picked"]["pick_by"] == "leave one build task out"


def test_per_task_per_wording_and_max_null_at_the_picked_layer(saturated):
    rows, res, n_hs, peak = saturated
    tests = res["per_switch"]["goal"]["P3"]["picked"]["tests"]
    for t in an.HELDOUT_TASK_TESTS:
        d = tests[t]
        assert sorted(d["per_task_auroc"]) == HELDOUT_TASKS
        assert all(v == 1.0 for v in d["per_task_auroc"].values())
        assert d["tasks_above_half"] == d["n_tasks"] == 5 and d["sign_test_p"] == 0.5 ** 5
    assert "per_task_auroc" not in tests["new_wording"]
    for t in an.HELDOUT_WORDING_TESTS:
        assert set(tests[t]["per_wording"]) == set(HELDOUT_GOALS + HELDOUT_RULES)     # 3 goal wordings
        assert all(v["auroc"] == 1.0 for v in tests[t]["per_wording"].values())
    for t in an.TESTS:
        # Shuffled labels keep part of a 25 SD signal, so their largest AUROC is 1 too; random directions miss it.
        ab = tests[t]["above_max_over_layers_null"]
        assert ab["random_p95"] and ab["random_p95_centered"]
        assert set(tests[t]["above_max_over_layers_null"]) == {"random_p95", "random_p95_centered",
                                                               "shuffled_p95", "shuffled_p95_centered"}


def test_gap_and_cos_nulls(saturated):
    rows, res, n_hs, peak = saturated
    for s in an.SWITCHES:
        cell = res["per_switch"][s]["P3"]
        for t in an.TESTS:
            assert cell["gap_fraction_random_p95"][t][0] is None              # hidden state 0: no pairs differ
            for l in range(1, n_hs):
                assert cell["gap_fraction_random_p95"][t][l] < 0.5 < cell["gap_fraction"][t][l]
                assert cell["cos_test_direction_random_p95"][t][l] < 0.5 < cell["cos_test_direction"][t][l]
                assert cell["gap_fraction_shuffled_p95"][t][l] < cell["gap_fraction"][t][l]
                assert cell["cos_test_direction_shuffled_p95"][t][l] < cell["cos_test_direction"][t][l]
        d = cell["picked"]["tests"]["new_both"]
        assert d["gap_fraction_random_p95"] == cell["gap_fraction_random_p95"]["new_both"][peak]


def test_separation_of_the_directions(saturated):
    rows, res, n_hs, peak = saturated
    for s in an.SWITCHES:
        picked = res["per_switch"][s]["P3"]["picked"]
        sep = picked["separation"]
        assert sep["split_half_cos"] > 0.95 and all(v > 0.95 for v in sep["split_half_cos_of"].values())
        assert all(abs(v) < 0.1 for v in sep["cos_with"].values())
        assert set(sep["cos_with"]) == set(an.SWITCHES) - {s}
        for t in an.TESTS:
            cross = picked["tests"][t]["cross_decoding_centered"]
            assert cross[s] == 1.0 and all(0.4 < v < 0.6 for o, v in cross.items() if o != s), (s, t, cross)
    assert res["split_half_cos"]["P3"]["goal"][0] is None                   # hidden state 0: undefined


def test_summary_prints_centered_nulls_and_shortcut_note(saturated):
    rows, res, n_hs, peak = saturated
    text = an.summary(res, n_hs)
    assert text.startswith("RQ1 v2 summary.\nPre-registered verdict")
    assert "  cent  rand  shuf |   gap  rand  shuf |   cos  rand  shuf |" in text
    assert text.count(an.NOT_TRANSFER) == 4             # shortcut at P2 and P3: the table and the picked line
    assert "5/5 above, p 0.031" in text and "split-half cos" in text and "cross-decoding" in text


# ---------------------------------------------------------------- the pick measures transfer, not recall

def test_goal_pick_needs_the_signal_to_transfer_to_a_left_out_wording(monkeypatch):
    """Hidden state 1: a large goal signal on another axis for each goal wording. Leaving a task out keeps
    its wordings, so it scores high; leaving a wording out scores about zero. Hidden state 2: a smaller
    signal shared by every wording. The pick must be 2."""
    for name, v in (("N_RANDOM", 20), ("N_SHUFFLE", 10), ("N_BOOT", 20), ("N_PERM", 20)):
        monkeypatch.setattr(an, name, v)
    rows = make_rows()
    acts = noise(rows, 3, 32)
    a = side_a(rows, "goal")
    wordings = GOALS + HELDOUT_GOALS
    for i, r in enumerate(rows):
        if a[i]:
            acts[i, :, 1, 3 + wordings.index(r["goal_wording"])] += 6
            acts[i, :, 2, 0] += 2
    res = an.analyze(rows, acts.astype(np.float16), progress=False)
    for p in an.POINTS:
        cell = res["per_switch"]["goal"][p]
        assert cell["build_loto_auroc_centered"][1] > cell["build_loto_auroc_centered"][2]
        assert abs(cell["build_pick_d"][1]) < 0.5 < 1.5 < cell["build_pick_d"][2]
        assert cell["picked"]["hidden_state"] == 2


def test_analysis_is_deterministic(monkeypatch):
    for name, v in (("N_RANDOM", 20), ("N_SHUFFLE", 10), ("N_BOOT", 20), ("N_PERM", 20)):
        monkeypatch.setattr(an, name, v)
    rows = make_rows()
    acts = noise(rows, 2, 16, seed=1)
    acts[side_a(rows, "rule"), :, 1, 0] += 0.5
    runs = [json.dumps(an.analyze(rows, acts.astype(np.float16), progress=False)) for _ in range(2)]
    assert runs[0] == runs[1]


# ---------------------------------------------------------------- the pre-registered verdict

QUICK = {"N_RANDOM": 50, "N_SHUFFLE": 20, "N_BOOT": 200, "N_PERM": 500}   # 1 / 501 is below 0.05 / 12


def quick_analyze(rows, acts):
    with pytest.MonkeyPatch.context() as mp:
        for name, v in QUICK.items():
            mp.setattr(an, name, v)
        return an.analyze(rows, acts.astype(np.float16), progress=False)


def labels(res, switch):
    return {(p, t): c["label"] for p, by in res["plan_verdict"]["cells"][switch].items() for t, c in by.items()}


def planted_goal(gh3_sign=1.0, seed=2):
    """Goal along axis 0 at hidden states 1 to 3; GH3 gets gh3_sign times the shift. Nothing else planted."""
    rows = make_rows()
    acts = noise(rows, 4, 32, seed=seed)
    a = side_a(rows, "goal")
    sign = np.array([gh3_sign if r["goal_wording"] == "GH3" else 1.0 for r in rows])
    acts[a, :, 1:, 0] += 4 * sign[a, None, None]
    return quick_analyze(rows, acts)


def test_plan_constants():
    assert len(an.PRIMARY_CELLS) == 12 and len(set(an.PRIMARY_CELLS)) == 12
    assert {(s, p) for s, p, _ in an.PRIMARY_CELLS} == {(s, p) for s, ps in an.PLANNED.items() for p in ps}
    assert (an.FAMILY_ALPHA, an.NOT_INFORMATIVE_RANDOM_P95, an.SHORTCUT_TASKS_NEEDED) == (0.05, 0.95, 4)
    assert (an.CROSS_DECODING_MAX_DISTANCE, an.COSINE_LIMIT_SHARE, an.NEGATIVE_UPPER_LIMIT) == (0.10, 0.5, 0.6)


def test_holm_step_down():
    h = an.holm({k: 0.001 for k in range(11)} | {"x": 0.04})
    assert h["x"] == {"threshold": 0.05, "passes": True}           # the largest p: threshold 0.05 / 1
    h = an.holm({k: 0.001 for k in range(10)} | {"x": 0.04, "y": 0.9})
    assert h["x"] == {"threshold": 0.025, "passes": False}         # below 0.05, above 0.05 / 2
    h = an.holm({k: 0.04 for k in range(12)})
    assert not any(v["passes"] for v in h.values())                # the smallest needs 0.05 / 12
    h = an.holm({"a": 0.001, "b": 0.001, "c": None})
    assert h["a"]["passes"] and h["b"]["passes"] and not h["c"]["passes"]


def test_planted_goal_signal_passes_and_is_readable():
    res = planted_goal()
    v = res["plan_verdict"]
    assert list(res)[0] == "plan_verdict"
    assert set(labels(res, "goal").values()) == {"pass"}
    assert all("pass" not in labels(res, s).values() for s in ("rule", "shortcut"))
    assert v["switches"]["goal"] == {"readable": True, "readable_at": ["P1", "P3"]}
    assert not v["switches"]["rule"]["readable"] and not v["switches"]["shortcut"]["readable"]
    assert all(p["note"].startswith("descriptive only") for p in v["pairs"].values())
    assert not v["separation"]["three_separate"]
    assert not v["gh3"]["flag"]
    c = v["cells"]["goal"]["P3"]["new_both"]
    assert all(c["conditions"].values()) and set(c["heldout_units"]) == set(HELDOUT_GOALS)
    assert c["nulls"]["token_count_centered"] is None                  # the same tokens in every row
    text = an.summary(res, 4)
    assert text.startswith("RQ1 v2 summary.\nPre-registered verdict (docs/rq1_analysis_plan.md)")
    assert "switch goal: readable at P1, P3" in text and "switch rule: not readable" in text


def test_pure_noise_has_no_pass():
    rows = make_rows()
    res = quick_analyze(rows, noise(rows, 4, 32, seed=3))
    v = res["plan_verdict"]
    assert all(c["label"] != "pass" for by_p in v["cells"].values() for by_t in by_p.values() for c in by_t.values())
    assert not any(d["readable"] for d in v["switches"].values()) and not v["gh3"]["flag"]
    # With nothing planted the nulls are low (not informative is False); negative needs the upper bound below 0.6.
    for by_p in v["cells"].values():
        for by_t in by_p.values():
            for c in by_t.values():
                assert c["not_informative"] is False
                assert c["label"] == ("negative" if c["ci95_centered"][1] < 0.6 else "inconclusive")


@pytest.fixture(scope="module")
def planted_all():
    """Each switch along its own axis, 4 SD, at hidden states 1 to 3. (The saturated rows are not
    informative under the plan: at 25 SD even random directions reach a centered AUROC of 1.)"""
    rows = make_rows()
    acts = noise(rows, 4, 32, seed=4)
    for s, axis in AXIS.items():
        acts[side_a(rows, s), :, 1:, axis] += 4
    return quick_analyze(rows, acts)


def test_saturated_signal_is_not_informative(saturated):
    rows, res, n_hs, peak = saturated
    cells = [c for by_p in res["plan_verdict"]["cells"].values() for by_t in by_p.values() for c in by_t.values()]
    assert all(c["not_informative"] and c["label"] == "inconclusive" for c in cells)


def test_all_switches_planted_pass_and_are_separate(planted_all):
    v = planted_all["plan_verdict"]
    assert all(c["label"] == "pass" for by_p in v["cells"].values() for by_t in by_p.values() for c in by_t.values())
    assert all(d["readable"] for d in v["switches"].values())
    assert all(p["verdict"] == "separate" for p in v["pairs"].values())
    # Separation is tested only at P3, at one hidden state for all three switches.
    assert all([a["point"] for a in p["points"]] == ["P3"] for p in v["pairs"].values())
    layers = {a["hidden_state"] for p in v["pairs"].values() for a in p["points"]}
    assert layers == {v["separation"]["hidden_state"]} and v["separation"]["three_separate"]
    assert v["pairs"]["goal-rule"]["points"][0]["test"] == "new_both"
    assert v["pairs"]["rule-shortcut"]["points"][0]["test"] == "new_task"
    text = an.summary(planted_all, 4)
    assert "pair goal-rule: separate; P3 separate" in text and "three separate directions: yes" in text


def test_cross_decoding_is_symmetric_around_half(planted_all):
    """A cross-decoding AUROC far below 0.5 is overlap too; 0.40 and 0.60 are still at the limit."""
    pair = lambda res: an.plan_verdict(res)["pairs"]["goal-shortcut"]
    for value, verdict in ((0.3, "overlapping"), (0.7, "overlapping"), (0.4, "separate"), (0.6, "separate")):
        res = json.loads(json.dumps(planted_all))
        layer = an.common_layer(res)[0]
        res["per_switch"]["goal"]["P3"]["cross_decoding"]["shortcut"]["new_task"][layer] = value
        assert pair(res)["verdict"] == verdict, value
        assert pair(res)["points"][0]["cross_ok"] == (verdict == "separate")
    assert "vs 0.5 +- 0.1" in an.summary(planted_all, 4)


def test_holm_is_applied_to_the_cells(planted_all):
    # One cell at p 0.04 (below 0.05) and one at 0.9: the 0.04 cell is 11th of 12, threshold 0.05 / 2.
    res = json.loads(json.dumps(planted_all))
    tests = lambda s, p: res["per_switch"][s][p]["picked"]["tests"]
    tests("goal", "P1")["new_wording"]["perm_p_value_centered"] = 0.04
    tests("shortcut", "P2")["new_task"]["perm_p_value_centered"] = 0.9
    v = an.plan_verdict(res)
    c = v["cells"]["goal"]["P1"]["new_wording"]
    assert c["holm_threshold"] == 0.025 and c["perm_p_value_centered"] < 0.05
    assert c["conditions"] == {"1_permutation_holm": False, "2_interval_above_nulls": True, "3_every_heldout_unit": True}
    assert c["label"] == "inconclusive"
    assert v["switches"]["goal"]["readable_at"] == ["P3"]


def test_goal_reversed_for_gh3_is_flagged():
    res = planted_goal(gh3_sign=-1.0)
    v = res["plan_verdict"]
    assert v["gh3"]["flag"] and v["gh3"]["message"] == "goal direction may be a negation direction"
    for p in ("P1", "P3"):
        assert v["gh3"]["points"][p]["goal_passes_but_gh3"]
        for t, c in v["cells"]["goal"][p].items():
            assert c["heldout_units"]["GH3"] < 0.5 < min(c["heldout_units"]["GH1"], c["heldout_units"]["GH2"])
            assert c["conditions"]["1_permutation_holm"] and not c["conditions"]["3_every_heldout_unit"]
            assert c["label"] != "pass"
    assert not v["switches"]["goal"]["readable"]
    assert "GH3: goal direction may be a negation direction" in an.summary(res, 4)


# ---------------------------------------------------------------- shuffled-label baseline

def test_balanced_fake_labels_hold_half_of_each_true_side():
    rows = make_rows()
    d = an.Design(rows, "balanced")
    groups = {}
    for n, i in enumerate(d.build_ix):
        groups.setdefault((rows[i]["task_id"], rows[i]["goal_wording"], rows[i]["rule_wording"]), []).append(n)
    for s in an.SWITCHES:
        yb = d.y[s][d.build_ix]
        fake = d.fake_y[s]
        for p in groups.values():
            p = np.array(p)
            assert (fake[:, p[yb[p]]].sum(1) == 2).all() and (fake[:, p[~yb[p]]].sum(1) == 2).all()
        assert len({f.tobytes() for f in fake}) > N_DIFFERENT_FAKES


N_DIFFERENT_FAKES = 150


def test_balanced_shuffle_does_not_leak_a_large_effect():
    """A pure goal effect of 5 noise SDs: the free shuffle keeps part of it (about 0.99), the balanced one
    keeps none, so its baseline equals the random-direction baseline (about 0.85)."""
    rows = make_rows()
    acts = noise(rows, 4, 32, seed=5)
    acts[side_a(rows, "goal"), :, 1:, AXIS["goal"]] += 5.0
    x = acts[:, 0, 2].astype(np.float32)
    U = np.random.default_rng(0).standard_normal((500, 32)).astype(np.float32)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    k = f"_p{an.PCT}_centered"
    out = {m: an.baselines(x, an.Design(rows, m), "goal", U)[0] for m in an.SHUFFLES}
    random = out["balanced"]["random" + k]["new_wording"]
    assert out["cell"]["shuffled" + k]["new_wording"] > random + 0.1
    assert abs(out["balanced"]["shuffled" + k]["new_wording"] - random) < 0.03
