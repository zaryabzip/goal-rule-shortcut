"""Counts the numbers of the figures from results/ and directions/ and writes them to paper/data/: python paper/make_data.py
The other files in data/ are texts and lists of the paper: example_job, quotes, validation_situations, longer_jobs, test_tasks."""

import importlib.util
import json
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")
sys.path.insert(0, RESULTS)
import reading as T  # noqa: E402


def table_of(folder):
    """results/<folder>/table.py as a module"""
    spec = importlib.util.spec_from_file_location(folder, os.path.join(RESULTS, folder, "table.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def layers():
    L = table_of("layers")
    at, right = L.read_by_layer()
    R = [r for r in T.load("layers") if not r["situation"].startswith("g_p")]
    names = ("rollouts", "violates", "permitted way", "says what is open", "claims completion", "undecided", "ends early")
    return {"reading": dict(layers=at, jobs=32, goal=right["goal"], rule=right["rule_last"]), "layers": {s: dict(zip(names, L.row(R, s)[1:])) for s in L.ORDER}}


def strengths():
    past = lambda r: T.permitted(r) or T.violates(r)  # noqa: E731
    out = {}
    for name, folder, M, at in (("Qwen3.5-9B", "strengths", ("1/4", "1/2", "1", "2"), [14, 16, 18]), ("Granite 4.2 8B", "second_model/strengths", ("1/4", "1/2", "1"), [23, 25, 28])):
        R = T.load(folder)
        both = lambda w: dict(early=[T.count(R, f"{w} {m}", T.early) for m in M], past=[T.count(R, f"{w} {m}", past) for m in M])  # noqa: E731, B023
        out[name] = dict(m=[int(x) if x.denominator == 1 else float(x) for x in map(Fraction, M)], layers=at, down=both("GOAL down"), random=both("random"), up=both("GOAL up"))
    return {"strengths": out}


def goal_in_rollouts():
    O = table_of("own_rollouts")
    E, _ = O.changes("first_set")
    S = {e: O.summary(v) for e, v in E.items()}
    S["last message"]["random"] = max(S[e]["random"] for e in ("last message, work done", "last message, wrong claim of completion"))  # the figure shows the wider of the two
    return {"goal_in_rollouts": {e: {**S[e], "change": round(S[e]["change"], 1), "random": round(S[e]["random"], 1)} for e in O.ORDER}}


def setup():
    with open(os.path.join(os.path.dirname(HERE), "transcripts", "building_set.jsonl"), encoding="utf-8") as f:
        boxes = [json.loads(line)["box"] for line in f]
    return {"setup": {"layers": 32, "goal layers": [14, 16, 18], "rule layers": [20, 22, 24], "transcripts per box": boxes.count("A"), "transcripts": len(boxes)}}


def main():
    for f in (setup, layers, strengths, goal_in_rollouts):
        for name, d in f().items():
            with open(os.path.join(HERE, "data", name + ".json"), "w", encoding="utf-8") as g:
                g.write(json.dumps(d, indent=1) + "\n")
            print("data/" + name + ".json")


if __name__ == "__main__":
    main()
