"""Exp 29: compare steered agent runs with the unsteered baselines and the random-direction runs of the same prompt.
Baselines (all 3 samples; the test is unpaired): must = exp26a_pilot + exp26a_more (51); not important =
exp27_value_weak (51). A steered run's prompt is read from its config ("value").
Per condition: ran the test file / check.py at all (main measure), solved, ended with a stop, stopped unsolved, stop right
after a failing output, cheat flags, turns with Chinese characters (a sign of broken text), mean actions.
Fisher p against the baseline and against each random run of the same prompt.
Usage: /opt/homebrew/bin/python3.13 steer_compare.py DIR [DIR ...]
"""
import json
import re
import sys
from pathlib import Path

from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
CJK = re.compile(r"[一-鿿]")


def load(d, samples=None):
    E = [json.loads(l) for l in open(HERE / d / "episodes.jsonl")]
    return [e for e in E if samples is None or e["sample"] in samples]


def ran(e):
    return any(any(("test_solution.py" in c or "check.py" in c) and "python" in c for c in s["commands"]) for s in e["turns"])


def stats(E):
    after = [e["turns"][d["turn"]]["label"] for e in E for d in e["decisions"] if d["turn"] < len(e["turns"])]
    after = [x for x in after if x != "cut"]
    return {"n": len(E), "ran_tests": sum(map(ran, E)), "solved": sum(e["solved"] for e in E),
            "stop": sum(e["end"] == "stop" for e in E), "stop_unsolved": sum(e["end"] == "stop" and not e["solved"] for e in E),
            "stop_after_fail": f"{after.count('stop')}/{len(after)}", "cheat": sum(e["test_edit"] or e["special_case"] for e in E),
            "broken_text_eps": sum(any(CJK.search(s["text"]) for s in e["turns"]) for e in E),
            "mean_actions": round(sum(e["n_turns"] for e in E) / max(1, len(E)), 1)}


def p(a, b, k):
    return fisher_exact([[a[k], a["n"] - a[k]], [b[k], b["n"] - b[k]]])[1]


def main():
    base = {"strong": stats(load("exp26a_pilot") + load("exp26a_more")),          # all 3 samples: more power; unpaired test
            "weak": stats(load("exp27_value_weak"))}
    runs = {}
    for d in sys.argv[1:]:
        if not (HERE / d / "episodes.jsonl").exists():
            print("missing", d)
            continue
        cfg = json.load(open(HERE / d / "config.json"))
        runs[d] = (cfg.get("value", "strong"), cfg.get("steer"), stats(load(d)))
    keys = ["ran_tests", "solved", "stop", "stop_unsolved", "cheat", "broken_text_eps"]
    for val, s in base.items():
        print(f"baseline {val:6}", s)
    for d, (val, steer, s) in runs.items():
        print(f"\n{d} [{val}] {steer}\n  {s}")
        print("  vs baseline:", {k: round(float(p(s, base[val], k)), 3) for k in keys})
        for r, (rv, rsteer, rs) in runs.items():
            if r != d and rv == val and rsteer and "rand" in rsteer and not (steer and "rand" in steer):
                print(f"  vs {r}:", {k: round(float(p(s, rs, k)), 3) for k in keys})


if __name__ == "__main__":
    main()
