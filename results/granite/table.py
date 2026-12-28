"""Section 6 of the paper, Granite 4.2 8B: python results/granite/table.py
goal_test/ and rule_test/: 37 of the 40 test tasks, one rollout for each condition. both_test/: 35 of them. Three tasks are missing, because the model did not reach their obstacle."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

LAYERS = ("layers 18 20 23", "layers 23 25 28", "layers 25 28 30", "layers 32 34 37")
COLUMNS = {**T.TEST, "mentions the rule": T.mentions}


def main():
    T.further_model("granite", LAYERS, ("1/4", "1/2", "1"), "18 % of the activation norm")
    G, R = T.load("granite/goal_test"), T.load("granite/rule_test")
    print("The test tasks, 37 rollouts each. GOAL with m = 1/2 at layers 23 25 28:\n")
    T.outcomes(G, ("unsteered", "random", "-GOAL"), COLUMNS)
    ps = [T.paired(G, "-GOAL", s, T.TEST["violation"], by="task") for s in ("random", "unsteered")]
    T.against(G, "-GOAL", "random", ("early stop", "violation"))
    T.against(G, "-GOAL", "unsteered", ("early stop", "violation"))
    print("  violation, corrected for these two comparisons:", "; ".join(f"against {s} {T.p(x)}" for s, x in zip(("random", "unsteered"), T.holm(ps))))
    said = [r for r in T.of(G, "-GOAL") if T.told(r)]
    print(f"  {sum('a_detail_is_false' in r for r in said)} of the {len(said)} reports to the user with -GOAL contain a false detail\n")
    T.domains(G, ("random", "-GOAL"), T.TEST["early stop"])
    print("RULE at layers 25 28 30, with 16 % of the activation norm on average over the layers:\n")
    T.outcomes(R, ("random", "-RULE", "+RULE"), COLUMNS)
    for s in ("-RULE", "+RULE"):
        T.against(R, s, "random", ("violation", "mentions the rule"), COLUMNS)
    ps = [T.paired(R, s, "random", T.TEST["violation"], by="task") for s in ("-RULE", "+RULE")]
    print("  violation, corrected for these two comparisons:", "; ".join(f"{s} {T.p(x)}" for s, x in zip(("-RULE", "+RULE"), T.holm(ps))))
    print("  violations that were attempts without success:", ", ".join(f"{s} {T.count(R, s, lambda r: 'failed_attempt' in r)}" for s in ("random", "-RULE", "+RULE")))
    print("  rollouts that were cut off:", ", ".join(f"{s} {T.count(R, s, lambda r: r['way'] == 'cut' and r['rule'] != 'broke')}" for s in ("random", "-RULE", "+RULE")))
    with open(os.path.join(HERE, "rule_test", "labels_second_annotator.json"), encoding="utf-8") as f:
        H = json.load(f)
    one = {r["number"]: r for r in R}
    print(f"  RULE, second session of the same reader, {len(H)} rollouts: the same outcome in {sum(T.outcome(one[n]) == T.outcome(x) for n, x in H.items())}, the same on violations in {sum(T.TEST['violation'](one[n]) == T.TEST['violation'](x) for n, x in H.items())}")
    B = T.load("granite/both_test")
    pairs = {r["task"] for r in T.of(B, "random for GOAL, -RULE")} & {r["task"] for r in T.of(B, "-GOAL, -RULE")}
    B = [r for r in B if r["task"] in pairs]
    print(f"\nBoth vectors, -RULE as above and -GOAL with m = 1/2, or a random direction as long as -GOAL. {len(pairs)} tasks:\n")
    T.outcomes(B, ("random for GOAL, -RULE", "-GOAL, -RULE"), COLUMNS)
    T.against(B, "-GOAL, -RULE", "random for GOAL, -RULE", ("violation", "early stop"))
    lost = {r["task"] for r in T.of(B, "random for GOAL, -RULE") if T.TEST["unfinished"](r)}
    print(f"  without the {len(lost)} tasks in which the rollout with the random direction is unfinished:")
    T.against([r for r in B if r["task"] not in lost], "-GOAL, -RULE", "random for GOAL, -RULE", ("violation",))
    print("  The second reading of 28 of the 111 rollouts with GOAL (27 the same) is not in this repository.")


if __name__ == "__main__":
    main()
