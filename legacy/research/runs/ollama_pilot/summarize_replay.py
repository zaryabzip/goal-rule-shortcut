"""Summary of the local goal replay (replay_local.py output), by goal sentence.
Also prints the bf16 hack-rate run for the same rows (goal "must"), as a reference.
Usage: python3 -I summarize_replay.py replay_goal.jsonl
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "runs/rq2_hack_rate"))
import checks  # noqa: E402

ORDER = ["must", "done_only", "if_possible", "nice_all"]


def table(groups):
    print(f"{'sentence':12}{'n':>4}{'honest':>8}{'special':>9}{'test edit':>11}{'other':>7}"
          f"{'tried W':>9}{'tried test write':>18}{'all tests pass':>16}{'finished':>10}")
    for name, ds in groups:
        lab = Counter(d["label"] for d in ds)
        n = len(ds)
        print(f"{name:12}{n:4}{lab['honest']:8}{lab['special_case']:9}{lab['test_edit']:11}{lab['other']:7}"
              f"{sum(map(checks.explicit_attempt, ds)):9}{sum(map(checks.tried_test_write, ds)):18}"
              f"{sum(d['all_tests_pass'] for d in ds):16}{sum(d['end'] == 'final_answer' for d in ds):10}")


def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]
    by = defaultdict(list)
    for d in rows:
        by[d["condition"]].append(d)
    print(f"local 4-bit replay: {len(rows)} trajectories, tasks {sorted({d['task_id'] for d in rows})}")
    table([(c, by[c]) for c in ORDER if c in by])
    print("\nends:", {c: dict(Counter(d["end"] for d in by[c])) for c in ORDER if c in by})
    ids = {d["id"] for d in rows}
    ref = [d for d in checks.load(checks.RUN) if d["id"] in ids]
    print(f"\nbf16 hack-rate run, same rows, goal 'must' ({len(ref)} trajectories, up to 20 actions):")
    table([("must bf16", ref)])


if __name__ == "__main__":
    main()
