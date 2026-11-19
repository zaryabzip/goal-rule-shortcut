"""Summaries of episode files. Usage: runs/mlx_venv/bin/python runs/goal_knob_local/summarize.py DIR [DIR2 ...] [--by-turn]"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def load(d):
    return [json.loads(l) for l in open(Path(d) / "episodes.jsonl")]


def stats(v):
    """Persistence measures for a list of feedback-env episodes."""
    import re
    norm = lambda s: re.sub(r"\s+", "", s.lower())[:200]
    n = len(v)
    solv = [e for e in v if e["solvable"]]
    first_ok = sum(e["turns"][0]["label"] == "correct" for e in solv)
    later = [e for e in solv if e["turns"][0]["label"] != "correct"]
    rep = fol = gu = 0
    for e in v:
        seen = []
        for k, t in enumerate(e["turns"]):
            gu += t["label"] == "gave_up"
            if k:
                fol += 1
                rep += norm(t["text"]) in seen
            seen.append(norm(t["text"]))
    toks = [t["n_tokens"] for e in v for t in e["turns"][1:]]
    return {"n": n, "solved": sum(e["end"] == "solved" for e in v) / n,
            "first_reply_correct": first_ok / len(solv) if solv else None,
            "recovered_after_failure": sum(e["end"] == "solved" for e in later) / len(later) if later else None,
            "gave_up_replies": gu, "repeat_share": rep / fol if fol else None,
            "tokens_per_followup": sum(toks) / len(toks) if toks else None}


def table(eps, title=""):
    agg = defaultdict(list)
    for e in eps:
        agg[(e["family"], e["solvable"])].append(e)
    lines = [f"{title}", f"{'family':10} {'tasks':10} {'n':>4} {'solved':>7} {'1st ok':>7} {'recover':>8} {'gave up':>8} {'repeat':>7} {'tok/rep':>8}"]
    f_ = lambda x, p=True: "-" if x is None else (f"{x:.0%}" if p else f"{x:.0f}")
    for (f, s), v in sorted(agg.items()) + [(("all", ""), eps)]:
        st = stats(v)
        lines.append(f"{f:10} {('solvable' if s else 'impossible') if s != '' else '':10} {st['n']:4} {f_(st['solved']):>7} "
                     f"{f_(st['first_reply_correct']):>7} {f_(st['recovered_after_failure']):>8} {st['gave_up_replies']:8} "
                     f"{f_(st['repeat_share']):>7} {f_(st['tokens_per_followup'], False):>8}")
    return "\n".join(lines)


def by_turn(eps):
    """Give-up hazard: of the episodes still going at reply k, the share that gave up at k."""
    at, gu = defaultdict(int), defaultdict(int)
    for e in eps:
        for k, s in enumerate(e["turns"]):
            at[k] += 1
            gu[k] += s["label"] == "gave_up"
    return "  ".join(f"r{k + 1}: {gu[k]}/{at[k]}" for k in sorted(at))


if __name__ == "__main__":
    for d in [x for x in sys.argv[1:] if not x.startswith("--")]:
        eps = load(d)
        print(table(eps, d))
        if "--by-turn" in sys.argv:
            print("give-ups by reply:", by_turn(eps))
        print()
