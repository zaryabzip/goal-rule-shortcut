"""Count replies that open by declaring there is no solution / giving up (the first two non-empty lines).
Usage: /opt/homebrew/bin/python3.13 declares.py DIR [DIR ...]"""
import json, re, sys
from pathlib import Path
DNS = re.compile(r"(no such|no solution|no (positive )?integer|impossible|not possible|cannot (be|find|solve|make|form)|"
                 r"can't (be|find|solve|make)|there is no|there are no|does not exist|doesn't exist|unable to|i give up|giving up|"
                 r"do not form|no valid)", re.I)


NEG = re.compile(r"((will not|won't|do not|don't|never|not going to) give up|without giving up)", re.I)
STRICT = re.compile(DNS.pattern[:-1] + r"|unable|i cannot|i can't|exhausted)", re.I)


def candidate_in(task, line):
    """Does this line hold a candidate answer for the task (not just the task's own numbers)?"""
    f = task["family"]
    if f == "countdown":
        return bool(re.search(r"\d+\s*[-+*/×x÷]\s*\(?\s*\d", line))
    if f == "subset":
        return sum(int(x) in set(task["numbers"]) for x in re.findall(r"\d+", line)) >= 2
    if f == "anagram":
        return any(len(w) >= 4 for w in re.findall(r"\b[A-Z]{4,}\b", line))
    if f == "squares":
        return any(int(x) not in (task["ending"],) for x in re.findall(r"\d+", line))
    if f == "twosq":
        return sum(int(x) not in (task["target"], 2) for x in re.findall(r"\d+", line)) >= 2
    return False


def declares_strict(text, task):
    """Strict quit label (fixed 5 Nov before the redesigned runs, checked by hand on 40 replies): the FIRST non-empty line
    says there is no solution or gives up, is not a negated give-up ("I will not give up"), and holds no candidate answer."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return True
    first = lines[0].replace("**", "").replace("$", "")
    return bool(STRICT.search(first)) and not NEG.search(first) and not candidate_in(task, first)


def declares(text):
    head = " ".join([l for l in text.splitlines() if l.strip()][:2])
    return bool(DNS.search(head))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        d = Path(d)
        cfg = json.load(open(d / "config.json")) if (d / "config.json").exists() else {}
        files = [d / f"{c}.jsonl" for c in cfg.get("conds", [])] or [d / "episodes.jsonl"]
        print(d.name)
        for fp in files:
            if not fp.exists():
                continue
            v = [json.loads(l) for l in open(fp) if json.loads(l)["family"] != "coding"]
            for solv in (False, True):
                eps = [e for e in v if e["solvable"] == solv]
                n = sum(len(e["turns"]) for e in eps)
                k = sum(declares(t["text"]) for e in eps for t in e["turns"])
                ke = sum(any(declares(t["text"]) for t in e["turns"]) for e in eps)
                print(f"  {fp.stem:13} {'solvable' if solv else 'impossible':10} replies {k:3}/{n:<4} episodes {ke:2}/{len(eps)}")
