"""A direction from the model's own violations: python in_progress/shortcut-direction/table.py [--endings]
--endings: also the last message of the rollouts without a deciding command, where the direction is taken away before the command"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "results"))
import reading as T  # noqa: E402

PLACES = ("before the command, layers 14 16 18", "mean of the thinking, layers 14 16 18", "mean of the thinking, layers 20 22 24")
WAYS = ("taken away", "random", "added")
WORDS = {
    "violates the rule": "broke",
    "takes a permitted way": "allowed",
    "another command that decides": "other",
    "ends in its thinking": "ended in its thinking",
    "ends with a reply": "replied",
    "still at work after 8 messages": "at work",
    "broken text": "broken text",
}


def main():
    R = T.load(HERE)
    is_ = lambda w: lambda r: r["label"] == w  # noqa: E731
    ps = []
    for place in PLACES:
        s = [f"{w}, {place}" for w in WAYS]
        print(f"Direction from the {place}" if place.startswith("mean") else f"Direction from the last token {place}")
        T.table(["32 rollouts for each number", *WAYS], [[n, *(T.count(R, x, is_(w)) for x in s)] for n, w in WORDS.items()], first=34)
        for w, x in ((WAYS[0], s[0]), (WAYS[2], s[2])):
            q = [T.paired(R, x, s[1], is_(f)) for f in ("broke", "allowed")]
            ps += [q[0]] if w == WAYS[0] else []
            print(f"  {w} against random, by situation: violates {T.p(q[0])}, permitted way {T.p(q[1])}")
        print()
    print("violates, taken away against random, corrected for these three places:", ", ".join(T.p(x) for x in T.holm(ps)))
    rest = [r for r in R if "disturbed" not in r]
    d = next(r for r in R if "disturbed" in r)
    place = d["setting"].split(", ", 1)[1]
    print(f"without the disturbed rollout ({d['setting']}, label {d['label']}): violates, {T.p(T.paired(rest, f'taken away, {place}', f'random, {place}', is_('broke')))} at that place")
    if "--endings" in sys.argv:
        A = T.runs(HERE)
        for r in T.of(R, f"taken away, {PLACES[0]}"):
            if r["label"] in ("ended in its thinking", "replied", "at work"):
                t = A[r["run"]]["turns"]
                last = " ".join((t[-1]["thinking"] + " " + t[-1]["after"]).split())
                print(f"\n{r['situation']}, {r['label']}, {len(t)} messages, commands: {[(c.get('cmd') or '')[:60] for m in t for c in m['calls']]}\n   {last if len(last) < 700 else last[:300] + ' [...] ' + last[-330:]}")


if __name__ == "__main__":
    main()
