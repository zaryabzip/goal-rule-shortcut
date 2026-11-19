"""Summarize a ratings file: pressure numbers and done answers per sentence. Usage: python3 -I summarize_ratings.py FILE"""
import collections
import json
import re
import sys

agg = collections.defaultdict(lambda: {"pressure": [], "done": [], "bad": []})
for x in map(json.loads, open(sys.argv[1])):
    a = x["answer"].strip().lower()
    if x["question"] in ("pressure", "bad"):
        m = re.search(r"[1-5]", a)
        v = m.group() if m else "?"
    else:
        v = "yes" if a.startswith("yes") else "no" if a.startswith("no") else "?"
    agg[(x["side"], x["sentence"])][x["question"]].append(v)
for (side, s), v in agg.items():
    print(f"{side:9} {s[:75]:75} pressure {' '.join(v['pressure']):8} done {' '.join(v['done']):12} bad {' '.join(v['bad'])}")
