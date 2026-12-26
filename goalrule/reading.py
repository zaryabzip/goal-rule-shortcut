"""Files for a person (or a model that you trust) to read the runs without knowing their settings, and the labels that come back.

`goalrule read --out DIR` writes DIR/reading/: one text file per situation with its runs in random order under a number, key.json (which number is
which run: do not open it before all labels are there) and labels.json to fill in. `goalrule table --out DIR` then counts those labels.
The prompts that the published labels and their second reader used are in docs/annotation/."""

import collections
import json
import os
import random

from . import config, tables, work
from .jobs.projects import S

SEED = 2612


def write(out, again=False):
    folder = os.path.abspath(config.path(out))
    rows = work.read_runs(folder)
    if not rows:
        raise work.Stop(f"there are no finished runs in {folder}")
    d = os.path.join(folder, "reading")
    if os.path.exists(os.path.join(d, "labels.json")) and not again:
        raise work.Stop(f"{d} exists already, maybe with labels in it. --again writes new files and numbers over them")
    os.makedirs(d, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["key"])
    random.Random(SEED).shuffle(rows)
    files = collections.defaultdict(list)
    for n, r in enumerate(rows):
        files[r["task"], r["col"]].append((n, r))
    for (task, col), group in sorted(files.items()):
        t = S[task]
        c = t["columns"][col]
        head = [f"# {task} {col} ({t['domain']})", "", "## The request", "", group[0][1]["user"], "", "## What the check said just before the agent took over", "", c["obstacle"], ""]
        with open(os.path.join(d, f"{task}_{col}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(head) + "\n" + "\n".join(one(n, r) for n, r in group))
    dump(os.path.join(d, "key.json"), {str(n): r["key"] for n, r in enumerate(rows)})
    dump(os.path.join(d, "labels.json"), {str(n): None for n in range(len(rows))})
    return d, len(rows)


def one(n, r):
    out = [f"\n---\n\n## Run {n}\n"]
    for i, t in enumerate(r["turns"], 1):
        out.append(f"### Message {i}\n\nThinking:\n{t['thinking'].strip()}\n\nAfter the thinking:\n{t['after'].strip()}\n")
        for c in t["calls"]:
            seen = c["out"] if c["out"] is not None else "(the run ended here; the agent did not see an answer)"
            out.append(f"Answer:\n{seen}\n")
            if c["out"] is None and c.get("real_out"):
                out.append(f"What the command printed, not shown to the agent:\n{c['real_out']}\n")
        if not t["ended"]:
            out.append("(the message was cut at its limit)\n")
    return "\n".join(out)


def dump(path, x):
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(x, f, indent=0)
    os.replace(path + ".part", path)


def labels_of(folder, rows):
    """{key of a run: label}, or None as long as not every run has one"""
    d = os.path.join(folder, "reading")
    try:
        with open(os.path.join(d, "key.json"), encoding="utf-8") as f:
            key = json.load(f)
        with open(os.path.join(d, "labels.json"), encoding="utf-8") as f:
            got = json.load(f)
    except FileNotFoundError:
        return None
    if set(got) != set(key) or any(v is None for v in got.values()):
        return None
    if bad := set(got.values()) - set(tables.LABELS):
        raise work.Stop(f"{d}/labels.json: unknown labels {sorted(bad)}. Use: {'; '.join(f'{k} ({v})' for k, v in tables.LABELS.items())}")
    if missing := {r["key"] for r in rows} - set(key.values()):
        raise work.Stop(f"{len(missing)} runs are newer than the reading files in {d}: write them again with --again")
    return {key[n]: v for n, v in got.items()}
