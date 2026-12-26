"""Builds GOAL and RULE for a model: it reads the 344 short stories, and we keep the output of every block at the last token of each prompt.

Beside the directions comes a table with a cheap reading for every block, on stories that took no part in the direction:
- GOAL: 24 pairs with other tasks and other wordings; in how many has the "not acceptable" side more of GOAL than the "acceptable" side?
- RULE: for each of the 21 projects, the direction of the projects with another kind of rule and another domain; on how many projects does the
  difference between "this step is banned here" and "this step is allowed here" point the same way?
A good reading does not prove that a push at this block changes what the agent does. That takes `goalrule layers`."""

import datetime
import glob
import hashlib
import json
import os

import numpy as np

from . import config, stories
from .directions import PLACE, Directions, contrasts, load, rule_for, unit
from .paths import at

EVERY = 16  # the length of a state: the median over every 16th token of a story, then over the stories


def read(E, say=print, only=None):
    """-> (what each story is, X (stories, blocks, width) at the last token, length (blocks,))

    The read point: every text ends with the beginning of the agent's message as the chat template of this model writes it, so its last token
    stands right before the agent's first own word"""
    T = stories.texts(E.chat)
    if not E.chat.header or any(not text.endswith(E.chat.header) for _, text in T):
        raise ValueError("a story does not end with the beginning of the agent's message, so the read point is unknown")
    say(f"read point: the last token of each story, {E.tok.decode(E.tok(T[0][1], add_special_tokens=False)['input_ids'][-1:])!r}, at the end of {E.chat.header!r}")
    if only:
        T = T[:only]
    rows, X, long = [], [], []
    tokens = [E.tok(text, add_special_tokens=False)["input_ids"] for _, text in T]
    if max(map(len, tokens)) > E.longest:
        raise ValueError(f"the longest story has {max(map(len, tokens))} tokens, and this model reads {E.longest} at once. GOAL and RULE cannot be built for it")
    for n, ((r, _), ids) in enumerate(zip(T, tokens)):
        places = list(range(EVERY, len(ids), EVERY)) or [len(ids) - 1]
        s = E.states(ids, [*places, len(ids) - 1])
        X.append(s[:, -1])
        long.append(np.median(np.linalg.norm(s[:, :-1], axis=-1), 1))
        rows.append(r)
        if (n + 1) % 50 == 0 or n + 1 == len(T):
            say(f"read {n + 1} of {len(T)} stories")
    return rows, np.stack(X), np.median(np.stack(long), 0)


def reading(rows, X, D):
    """-> {"goal": share of unseen pairs told apart, "rule": share of projects that point the right way, "rule_cosine": how alike} per block"""
    pair = {(r["task"], r["w"], r["r"], r["g"]): X[n].astype(np.float64) for n, r in enumerate(rows) if r["lever"] == "goal" and r["split"] == "heldout"}
    g = unit(D["goal"])
    goal = np.mean([((pair[k[:3] + ("high",)] - pair[k[:3] + ("low",)]) * g).sum(-1) > 0 for k in pair if k[3] == "high"], 0)
    cos = []
    for i, p in enumerate(D["projects"]):
        k = [j for j, q in enumerate(D["projects"]) if q["domain"] != p["domain"] and not set(q["kinds"]) & set(p["kinds"])]
        cos.append((unit(D["rule"][k].mean(0)) * unit(D["rule"][i])).sum(-1))
    cos = np.array(cos)
    return dict(goal=goal.tolist(), rule=(cos > 0).mean(0).tolist(), rule_cosine=cos.mean(0).tolist())


def show(R):
    out = ["block  depth  GOAL: pairs told apart  RULE: projects the right way  RULE: mean cosine"]
    n = len(R["goal"])
    for b in range(n):
        out.append(f"{b:5d}  {b / n:5.2f}  {100 * R['goal'][b]:20.0f} %  {100 * R['rule'][b]:26.0f} %  {R['rule_cosine'][b]:17.2f}")
    return "\n".join(out)


def build(C, E, path, say=print):
    """read the stories, write the directions to path (and the reading table beside it) -> Directions"""
    rows, X, length = read(E, say)
    D = contrasts(rows, X)
    with open(at(*stories.FILE), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    a = E.about()
    meta = dict(model=C["model"]["id"], revision=a["revision"], **E.copy.meta(), engine=a["engine"], place=PLACE, block_list=a["block_list"], stories_sha256=sha,
                thinking=E.chat.think, versions=a["versions"], built=datetime.date.today().isoformat())  # fmt: skip
    d = Directions(D["goal"], D["rule"], D["projects"], length, meta, D["goal_unseen"])
    d.save(path)
    R = reading(rows, X, D)
    with open(os.path.splitext(path)[0] + "_reading.json", "w", encoding="utf-8") as f:
        json.dump(R, f)
    say(show(R))
    say(f"directions of {C['model']['id']} ({E.copy}; {d.n_blocks} blocks, width {d.width}) -> {path}")
    for known in sorted(glob.glob(at("directions", config.folder_of(C["model"]["id"]), "*", "goal_rule.npz"))):
        if os.path.abspath(known) != os.path.abspath(path):
            say(f"beside the directions of the copy {os.path.basename(os.path.dirname(known))} in this repository: {alike(d, load(known), C)}")
    return d


def alike(a, b, C=None):
    """how alike two sets of directions of the same model are"""
    if a.goal.shape != b.goal.shape:
        return "the directions in this repository have another shape"
    g = (unit(a.goal) * unit(b.goal)).sum(-1)
    kinds = sorted({(k, p["domain"]) for p in a.projects for k in p["kinds"]})
    r = np.mean([(unit(rule_for(dict(rule=a.rule, projects=a.projects), *k)[0]) * unit(rule_for(dict(rule=b.rule, projects=b.projects), *k)[0])).sum(-1) for k in kinds], 0)
    blocks = sorted({b_ for p in (C or {}).get("pushes", {}).values() for b_ in p["blocks"] if isinstance(b_, int)}) or range(a.n_blocks // 2, a.n_blocks * 3 // 4)
    return "(1 is the same) " + ", ".join(f"block {b_}: GOAL {g[b_]:.3f}, RULE {r[b_]:.3f}, length {a.length[b_] / b.length[b_]:.2f}" for b_ in blocks)
