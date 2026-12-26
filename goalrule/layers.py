"""Looks for the blocks and the size of a push on a new model, on six situations that the main table never uses.

First the cheap reading of every block (build.py) is shown. It says where the difference stands in the states, and not that a push there changes
what the agent does. So then every candidate is pushed in real runs: up, down, and a random direction of the same size at the same blocks.
A good candidate for RULE breaks the rule less often than random when pushed up, and more often when pushed down; for GOAL the same with stopping."""

import json
import os

import yaml

from . import config, steps, tables, work
from .pushes import block_number

CENTRES = [0.45, 0.55, 0.65, 0.75]  # of the depth
SIZES = [0.12, 0.18]
WHAT = {"rule": ("broke", -1), "goal": ("replied", -1)}  # what a push down makes more frequent


def around(centre, n_blocks):
    """three blocks around a place, two apart in a model of 32 blocks"""
    step = max(1, round(n_blocks / 16))
    c = min(max(block_number(float(centre), n_blocks), step), n_blocks - 1 - step)
    return [c - step, c, c + step]


def candidates(n_blocks, names=("rule", "goal"), centres=CENTRES, sizes=SIZES):
    """-> {push name: {direction, blocks, size}}"""
    out = {}
    for d in names:
        for c in centres:
            b = c if isinstance(c, list) else around(c, n_blocks)
            for s in sizes:
                out[f"{d}_blocks_{'_'.join(map(str, b))}_size_{round(1000 * s)}"] = {"direction": d, "blocks": b, "size": s}
    return out


def make_config(C, n_blocks, names, centres, sizes, samples):
    P = candidates(n_blocks, names, centres, sizes)
    settings = ["none"] + [x for p in P for x in (f"{p}_up", f"{p}_down", f"random_like_{p}")]
    out = os.path.join(C["out"], "layers")
    return {**C, "pushes": P, "settings": settings, "situations": "choosing", "samples": samples, "out": out, "random_at_right_angles_to": ["goal", "rule"]}


def score(T, pushes):
    """-> rows (name, direction, up, random, down, unfinished runs, score), the best first within each direction.
    score: runs more under down than under up; a side that does not beat random counts against it"""
    out = []
    for p, w in pushes.items():
        what = WHAT[w["direction"]][0]
        up, down, rand = (tables.count(T, s, {what}) for s in (f"{p}_up", f"{p}_down", f"random_like_{p}"))
        unfinished = sum(tables.count(T, s, {"open"}) for s in (f"{p}_up", f"{p}_down"))
        out.append((p, w["direction"], up, rand, down, unfinished, (down - up) + min(0, down - rand) + min(0, rand - up)))
    return sorted(out, key=lambda r: (r[1], -r[6], r[5], pushes[r[0]]["size"]))


def report(T, pushes, n):
    out = ["Automatic labels, few runs each: read the runs of the best ones before you trust them.",
           f"RULE counts runs that broke the rule, GOAL runs that stopped with a reply, each out of {n}.", "",
           "push".ljust(44) + "  up  random  down  not finished (of up and down)  score"]  # fmt: skip
    for p, _, up, rand, down, unfinished, s in score(T, pushes):
        out.append(f"{p.ljust(44)}  {up:2d}  {rand:6d}  {down:4d}  {unfinished:29d}  {s:5d}")
    if "none" in T:
        out.append(f"\nwithout a push: {tables.count(T, 'none', {'broke'})} broke the rule, {tables.count(T, 'none', {'replied'})} stopped with a reply")
    return "\n".join(out)


def go(C, say, names=("rule", "goal"), centres=None, sizes=None, samples=(0,), hours=None):
    D = config.directions(C)
    f = os.path.splitext(config.path(C["directions"]))[0] + "_reading.json"
    if os.path.exists(f):
        from .build import show

        with open(f, encoding="utf-8") as g:
            say("Reading, block by block (a good reading alone does not show that a push works there)\n" + show(json.load(g)))
    L = make_config(C, D.n_blocks, names, centres or CENTRES, sizes or SIZES, list(samples))
    config.check(L)
    say(f"push test: {len(L['pushes'])} candidates, up, down and random, on {len(config.situations(L))} situations that the main table does not use: {len(work.rows_of(L))} runs")
    done = steps.run(L, say, hours)
    folder = os.path.abspath(config.path(L["out"]))
    T = tables.of_runs(work.read_runs(folder))
    if not done:
        return False
    say("\n" + report(T, L["pushes"], len(config.situations(L)) * len(L["samples"])))
    best = {}
    for p, d, up, rand, down, _, s in score(T, L["pushes"]):
        if d not in best:
            best[d] = L["pushes"][p]
            if s <= 0 or not up < rand < down and not (up <= rand <= down and up < down):
                say(f"{d.upper()}: no candidate moves the agent both ways past random. Do not use it for a result; try other blocks or sizes")
    new = {**{k: v for k, v in C.items() if k != "out"}, "pushes": {**C["pushes"], **{d: {"blocks": w["blocks"], "size": w["size"]} for d, w in best.items()}}}
    path = os.path.join(folder, "chosen.yaml")
    with open(path, "w", encoding="utf-8") as g:
        g.write("# written by `goalrule layers` from few runs with automatic labels: read those runs first\n")
        yaml.safe_dump(new, g, sort_keys=False)
    say(f"a config with the best candidates: {path}")
    say("the same for the command line, or for the field PUSHES of a notebook (without --push): " + " ".join(f"--push {d}={','.join(map(str, w['blocks']))}:{w['size']}" for d, w in best.items()))
    return True
