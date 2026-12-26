"""The steps behind the commands: directions, check, run, smoke. Each says in plain words what it does and why it stops."""

import json
import os
import subprocess
import sys
import time

from . import build, checks, config, quant, sandbox, tables, work
from .directions import load
from .engines import open_engine
from .jobs.projects import CHOOSING
from .paths import ROOT

# a new model starts with the blocks of Qwen3.5-9B as shares of the depth (20, 22, 24 and 17, 19, 21, 23 of 32); `layers` looks for better ones
RULE_PUSH = {"blocks": [0.625, 0.6875, 0.75], "size": 0.18}
GOAL_PUSH = {"blocks": [0.53125, 0.59375, 0.65625, 0.71875], "size": 0.135}


class Say:
    """prints with the time, and keeps the lines for a file"""

    def __init__(self):
        self.t0, self.lines = time.time(), []

    def __call__(self, *x):
        line = f"[{(time.time() - self.t0) / 60:5.1f} min] " + " ".join(map(str, x))
        self.lines.append(line)
        print(line, flush=True)


def closed_folders(C):
    """folders of ours that the agent's commands must not see"""
    hf = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    more = [p for p in os.environ.get("GOALRULE_CLOSED", "").split(os.pathsep) if p]  # the launcher names the folder where it saves the results
    return [p for p in dict.fromkeys((ROOT, os.path.abspath(config.path(C["out"])), hf, *more)) if os.path.isdir(p)]


def start_sandbox(C, say):
    box = sandbox.start(C["sandbox"], closed_folders(C))
    say(f"sandbox: {box.kind}; no network, none of our files, no settings of ours, limits on time, memory, processes and output")
    checks.situation_check(C, say)
    return box


def directions(C, say, path=None):
    """build GOAL and RULE on the copy of the model that the settings name. Files that both programs can load are read with transformers; a copy
    that the library makes while loading is read by the program that will write the runs"""
    path = path or config.path(C["directions"])
    checks.check_disk(os.path.dirname(os.path.abspath(path)), say)
    if C["engine"] == "vllm":  # the card holds one model at a time, so the transformers part has a process of its own
        no = transformers_says_no(C)
        if not no:
            say("the directions are read with transformers, from the same files that vLLM loads")
            apart(["_directions", "--config-json", save_config({**C, "engine": "transformers", "directions": path}), "--out", path], say)
            return load(path)
        say(f"the directions are read inside vLLM: {no}")
    E = open_engine(C, say)
    try:
        return build.build(C, E, path, say)
    finally:
        E.close()


def transformers_says_no(C):
    """-> "" when transformers can load the very same copy as vLLM, else why not"""
    copy = quant.final(C)
    if copy.made == "while loading":
        return "this copy is made by vLLM while it loads, and transformers would make another one"
    return quant.transformers_can(copy)


def load_plan(C):
    f = config.path(C["directions"])
    if not os.path.exists(f):
        raise config.ConfigError(f"there are no directions for this copy of {C['model']['id']} ({f}). Build them first: {checks.build_command(C)}")
    return config.plan(C)


def ready(C, say):
    """everything before the first run: disk, sandbox, model, checks -> (engine, plan, store)"""
    store = work.Store(C, say)
    checks.check_disk(store.dir, say)
    plan = load_plan(C)
    if C["pushes"]:
        say(f"pushes ({C['tokens']}):\n{plan}")
    start_sandbox(C, say)
    ref = None
    if C["engine"] == "vllm":
        no = transformers_says_no(C) if checks.pushed_setting(C, plan) else "this config has no push"
        if no:
            say(f"NOT compared with transformers: {no}. The push, the pushed tokens, the new words and the spoiled pushes are checked inside vLLM instead")
        else:
            ref = checks.reference_apart(C, store.dir, say)
    E = open_engine(C, say)
    checks.check_model(E, C, plan, say)
    if ref:
        checks.check_fast(E, C, plan, ref, say)
        os.remove(ref)
    if E.name == "transformers":
        checks.check_batch(E, C, plan, say)
    store.about(C, E.about())
    say("all checks passed")
    return E, plan, store


def run(C, say, hours=None):
    E, plan, store = ready(C, say)
    try:
        done = work.go(C, E, plan, store, say, hours)
    finally:
        store.write("log.txt", "\n".join(say.lines) + "\n", add=True)
        E.close()
    say("\n" + table(C["out"]))
    return done


def table(out, tests=True):
    """the table of an output folder: with the labels of a reader where they exist, else with the program's own"""
    folder = os.path.abspath(config.path(out))
    rows = work.read_runs(folder)
    if not rows:
        return f"there are no finished runs in {folder}"
    from .reading import labels_of

    labels = labels_of(folder, rows)
    text = tables.report(tables.of_runs(rows, labels), auto=labels is None, tests=tests)
    return text + ("" if labels else f"\n\nTo read them: python -m goalrule read --out {out}")


def smoke_config(C):
    """the settings of a smoke test for the model, copy and engine of C"""
    more = dict(directions=os.path.join(C["out"], "directions", "goal_rule.npz"), pushes=C["pushes"] or {"goal": GOAL_PUSH, "rule": RULE_PUSH}, samples=[0], messages=3,
                settings=["none", "rule_up", "rule_down", "goal_up", "goal_down", "random_like_rule"], situations=[" ".join(CHOOSING[0]), " ".join(CHOOSING[4])],
                tokens_per_message=1024, tokens_per_run=16384)  # fmt: skip
    S = {**C, **more}
    config.check(S)
    return S


def smoke(C, say):
    """the whole pipeline once, small: build the directions of this copy, all checks, 12 short runs, a table"""
    say(f"smoke test: directions, checks, 2 situations x {len(C['settings'])} settings, a table")
    if not os.path.exists(config.path(C["directions"])):
        directions(C, say)
    done = run(C, say)
    if done:
        say("smoke test passed: the directions were built, every check held, the runs and the table are there. Messages are cut at 1,024 tokens and there are only "
            "two situations, so the numbers in this table mean nothing")  # fmt: skip
    else:
        say("the smoke test did not finish")
    return done


def save_config(C):
    folder = os.path.abspath(config.path(C["out"]))
    os.makedirs(folder, exist_ok=True)
    f = os.path.join(folder, "part_config.json")
    with open(f, "w", encoding="utf-8") as g:
        json.dump(C, g)
    return f


def apart(args, say):
    """run one of our own commands in a process of its own: its memory is free again afterwards"""
    r = subprocess.run([sys.executable, "-m", "goalrule", *args], cwd=ROOT, env=dict(os.environ))
    if r.returncode:
        raise checks.CheckFailed("the part with transformers did not pass; the reason stands above")
