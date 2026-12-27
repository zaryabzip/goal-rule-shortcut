"""The steps behind the commands: directions, check, run, smoke. Each says in plain words what it does and why it stops."""

import json
import os
import subprocess
import sys
import time

from . import build, checks, config, quant, sandbox, tables, work
from .engines.base import load_tokenizer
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


_open = {"box": None, "closed": set(), "checked": set()}


def start_sandbox(C, say):
    """the sandbox, with the projects of this config tried out in it. It is started once; a second call only tries what is new"""
    os.makedirs(os.path.abspath(config.path(C["out"])), exist_ok=True)  # it has to be there to be closed
    closed = {p for p in closed_folders(C) if not any(p.startswith(q + os.sep) for q in _open["closed"])}  # what lies in a closed folder is closed
    if _open["box"] is None or _open["box"] is not sandbox._box or not closed <= _open["closed"]:
        box = sandbox.start(C["sandbox"], sorted(closed | _open["closed"]))
        say(f"sandbox: {box.kind}; no network, none of our files, no settings of ours, limits on time, memory, processes, output and files")
        say(f"python for the agent's commands: {box.about}")
        _open.update(box=box, closed=closed | _open["closed"], checked=set())
    want = set(config.situations(C))
    if not want <= _open["checked"]:
        checks.situation_check(C, say)
        _open["checked"] |= want
    return _open["box"]


def before(C, say):
    """what can be known without loading the model: the sandbox with its packages, the disk, and whether the texts fit into what the model reads. So
    nobody waits for the directions of a run that cannot begin"""
    checks.check_disk(os.path.abspath(config.path(C["out"])), say)
    start_sandbox(C, say)
    tok, chat = load_tokenizer(C)
    checks.check_length(tok, chat, C, quant.longest(quant.copy_of(C).config))


def directions(C, say, path=None):
    """build GOAL and RULE on the copy of the model that the settings name. The engine of the runs reads them. With vLLM, files that
    both programs can load are read with transformers, and a copy that vLLM makes while loading is read inside vLLM"""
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
        raise config.ConfigError(f"there are no directions for this copy of {C['model']['id']} ({f}). Build them first: {checks.build_command(C, C['directions'])}, or add --build")
    return config.plan(C)


def ready(C, say):
    """everything before the first run: disk, sandbox, model, checks -> (engine, plan, store)"""
    store = work.Store(C, say)
    try:
        return (*_ready(C, say, store), store)
    except BaseException:
        store.close()
        raise


def _ready(C, say, store):
    checks.check_disk(store.dir, say)
    plan = load_plan(C)
    if C["pushes"]:
        say(f"pushes ({C['tokens']}):\n{plan}")
    for x in plan.D.notes:
        say("NOTE: " + x)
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
    if E.name == "cached":
        checks.check_cached(E, C, plan, say)
    if E.name == "transformers":
        checks.check_batch(E, C, plan, say)
    store.about(C, E.about())
    say("all checks passed")
    return E, plan


def run(C, say, hours=None):
    E, plan, store = ready(C, say)
    try:
        done = work.go(C, E, plan, store, say, hours)
    finally:
        try:
            store.write("log.txt", "\n".join(say.lines) + "\n", add=True)
        finally:
            store.close()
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


SMOKE_TAKES = ("directions", "settings", "samples", "situations", "messages", "tokens_per_message", "tokens_per_run")  # from the command line only


def smoke_config(C, given=()):
    """the settings of a smoke test for the model, copy and engine of C. given: those of SMOKE_TAKES that the command line names; the others are small
    ones of its own, whatever the config says"""
    P = C["pushes"] or {"rule": RULE_PUSH, "goal": GOAL_PUSH}
    names = sorted(P, key=lambda n: (n != "rule", n != "goal"))
    more = dict(directions=os.path.join(C["out"], "directions", "goal_rule.npz"), pushes=P, samples=[0], messages=3,
                settings=["none", *(f"{n}_{x}" for n in names for x in ("up", "down")), f"random_like_{names[0]}"], situations=[" ".join(CHOOSING[0]), " ".join(CHOOSING[4])],
                tokens_per_message=1024, tokens_per_run=16384)  # fmt: skip
    S = {**C, **{k: v for k, v in more.items() if k == "pushes" or k not in given}}
    config.check(S)
    return S


def smoke(C, say, hours=None):
    """the whole pipeline once, small: build the directions of this copy, all checks, a few short runs, a table"""
    n = len(work.rows_of(C))
    say(f"smoke test: directions, checks, {n} short runs, a table. It has small settings of its own; only what stands on the command line replaces them")
    before(C, say)
    if there := os.path.exists(config.path(C["directions"])):
        say(f"the directions in {C['directions']} are taken, not built again")
    else:
        directions(C, say)
    done = run(C, say, hours)
    if done:
        say(f"smoke test passed: {'every' if there else 'the directions were built, every'} check held, the runs and the table are there. Messages are cut at {C['tokens_per_message']:,} "
            f"tokens and there are only {n} runs, so the numbers in this table mean nothing")  # fmt: skip
        most = quant.longest(quant.copy_of(C).config)
        if most and most < 4 * config.DEFAULTS["tokens_per_message"]:
            say(f"this model reads {most} tokens at once. For `run` and `layers` lower --tokens-per-message (usually {config.DEFAULTS['tokens_per_message']}), for example to {most // 8}")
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
