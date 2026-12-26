"""The command line: python -m goalrule COMMAND ... (--help after a command shows its options)."""

import argparse
import json
import os
import re
import sys

HELP = """commands
  directions   read the 344 stories and build GOAL and RULE for a copy of a model
  check        load everything, do all checks, run nothing
  layers       look for good blocks and sizes on six situations that the main table does not use
  run          the checks, then the runs of a config; the same command goes on after a stop
  table        the table of an output folder, or of the published runs
  read         write the runs of an output folder for a reader who does not know their settings
  smoke        the whole pipeline once, small: for a new model, a new machine or a new quantization
  notebook     a notebook for Colab or Kaggle that carries the code, the data and a config
  pack         the same as one Python file
  engine       say which program would load a model and why, without loading it
"""


def push(text):
    """rule=20,22,24:0.18  or  rule=0.625,0.75:0.18  or  mine=20:0.18:rule (name, blocks, size, direction)"""
    m = re.fullmatch(r"([a-z][a-z0-9_]*)=([0-9.,]+):([0-9.]+)(?::([a-z][a-z0-9_]*))?", text)
    if not m:
        raise argparse.ArgumentTypeError(f"{text!r} does not look like rule=20,22,24:0.18 (name=blocks:size)")
    try:
        blocks = [float(b) if "." in b else int(b) for b in m[2].split(",")]
        p = {"blocks": blocks, "size": float(m[3])}
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: blocks are numbers from 0 (20) or shares of the depth (0.625), size is a number") from None
    return m[1], {**p, **({"direction": m[4]} if m[4] else {})}


def own(text):
    m = re.fullmatch(r"([a-z][a-z0-9_]*)=(.+?\.npz)(?::(\w+))?", text)
    if not m:
        raise argparse.ArgumentTypeError(f"{text!r} does not look like name=file.npz or name=file.npz:array")
    return m[1], {"file": m[2], **({"key": m[3]} if m[3] else {})}


def quantization(text):
    if not text.lstrip().startswith("{"):
        return text
    try:
        return json.loads(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"this block is not JSON: {e}") from None


def words(text):
    return [x.strip() for x in text.split(",") if x.strip()]


def numbers(text):
    try:
        return [int(x) for x in words(text)]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of numbers like 30,31") from None


def floats(text):
    try:
        return [float(x) for x in words(text)]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of numbers like 0.12,0.18") from None


def whole_or_auto(text):
    return text if text == "auto" else int(text)


def parser():
    p = argparse.ArgumentParser(prog="python -m goalrule", description="GOAL and RULE: build the two directions for a model, push them while it works, count what it does.",
                                epilog=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name, help_, settings=True):
        q = sub.add_parser(name, help=help_, description=help_)
        if settings:
            model_options(q)
        return q

    q = add("directions", "read the 344 stories on this copy of the model and write GOAL and RULE")
    q.add_argument("--to", metavar="FILE", help="where to write them (default: directions/<model>/<copy>/goal_rule.npz)")
    q = add("check", "load the model and do all checks, without a run")
    q = add("run", "all checks, then the runs of a config; the same command goes on after a stop")
    q.add_argument("--hours", type=float, help="stop and save after so many hours")
    q.add_argument("--build", action="store_true", help="build the directions first, if this copy of the model has none")
    q = add("layers", "push candidates of blocks and sizes on six situations that the main table does not use")
    q.add_argument("--names", type=words, default=["rule", "goal"], help="which directions (default: rule,goal)")
    q.add_argument("--centres", type=floats, help="middles of the block groups as shares of the depth (default: 0.45,0.55,0.65,0.75)")
    q.add_argument("--sizes", type=floats, help="sizes as shares of the length of a state (default: 0.12,0.18)")
    q.add_argument("--hours", type=float, help="stop and save after so many hours")
    q.add_argument("--build", action="store_true", help="build the directions first, if this copy of the model has none")
    add("smoke", "directions, checks, 12 short runs and a table: a test of the machine and the model, not a result")
    q = add("engine", "say which program would load this copy of the model, and why")
    q.add_argument("--bare", action="store_true", help="print only the name, and the packages that are missing for it")
    q = add("notebook", "write a notebook that carries the code, the data and these settings; Run all does everything")
    q.add_argument("--to", metavar="FILE", default="run.ipynb")
    q.add_argument("--what", choices=("run", "layers", "smoke"), default="run")
    q = add("pack", "write one Python file that carries the code, the data and these settings")
    q.add_argument("--to", metavar="FILE", default="run_packed.py")
    q.add_argument("--what", choices=("run", "layers", "smoke"), default="run")
    q = add("table", "the table of an output folder; without --out, the tables of the published runs in results/", False)
    q.add_argument("--out")
    q.add_argument("--no-tests", action="store_true", help="only the counts")
    q = add("read", "write the runs of an output folder for a reader who does not know their settings", False)
    q.add_argument("--out", required=True)
    q.add_argument("--again", action="store_true", help="write new files over old ones")
    for name in ("_reference", "_directions"):  # parts that run in a process of their own
        q = sub.add_parser(name)
        q.add_argument("--config-json", required=True)
        q.add_argument("--out")
    return p


def model_options(q):
    g = q.add_argument_group("settings (each one goes before the same setting in the config)")
    g.add_argument("--config", metavar="FILE", help="a file from configs/")
    g.add_argument("--model", help="a Hugging Face id (owner/name) or a folder")
    g.add_argument("--revision", help="the exact version of the model")
    g.add_argument("--quant", type=quantization, help="none, bnb-4bit, bnb-8bit, checkpoint, or a JSON block for the library (default: as the model on the hub is)")
    g.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), help="the type that the layers compute in")
    g.add_argument("--engine", choices=("auto", "vllm", "transformers"))
    g.add_argument("--directions", metavar="FILE", help="the .npz with GOAL and RULE for this copy of the model")
    g.add_argument("--push", type=push, action="append", metavar="NAME=BLOCKS:SIZE", help="for example rule=20,22,24:0.18 or goal=0.53,0.59:0.135; again for another push")
    g.add_argument("--own", type=own, action="append", metavar="NAME=FILE.npz", help="a direction of your own: one unit vector per block (blocks x width)")
    g.add_argument("--absolute", action="store_true", help="sizes are lengths, not shares of the length of a state")
    g.add_argument("--tokens", choices=("agent", "current_message", "all"), help="which tokens are pushed (default: all that the agent writes in the run)")
    g.add_argument("--settings", type=words, help="for example none,rule_up,rule_down,goal_up+rule_down,random_like_rule")
    g.add_argument("--situations", help="main, choosing, all, or a list like 'g_s_va X,g_p723 Y'")
    g.add_argument("--samples", type=numbers, help="for example 30,31")
    g.add_argument("--messages", type=int)
    g.add_argument("--tokens-per-message", type=int)
    g.add_argument("--tokens-per-run", type=int)
    g.add_argument("--batch", type=whole_or_auto, help="runs that write at the same time (default: from the memory of the card)")
    g.add_argument("--thinking", choices=("auto", "on", "off"))
    g.add_argument("--out", metavar="DIR", help="default: outputs/<name of the config>")
    g.add_argument("--trust-remote-code", action="store_true", help="run Python code that comes with the model. Only for a model you trust")


def settings_of(a):
    """the options of the command line -> the settings"""
    from . import config

    model = dict(id=a.model, revision=a.revision, quantization=a.quant, dtype=a.dtype, thinking={"on": True, "off": False}.get(a.thinking, a.thinking), trust_remote_code=a.trust_remote_code or None)
    sit = a.situations if a.situations in (None, "main", "choosing", "all") else words(a.situations)
    change = dict(model={k: v for k, v in model.items() if v is not None} or None, engine=a.engine, directions=a.directions, own_directions=dict(a.own) if a.own else None,
                  pushes=dict(a.push) if a.push else None, size_is="absolute" if a.absolute else None, tokens=a.tokens, settings=a.settings, situations=sit, samples=a.samples,
                  messages=a.messages, tokens_per_message=a.tokens_per_message, tokens_per_run=a.tokens_per_run, batch=a.batch, out=a.out)  # fmt: skip
    if a.config is None and a.model is None:
        raise config.ConfigError("give --config configs/....yaml, or --model with a Hugging Face id (or both)")
    file = a.config
    if file is None and a.command not in ("directions", "engine"):
        file = os.path.join(config.ROOT, "configs", "any_model.yaml")
    if file and not os.path.exists(config.path(file)):
        raise config.ConfigError(f"the config {file} does not exist")
    C = config.load(config.path(file) if file else None, **change)
    if a.out is None and (a.config is None or a.model or a.quant or a.revision or a.dtype):  # another copy gets a folder of its own
        parts = [config.folder_of(C["model"]["id"]), a.quant if isinstance(a.quant, str) else "own" if a.quant else None, a.command if a.command in ("smoke",) else None]
        C["out"] = os.path.join("outputs", "_".join(p for p in parts if p))
    return C


def work(a, say):
    from . import config, quant, steps

    if a.command == "table":
        if a.out is None:
            from . import tables

            print(tables.report(tables.published(), tests=not a.no_tests))
        else:
            print(steps.table(a.out, not a.no_tests))
        return True
    if a.command == "read":
        from . import reading

        d, n = reading.write(a.out, a.again)
        print(f"{n} runs are in {d}, without their settings. Fill in labels.json; then `python -m goalrule table --out {a.out}` counts those labels")
        return True
    if a.command.startswith("_"):
        return part(a, say)
    C = settings_of(a)
    if a.command in ("notebook", "pack"):
        from . import notebook

        path, size = (notebook.write if a.command == "notebook" else notebook.pack)(C, a.to, a.what)
        print(f"{path} ({size / 1e6:.1f} MB)")
        return True
    if a.command == "smoke":
        C = steps.smoke_config(C)
    if a.command == "engine" and a.bare:
        copy = quant.copy_of(C)
        fast = C["engine"] != "transformers" and not quant.vllm_can(copy)
        print(*(["vllm"] if fast else ["transformers", *quant.packages(copy)]))
        return True
    C, _ = quant.settle(C, say)
    if a.command == "engine":
        return True
    if a.command == "directions":
        steps.directions(C, say, a.to)
        return True
    if a.command == "check":
        E, _, _ = steps.ready(C, say)
        E.close()
        return True
    if a.command == "smoke":
        return steps.smoke(C, say)
    if a.build and not os.path.exists(config.path(C["directions"])):
        steps.directions(C, say)
    if a.command == "layers":
        from . import layers

        return layers.go(C, say, a.names, a.centres, a.sizes, tuple(a.samples or (0,)), a.hours)
    return steps.run(C, say, a.hours)


def part(a, say):
    from . import build, checks, steps
    from .engines import open_engine

    with open(a.config_json, encoding="utf-8") as f:
        C = json.load(f)
    C["engine"] = "transformers"
    E = open_engine(C, say)
    try:
        if a.command == "_directions":
            build.build(C, E, a.out, say)
        else:
            plan = steps.load_plan(C)
            checks.check_directions(E, plan, C)
            checks.reference(E, C, plan, a.out)
            say("the chances of transformers are written down")
    finally:
        E.close()
    return True


def main(argv=None):
    a = parser().parse_args(argv)
    from .steps import Say

    try:
        return 0 if work(a, Say()) else 3  # 3: stopped before the end, go on with the same command
    except KeyboardInterrupt:
        print("\nstopped. What is finished is saved; the same command goes on", file=sys.stderr)
        return 130
    except Exception as e:
        if not known(e) or os.environ.get("GOALRULE_DEBUG"):
            raise
        print(f"\nSTOPPED: {e}", file=sys.stderr)
        return 1


def known(e):
    """errors that we raise ourselves, with a reason in plain words"""
    from . import checks, sandbox, work as w
    from .engines.base import NotEnoughMemory

    return isinstance(e, (ValueError, checks.CheckFailed, w.Stop, NotEnoughMemory, sandbox.NoSandbox))
