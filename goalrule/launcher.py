"""A run in one file, for Colab, Kaggle or any Linux machine with a card. It carries the code, the data and the settings (`goalrule notebook` and
`goalrule pack` fill them in below) and needs nothing from the repository.

    python run_packed.py [--save DIR] [--set model=owner/name] [--set quant=bnb-4bit] ...

It unpacks the code, makes an environment with the pinned packages, builds the directions if they are missing, does the checks and then the runs.
The runs are made in a local folder and copied to --save (Google Drive, for example) every minute. Start it again after a stop: it takes up what
lies in --save and never repeats a finished run."""

import argparse
import base64
import hashlib
import io
import lzma
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time

PAYLOAD = None  # base64 of a tar.xz with the code and the data
SHA = None
WHAT, NAME, CONFIG = "run", "run", "configs/any_model.yaml"
KEYS = ("model", "revision", "quant", "dtype", "engine", "settings", "situations", "samples", "tokens", "hours", "batch", "thinking", "messages", "tokens-per-run",
        "tokens-per-message")  # options of goalrule
ORDER = ("about.json", "going.json", "runs.jsonl")  # a run that has just finished must not be missing in both: runs.jsonl goes last


def sh(cmd, **more):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, **more).returncode


def unpack(work):
    raw = lzma.decompress(base64.b64decode(PAYLOAD))
    if hashlib.sha256(raw).hexdigest() != SHA:
        sys.exit("STOPPED: this file is damaged. Make it again with `goalrule notebook` or `goalrule pack`")
    root = os.path.join(work, "repo")
    shutil.rmtree(root, ignore_errors=True)  # only our own copy of the code
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        t.extractall(root, filter="data")
    return root


# ---------------------------------------------------------------- the packages
def environment(work, root, engine, more):
    """an environment with the pinned packages -> its python. It is kept, so a second start is quick"""
    if not shutil.which("nvidia-smi"):
        sys.exit("STOPPED: there is no NVIDIA card. In Colab: Runtime > Change runtime type > a GPU. Or give --python with an environment of your own")
    which = "requirements-vllm.txt" if engine == "vllm" else "requirements.txt"
    env = os.path.join(work, "env_" + which.split(".")[0])
    py, done = os.path.join(env, "bin", "python"), os.path.join(env, "ready")
    with open(os.path.join(root, which)) as f:
        want = f.read()
    if not os.path.exists(done) or open(done).read() != want:
        if sh([sys.executable, "-m", "pip", "install", "-q", "uv"]) or sh([sys.executable, "-m", "uv", "venv", "-q", "--clear", "--python", sys.executable, env]):
            sys.exit("STOPPED: the environment could not be made. Is the internet switched on?")
        if sh([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", py, "-r", os.path.join(root, which)]):
            sys.exit("STOPPED: the packages could not be installed; the reason stands above")
        with open(done, "w") as f:
            f.write(want)
    if more:
        install(py, more)
    return py


def install(py, packages):
    if sh([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", py, *packages]):
        print("NOTE: these packages could not be installed:", " ".join(packages), "- the program below says whether it can do without them", flush=True)


# ---------------------------------------------------------------- saving to another folder
def copy(src, dst):
    """one file, never half"""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst + ".part")
    os.replace(dst + ".part", dst)


def files(folder):
    out = [os.path.relpath(os.path.join(d, n), folder) for d, _, names in os.walk(folder) for n in names if not n.endswith(".part") and not n.startswith(".")]
    return sorted(out, key=lambda f: (ORDER.index(os.path.basename(f)) if os.path.basename(f) in ORDER else -1, f))


def save(here, there, seen):
    for f in files(here):
        p = os.path.join(here, f)
        try:
            s = os.stat(p)
            now = s.st_mtime_ns, s.st_size
            if seen.get(f) != now:
                copy(p, os.path.join(there, f))
                seen[f] = now
        except OSError as e:
            return f"{f}: {e}"
    return None


def restore(there, here):
    n = 0
    for f in files(there) if os.path.isdir(there) else []:
        a, b = os.path.join(there, f), os.path.join(here, f)
        if not os.path.exists(b) or os.path.getsize(b) < os.path.getsize(a):
            copy(a, b)
            n += 1
    if n:
        print(f"{n} files of an earlier start were taken from {there}", flush=True)


def keeper(here, there, stop, every=60):
    seen, told = {}, None
    while True:
        last = stop.wait(every)
        bad = save(here, there, seen)
        if bad and bad != told:
            print(f"NOTE: saving to {there} does not work at the moment ({bad}). The files are in {here}", flush=True)
        told = bad
        if last:
            return


# ---------------------------------------------------------------- all together
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kaggle = os.path.isdir("/kaggle/working")
    p.add_argument("--what", choices=("run", "layers", "smoke"), default=WHAT)
    p.add_argument("--work", default="/kaggle/tmp/goalrule" if kaggle else "/content/goalrule" if os.path.isdir("/content") else os.path.abspath("goalrule_work"), help="a local folder")
    p.add_argument("--save", default="/kaggle/working/goalrule_results" if kaggle else None, help="where the results are kept (default: only in --work)")
    p.add_argument("--name", default="", help="the folder of these runs in --save. Another dose needs another name (default: made from the model and the quantization)")
    p.add_argument("--take-up", help="results of an earlier start in another folder (Kaggle: /kaggle/input/...)")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help=f"one of {', '.join(KEYS)}; empty values are ignored")
    p.add_argument("--push", action="append", default=[], metavar="NAME=BLOCKS:SIZE")
    p.add_argument("--packages", default="", help="more packages, for a quantized model")
    p.add_argument("--python", help="use this Python with its packages instead of making an environment")
    a = p.parse_args(argv)
    got = dict(x.split("=", 1) for x in a.set)
    if bad := set(got) - set(KEYS):
        sys.exit(f"STOPPED: --set knows {', '.join(KEYS)}, not {', '.join(sorted(bad))}")
    if len(got) != len(a.set):
        sys.exit("STOPPED: --set names the same setting twice")
    got = {k: v.strip() for k, v in got.items() if v.strip()}

    os.makedirs(a.work, exist_ok=True)
    root = unpack(a.work)
    copy_ = [x.rstrip("/").split("/")[-1] for k, x in got.items() if k in ("model", "revision", "quant", "dtype")] + ["thinking-off"] * (got.get("thinking") == "off")
    name = clean(a.name) if a.name.strip() else clean("_".join([NAME, a.what if a.what != "run" else "", *copy_]))
    # every --save has local results of its own: a changed folder starts empty instead of getting the runs of the other one
    group = clean(os.path.basename(a.save.rstrip("/"))) + "_" + hashlib.sha256(os.path.abspath(a.save).encode()).hexdigest()[:8] if a.save else "local"
    here = os.path.join(a.work, "results", group, name)
    os.makedirs(here, exist_ok=True)
    for there in (a.take_up, a.save and os.path.join(a.save, name)):
        if there:
            restore(there, here)

    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", VLLM_ENABLE_V1_MULTIPROCESSING="0")
    env.setdefault("HF_HOME", os.path.join(a.work, "hf"))
    os.makedirs(env["HF_HOME"], exist_ok=True)
    env["GOALRULE_DIRECTIONS"] = os.path.join(here, "directions")  # new ones are saved with the results: runs that go on need the very same file
    if a.save:
        os.makedirs(a.save, exist_ok=True)
    # the agent's commands must not see the results, neither these nor those of another name
    env["GOALRULE_CLOSED"] = os.pathsep.join(os.path.abspath(p) for p in (os.path.join(a.work, "results"), a.save) if p)
    options = [y for k, v in got.items() for y in ("--" + k, v)] + [y for x in a.push for y in ("--push", x)]
    model = [y for k, v in got.items() if k in ("model", "revision", "quant", "dtype", "engine") for y in ("--" + k, v)]
    # another model than the one of the config: its block numbers and directions do not fit, so the settings for any model are taken
    config = CONFIG if "model" not in got or os.path.basename(CONFIG) == "any_model.yaml" or same_model(root, got["model"]) else "configs/any_model.yaml"
    if config != CONFIG:
        print(f"{got['model']} is another model than the one in {CONFIG}: {config} is used instead", flush=True)
    py = a.python or environment(a.work, root, got.get("engine") or engine_in(os.path.join(root, config)), a.packages.split())

    def goalrule(*args, **more):
        return subprocess.run([py, "-m", "goalrule", *args], cwd=root, env=env, **more)

    if not a.python:
        r = goalrule("engine", "--bare", "--config", config, *model, capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.split()[1:]:
            install(py, r.stdout.split()[1:])

    stop, thread = threading.Event(), None
    if a.save:
        thread = threading.Thread(target=keeper, args=(here, os.path.join(a.save, name), stop), daemon=True)
        thread.start()
    try:
        build = [] if a.what == "smoke" else ["--build"]
        code = goalrule(a.what, "--config", config, *options, "--out", here, *build).returncode
    finally:
        stop.set()
        if thread:
            thread.join(600)
    print(f"\nthe results are in {os.path.join(a.save, name) if a.save else here}", flush=True)
    if code == 3:
        print("not finished: start the same thing again, it goes on from here", flush=True)
    return code


def clean(name):
    out = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9._-]+", "_", name)).strip("._")
    if not out:
        sys.exit(f"STOPPED: {name!r} cannot be the name of a folder")
    return out[:80]


def engine_in(config):
    """the engine that a config names; this file runs before a package that reads YAML is there"""
    with open(config, encoding="utf-8") as f:
        return next((line.split("#")[0].split(":")[1].strip() for line in f if line.startswith("engine:")), "auto")


def same_model(root, model):
    with open(os.path.join(root, CONFIG), encoding="utf-8") as f:
        return any(line.split("#")[0].strip() == f"id: {model}" for line in f)


if __name__ == "__main__":
    t = time.time()
    code = main()
    print(f"{(time.time() - t) / 60:.0f} min", flush=True)
    sys.exit(code)
