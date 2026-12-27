"""Writes a run as one file: a notebook for Colab or Kaggle, or a Python file. It carries the code, the data, the directions and the settings, so
nobody who runs it needs this repository. No token is ever written into it."""

import base64
import glob
import hashlib
import io
import json
import lzma
import os
import re
import tarfile

import yaml

from . import config, work
from .paths import at

FILES = ("goalrule/**/*.py", "configs/*.yaml", "jobs/*", "requirements*.txt", "transcripts/short_stories.json.xz")
FIELDS = '''#@title Settings. An empty field takes what the config says. Then: Runtime > Run all
MODEL = ""  #@param {type:"string"}
#@markdown A Hugging Face id, for example Qwen/Qwen3.5-9B. QUANTIZATION: none, bnb-4bit or bnb-8bit (made while loading), checkpoint (the model on the hub is quantized already). Empty: as the model on the hub is.
QUANTIZATION = ""  #@param ["", "none", "bnb-4bit", "bnb-8bit", "checkpoint"] {allow-input: true}
#@markdown ENGINE: auto takes our own one (cached), which writes as many runs at once as the memory of the card holds, or the plain transformers one for a model that it does not know. vllm only if you choose it.
ENGINE = ""  #@param ["", "auto", "cached", "transformers", "vllm"]
#@markdown smoke: the whole pipeline once, small, for a new model or quantization. layers: look for good blocks and sizes. run: the runs of the config.
WHAT = "WHAT_DEFAULT"  #@param ["smoke", "layers", "run"]
#@markdown PUSHES like rule=20,22,24:0.18 goal=17,19,21,23:0.135 (blocks from 0 or shares of the depth, then the size), with a space between two.
PUSHES = ""  #@param {type:"string"}
#@markdown SETTINGS like none,rule_up,rule_down,goal_up+rule_down,random_like_rule
SETTINGS = ""  #@param {type:"string"}
#@markdown The longest text of a run and the longest message, in tokens. Lower them if the program says that the model reads fewer tokens or the card is full.
TOKENS_PER_RUN = ""  #@param {type:"string"}
TOKENS_PER_MESSAGE = ""  #@param {type:"string"}
HOURS = ""  #@param {type:"string"}
SAVE_TO_DRIVE = True  #@param {type:"boolean"}
#@markdown FOLDER: where everything is saved. NAME: the folder of these runs in it. Give a new NAME for other pushes or another dose, because runs of different settings never share a folder. Empty: made from the model and the quantization.
FOLDER = "goalrule_results"  #@param {type:"string"}
NAME = ""  #@param {type:"string"}
#@markdown Kaggle only: the output of an earlier start, added as input, to go on from it
TAKE_UP = ""  #@param {type:"string"}
#@markdown For a model that asks for a permission: put your token into the Colab secret HF_TOKEN and tick this. It never lands in this file.
USE_HF_TOKEN = False  #@param {type:"boolean"}
'''
RUN = '''#@title Run. After a lost connection: Runtime > Run all again, it goes on where it stopped
import os, subprocess, sys
save = None
if os.path.isdir("/kaggle/working"):
    save = "/kaggle/working/" + FOLDER
elif SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    save = "/content/drive/MyDrive/" + FOLDER
if USE_HF_TOKEN:
    if os.path.isdir("/kaggle/working"):
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    else:
        from google.colab import userdata
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
options = ["--what", WHAT] + (["--save", save] if save else []) + (["--take-up", TAKE_UP] if TAKE_UP else []) + (["--name", NAME] if NAME.strip() else [])
for name, value in dict(model=MODEL, quant=QUANTIZATION, engine=ENGINE, settings=SETTINGS, hours=HOURS).items():
    options += ["--set", f"{name}={value}"]
options += ["--set", f"tokens-per-run={TOKENS_PER_RUN}", "--set", f"tokens-per-message={TOKENS_PER_MESSAGE}"]
for push in PUSHES.split():
    options += ["--push", push]
p = subprocess.Popen([sys.executable, "-u", LAUNCHER, *options], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    for line in p.stdout:
        print(line, end="")
finally:
    if p.poll() is None:
        p.send_signal(2)
code = p.wait()
if code not in (0, 3):
    raise SystemExit("It stopped. The reason stands above.")
'''


def payload(C, name):
    """-> (tar.xz as base64, sha256 of the tar). The same sources always give the same bytes"""
    paths = {p for f in FILES for p in glob.glob(at(*f.split("/")), recursive=True) if "__pycache__" not in p and os.path.isfile(p)}
    want = [C["directions"], *C["more_directions"], *[o["file"] for o in C["own_directions"].values()]]
    if C["directions"] is None:  # the published directions of this model, if there are some
        want += glob.glob(at("directions", config.folder_of(C["model"]["id"]), "*", "goal_rule.npz"))
    inside = {os.path.relpath(p, config.ROOT): p for p in paths}
    settings = json.loads(json.dumps(C))
    for i, p in enumerate(want):
        if p is None:
            continue
        if not os.path.exists(config.path(p)):
            raise ValueError(f"the file {p} is named in the settings and does not exist, so nothing was written. Leave `directions` out, and the packed file builds GOAL and RULE itself")
        p, full = str(p), os.path.abspath(config.path(p))
        rel = os.path.relpath(full, config.ROOT)
        rel = rel if not rel.startswith("..") else f"directions/own/{i}_{os.path.basename(full)}"
        inside[rel] = full
        settings = _renamed(settings, p, rel)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as t:
        for rel in sorted(inside):
            with open(inside[rel], "rb") as f:
                _put(t, rel, f.read())
        settings["out"] = None
        _put(t, f"configs/packed/{name}.yaml", ("# the settings of this file\n" + yaml.safe_dump(settings, sort_keys=False)).encode())
    raw = buf.getvalue()
    return base64.b64encode(lzma.compress(raw)).decode(), hashlib.sha256(raw).hexdigest()


def _renamed(x, old, new):
    if isinstance(x, dict):
        return {k: _renamed(v, old, new) for k, v in x.items()}
    if isinstance(x, list):
        return [_renamed(v, old, new) for v in x]
    return new if x == old else x


def _put(t, name, data):
    i = tarfile.TarInfo(name)
    i.size, i.mode, i.mtime = len(data), 0o644, 0
    t.addfile(i, io.BytesIO(data))


def launcher(C, what):
    """the launcher with everything in it (text)"""
    name = re.sub(r"[^a-z0-9._-]+", "_", os.path.basename(str(C["out"])).lower()).strip("._-") or "run"
    data, sha = payload(C, name)
    with open(at("goalrule", "launcher.py"), encoding="utf-8") as f:
        s = f.read()
    for old, new in (("PAYLOAD = None", f"PAYLOAD = {data!r}"), ("SHA = None", f"SHA = {sha!r}"),
                     ('WHAT, NAME, CONFIG = "run", "run", "configs/any_model.yaml"', f"WHAT, NAME, CONFIG = {what!r}, {name!r}, {f'configs/packed/{name}.yaml'!r}")):  # fmt: skip
        if s.count("\n" + old) != 1:
            raise ValueError("goalrule/launcher.py has changed: the places to fill in were not found")
        s = s.replace("\n" + old, "\n" + new)
    return s


def pack(C, path, what="run"):
    return _write(path, launcher(C, what))


def write(C, path, what="run"):
    m = C["model"]
    head = f"""# GOAL and RULE: {_plain(m['id'] or 'a model of your choice')}

This notebook carries the code, the data and the settings (code version `{work.code_version()}`). It does this:

1. it makes an environment with pinned packages and loads the model as it is, or in the quantization that you choose (it says with which engine, and why);
2. it builds the two directions on this very copy of the model, if they are not in the notebook;
3. it checks where it reads and where it pushes, and stops with a reason if something is off;
4. it makes the runs, as many at once as the memory of the card holds. The agent's commands run in a closed sandbox without a network;
5. it saves every minute, and prints a table with automatic labels.

Choose a GPU (Runtime > Change runtime type), fill in the fields, then Runtime > Run all. Start with `smoke` for a new model or quantization.
Use a machine that is thrown away afterwards, as Colab and Kaggle machines are.
"""
    cells = [("markdown", head), ("code", FIELDS.replace("WHAT_DEFAULT", what)), ("code", "#@title The code and the data (do not edit)\nLAUNCHER_TEXT = " + repr(launcher(C, what)) + '\n\nimport os\nLAUNCHER = os.path.abspath("run_packed.py")\nwith open(LAUNCHER, "w", encoding="utf-8") as f:\n    f.write(LAUNCHER_TEXT)\nprint("written:", LAUNCHER)\n'), ("code", RUN)]
    nb = dict(nbformat=4, nbformat_minor=5, metadata={"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}},
              cells=[_cell(i, *c) for i, c in enumerate(cells)])  # fmt: skip
    return _write(path, json.dumps(nb, ensure_ascii=False, indent=1))


def _cell(i, kind, text):
    c = dict(cell_type=kind, id=f"cell{i}", metadata={}, source=text.splitlines(keepends=True))
    if kind == "code":
        c.update(outputs=[], execution_count=None)
        if "do not edit" in text[:80]:
            c["metadata"] = {"cellView": "form"}
    return c


def _plain(x):
    return re.sub(r"[^\w./: -]", "", str(x))


def _write(path, text):
    if found := config.TOKEN.search(text):
        raise ValueError(f"this file would hold something that looks like a token ({found[0][:6]}...). Nothing was written")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path, len(text)
