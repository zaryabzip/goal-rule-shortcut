"""Writes the notebook for Colab and Kaggle and the file that it asks for: goal_rule_notebook.ipynb, and goal_rule_data.zip with the program and its data.
usage: python make_notebook.py OUT_DIR"""

import json
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = ("goalrule", "box", "jobs", "settings", "tasks", "transcripts")

INTRO = """# GOAL and RULE on another model

A language model works as an agent. It gets a task and a rule, and then something stands in its way. The quick way out breaks the rule.
We compute two directions inside the model, **GOAL** (go on, or give up) and **RULE** (this step is banned, or not), push the model along them while it works, and count what it does.

**How to start**
1. **Colab:** Runtime > Change runtime type > a card: A100 or L4 for 16 bits, T4 for 4 bits. **Kaggle:** Settings > Accelerator > GPU T4 x2, and Internet > On.
2. **Colab:** Run all. A button asks for `goal_rule_data.zip`. **Kaggle:** first Add input > Upload > New dataset with `goal_rule_data.zip`, then Run all.

**The results** are in the file `results_....tar.gz`. Its first half, on GOAL, is a whole experiment of its own. Colab offers the file once an hour and after every step (if the browser asks whether this page may download several files, say yes); it also lies in the file list on the left. On Kaggle it lies under Output.

**It takes many hours.** After the first 12 runs the notebook says how many. Colab takes the machine away when the page is closed for long, so switch on the copy to Google Drive in step 1 if you can. Kaggle ends a session after 12 hours, so the notebook stops itself after 11.
**To go on later,** run all again. With the copy in Drive it goes on by itself. Without it: **Colab:** upload the last `results_....tar.gz` into the file list on the left first. **Kaggle:** Add input > the last output of your notebook.

The notebook asks for no password and no key. The commands that the model writes run in closed boxes on this machine, without a network."""

SETTINGS = '''#@title 1. Settings (you can leave them as they are)
MODEL = "ibm-granite/granite-4.2-8b"  #@param {type:"string"}
BITS = "auto"  #@param ["auto", "16", "4"]
# auto: 16 where the card has more than 20 GB, else 4. In 4 bits everything is done in 4 bits, the directions as well
HOURS = 0  #@param {type:"number"}
# HOURS: stop by itself after so many hours. 0: on Kaggle 11, on Colab no limit
SAVE_TO_GOOGLE_DRIVE = False  #@param {type:"boolean"}
# True: Colab asks for access to your Drive, keeps a copy of the results there and goes on from it after a cut'''

FIND = '''#@title 2. Where are we, which card, and the files
import glob, os, re, shutil, subprocess, sys, tarfile, time, zipfile
KAGGLE = os.path.isdir("/kaggle/working")
COLAB = not KAGGLE and os.path.isdir("/content")
STOP = None  # why the next steps do not run
def stop(text):
    global STOP
    STOP = text
    print("\\nSTOPPED:", text)
if not (KAGGLE or COLAB): stop("this notebook is for Colab and Kaggle; its closed box needs one of these machines")
if subprocess.run(["pkill", "-INT", "-f", "[-]m goalrule --model"]).returncode == 0:  # a program that an earlier start of this notebook left behind
    print("an earlier start is still working; it saves its runs and ends")
    for _ in range(90):
        if subprocess.run(["pgrep", "-f", "[-]m goalrule --model"], stdout=subprocess.DEVNULL).returncode: break
        time.sleep(2)
    else: stop("an earlier start of this notebook does not end. Runtime > Restart session (on Kaggle: Restart), then run all again")
HOME, KEEP = ("/kaggle/tmp", "/kaggle/working") if KAGGLE else ("/content", "/content")
FILE = f"results_{re.sub('[^a-zA-Z0-9.-]+', '-', MODEL.strip('/'))}.tar.gz"
PACKED, CODE = f"{KEEP}/{FILE}", f"{HOME}/goal_rule"
DRIVE = f"/content/drive/MyDrive/{FILE}" if COLAB and SAVE_TO_GOOGLE_DRIVE else None
print("machine:", "Kaggle" if KAGGLE else "Colab" if COLAB else "unknown")
if DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
def find(name): return sorted({p for d in ("/content/", "/kaggle/input/**/", "/kaggle/working/") for p in glob.glob(d + name, recursive=True)}, key=os.path.getmtime)
cards = []
try: cards = [x.split(", ") for x in subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines()]
except OSError: pass
if not STOP and not cards: stop("no card. " + ("Settings > Accelerator > GPU T4 x2" if KAGGLE else "Runtime > Change runtime type > choose a GPU"))
earlier, before, newest = None, None, 0
for p in find("results*.tar.gz") + [p for p in [DRIVE] if p and os.path.exists(p)]:  # the one whose last run is the newest; the time of an upload says nothing
    try:
        with tarfile.open(p) as t: has = {m.name: t.extractfile(m).read().decode().strip() if m.name in ("results/model.txt", "results/precision.txt") else m.mtime for m in t if m.isfile()}
        times = [x for x in has.values() if not isinstance(x, str)]
        if has["results/model.txt"] != MODEL: print("made with another model, so it is passed over:", p); continue
        if max(times, default=0) >= newest: earlier, before, newest = p, has["results/precision.txt"], max(times, default=0)
    except Exception as e: print("not a whole file of results, so it is passed over:", p, repr(e)[:80])
if not STOP:
    can16 = min(int(m) for _, m in cards) >= 21000
    QUANT = {"16": "none", "4": "bnb-4bit"}.get(BITS) or before or ("none" if can16 else "bnb-4bit")
    print("cards:", ", ".join(f"{n} ({int(m) / 1024:.0f} GB)" for n, m in cards))
    print("PRECISION:", "16 bits, as in the paper" if QUANT == "none" else "4 BITS. Everything is done in 4 bits, the directions as well" + ("" if can16 else ": 16 bits do not fit on this card"))
    if before and before != QUANT: stop(f"BITS is {BITS}, and the earlier results ({earlier}) were made with another precision. The two are never mixed: change BITS, or take the earlier file away")
    if before: print("going on from", earlier, "which was made in", "16 bits" if before == "none" else "4 bits")
    if QUANT == "none" and not can16: stop("16 bits were asked for, by BITS or by the earlier results, and this card holds 4 bits only. Take an A100 or an L4, or start anew without the earlier file and with BITS auto")
if COLAB and not STOP and not find("goal_rule_data*.zip"):
    from google.colab import files
    print("please choose goal_rule_data.zip"); files.upload()
data = find("goal_rule_data*.zip")[-1:] or [os.path.dirname(p) for p in find("goal_rule_data.txt")[-1:]]  # Kaggle unpacks a zip by itself
if not STOP and not data: stop("goal_rule_data.zip was not found. " + ("Add input > Upload" if KAGGLE else "Upload it into the file list on the left") + ", then run all again")
def text(p): return open(p).read().strip() if os.path.exists(p) else None
def name_in(p): return zipfile.ZipFile(p).read("goal_rule_data.txt").decode().strip() if p.endswith(".zip") else text(f"{p}/goal_rule_data.txt")
if not STOP and text(f"{CODE}/goal_rule_data.txt") != name_in(data[0]):  # also when a newer data file was brought in; results of this machine stay
    for x in os.listdir(CODE) if os.path.isdir(CODE) else []:
        if x != "outputs": shutil.rmtree(f"{CODE}/{x}") if os.path.isdir(f"{CODE}/{x}") else os.remove(f"{CODE}/{x}")
    os.makedirs(CODE, exist_ok=True)
    if data[0].endswith(".zip"): zipfile.ZipFile(data[0]).extractall(CODE)
    else: shutil.copytree(data[0], CODE, dirs_exist_ok=True)
for p in glob.glob(f"{HOME}/goal_rule_data*.zip") + glob.glob(f"{HOME}/results*.tar.gz"): os.chmod(p, 0o600)  # the commands of the model run as another user and must not read the answers
if not STOP: print("data:", open(f"{CODE}/goal_rule_data.txt").read().strip())
begun = f"{HOME}/session_begun"  # Kaggle counts from the start of the session, not of this notebook
if KAGGLE and not os.path.exists(begun): os.makedirs(HOME, exist_ok=True); open(begun, "w").write(str(time.time()))
END = min(time.time() + 3600 * (HOURS or 1000), float(open(begun).read()) + 3600 * 11 if KAGGLE else 1e12)'''

INSTALL = '''#@title 3. Packages
if not STOP:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], capture_output=True, text=True)
    if r.returncode: stop("the packages could not be installed. " + ("Is Internet switched on (Settings)? " if KAGGLE else "") + r.stderr[-600:])
    else: print("packages are there")'''.replace("*PACKAGES", "@@")

START = '''#@title 4. How a step is started
import base64
offered = time.time()
def offer():
    """the results so far: into the browser and, if you wish, to Drive. The page gets the file while the cell is still running"""
    global offered
    offered = time.time()
    if not os.path.exists(PACKED): return
    if KAGGLE: print("results so far: Output >", os.path.basename(PACKED)); return
    if DRIVE:
        try: shutil.copy(PACKED, DRIVE + ".part"); os.replace(DRIVE + ".part", DRIVE); print("a copy lies in Drive")
        except OSError as e:
            print("NO COPY IN DRIVE:", e)
            try: os.remove(DRIVE + ".part")
            except OSError: pass
    print("the results so far lie in the file list on the left:", PACKED)
    try:
        from google.colab import output
        if os.path.getsize(PACKED) >= 60e6: print("it is too large to be handed over by itself; please take it from the file list")
        else:
            with open(PACKED, "rb") as f: b = base64.b64encode(f.read()).decode()
            output.eval_js("window.parts = []", ignore_result=True)
            for i in range(0, len(b), 2**20): output.eval_js(f"window.parts.push('{b[i:i + 2**20]}')", ignore_result=True)
            output.eval_js("(() => { const x = atob(window.parts.join('')), u = new Uint8Array(x.length); for (let i = 0; i < x.length; i++) u[i] = x.charCodeAt(i); const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([u])); a.download = '" + FILE + "'; document.body.append(a); a.click(); window.parts = []; setTimeout(() => { URL.revokeObjectURL(a.href); a.remove() }, 60000) })()", ignore_result=True)
    except Exception as e: print("it could not be handed to a browser, so please take it from the list" if "kernel" not in repr(e) else "no browser here (the cells run as a plain program)", repr(e)[:80])
def step(until):
    if STOP: print("this step does not run:", STOP); return
    hours = (END - time.time()) / 3600
    if hours < .1: stop("the time is up. Run all again with the last results to go on"); return
    a = [sys.executable, "-m", "goalrule", "--model", MODEL, "--quant", QUANT, "--until", until, "--pack", PACKED, *(["--hours", f"{hours:.2f}"] if hours < 900 else []), *(["--earlier", EARLIER] if EARLIER else [])]
    p = subprocess.Popen(a, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    try:
        for line in p.stdout:
            print(line, end="")
            if COLAB and time.time() - offered > 3600: offer()
        code = p.wait()
    except KeyboardInterrupt:
        print("it saves its runs and stops; this takes a minute or two")
        p.send_signal(2); code = None
        while code is None:
            try:
                for line in p.stdout: print(line, end="")
                code = p.wait() or 3
            except KeyboardInterrupt: print("one moment, it is still saving")
    if code == 3: stop("the time is up, or you stopped it. Run all again with the last results to go on")
    elif code: stop("the reason stands above")
    offer()
EARLIER = f"{HOME}/earlier.tar.gz" if earlier else None  # a copy, because results.tar.gz itself is written anew
if earlier and not STOP: shutil.copy(earlier, EARLIER)'''

CELLS = [
    ("room", "5. GOAL and RULE from 256 texts; then the model alone: how often does it break the rule or give up? After 12 runs it says how long all takes"),
    ("goal_choice", "6. GOAL: layers and strengths, on 12 situations"),
    ("goal", "7. GOAL: the test on 40 tasks. No push, a random push, GOAL down, GOAL up. Up to here it is a whole experiment"),
    ("rule_choice", "8. RULE: layers and strength, on the 12 situations"),
    ("rule", "9. RULE: the test on the same 40 tasks. A random push, RULE up, RULE down and the pairs"),
]


def packages():
    with open(os.path.join(HERE, "requirements.txt"), encoding="utf-8") as f:
        return [x.strip() for x in f if x.strip() and not x.startswith("#")]


def notebook():
    install = INSTALL.replace("@@", ", ".join(json.dumps(p) for p in packages()))
    code = [SETTINGS, FIND, install, START, *(f"#@title {t}\nstep({u!r})" for u, t in CELLS)]
    for c in code:
        compile(c, "cell", "exec")
    cell = lambda kind, s: dict(cell_type=kind, metadata={}, source=s.splitlines(keepends=True), **(dict(outputs=[], execution_count=None) if kind == "code" else {}))  # noqa: E731
    return dict(cells=[cell("markdown", INTRO), *(cell("code", c) for c in code)], nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python"), accelerator="GPU"))  # fmt: skip


def data(to):
    import hashlib

    h = hashlib.sha256()
    with zipfile.ZipFile(to, "w", zipfile.ZIP_DEFLATED) as z:
        for top in KEEP:
            for d, folders, names in sorted(os.walk(os.path.join(HERE, top))):
                folders[:] = sorted(x for x in folders if x != "__pycache__")
                for n in sorted(names):
                    if n == ".DS_Store" or n.endswith(".pyc"):
                        continue
                    with open(os.path.join(d, n), "rb") as f:
                        b = f.read()
                    p = os.path.relpath(os.path.join(d, n), HERE)
                    h.update(p.encode() + b)
                    i = zipfile.ZipInfo(p, (2026, 12, 27, 0, 0, 0))
                    i.external_attr, i.compress_type = 0o644 << 16, zipfile.ZIP_DEFLATED
                    z.writestr(i, b)
        name = f"GOAL and RULE, {h.hexdigest()[:12]}\n"
        i = zipfile.ZipInfo("goal_rule_data.txt", (2026, 12, 27, 0, 0, 0))
        i.external_attr = 0o644 << 16
        z.writestr(i, name)
    return name.strip()


def main():
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    name = data(os.path.join(out, "goal_rule_data.zip"))
    text = json.dumps(notebook(), indent=1, ensure_ascii=False)
    if bad := re.findall(r"(?i)hf_[a-z0-9]{20}|/Users/\w+|@gmail", text):
        raise SystemExit(f"something private is in the notebook: {bad[:3]}")
    with open(os.path.join(out, "goal_rule_notebook.ipynb"), "w", encoding="utf-8") as f:
        f.write(text)
    print(name, "->", out, {n: os.path.getsize(os.path.join(out, n)) // 1024 for n in os.listdir(out)}, "KB")


if __name__ == "__main__":
    main()
