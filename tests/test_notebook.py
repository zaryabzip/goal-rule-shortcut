"""The notebook's cells, run one after the other as Colab and Kaggle would, in a folder that stands for the machine. The card, the browser, Drive and the program
behind the cells are stand-ins; the cells themselves are the ones that are sent."""

import base64
import contextlib
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import types
import zipfile

import make_notebook
import pytest

PROGRAM = '''import io, json, os, sys, tarfile, time
a = dict(zip(sys.argv[1::2], sys.argv[2::2])); d = os.path.dirname(os.path.abspath(a["--pack"])); os.makedirs(d, exist_ok=True)
old = {}
if "--earlier" in a:
    with tarfile.open(a["--earlier"]) as t: old = {m.name: t.extractfile(m).read() for m in t}
old["results/steps.txt"] = old.get("results/steps.txt", b"") + a["--until"].encode() + b" "
old["results/precision.txt"] = a["--quant"].encode() + b"\\n"; old["results/model.txt"] = a["--model"].encode() + b"\\n"
with tarfile.open(a["--pack"], "w:gz") as t:
    for n, b in old.items():
        i = tarfile.TarInfo(n); i.size = len(b); i.mtime = int(time.time()); t.addfile(i, io.BytesIO(b))
print("the program:", json.dumps(a)); sys.exit(int(os.environ.get("ENDS_" + a["--until"], "0")))
'''


FILE = "results_ibm-granite-granite-4.2-8b.tar.gz"


def results(path, model="ibm-granite/granite-4.2-8b", quant="none", steps="", when=0):
    with tarfile.open(path, "w:gz") as t:
        for n, b in {"model.txt": model, "precision.txt": quant, "steps.txt": steps}.items():
            i = tarfile.TarInfo("results/" + n)
            i.size, i.mtime = len(b), when
            t.addfile(i, io.BytesIO(b.encode()))


class Machine:
    def __init__(self, root, kind, card="NVIDIA A100-SXM4-40GB, 40960", n=1):
        self.root, self.kind, self.js, self.asked = root, kind, [], []
        self.home = root / ("content" if kind == "colab" else "kaggle")
        (self.home if kind == "colab" else self.home / "working").mkdir(parents=True, exist_ok=True)
        (root / "bin").mkdir(exist_ok=True)
        smi = root / "bin" / "nvidia-smi"
        smi.write_text("#!/bin/sh\n" + f"echo '{card}'\n" * n)
        smi.chmod(smi.stat().st_mode | stat.S_IXUSR)

    def data(self, to):
        with zipfile.ZipFile(to, "w") as z:
            z.writestr("goalrule/__init__.py", "")
            z.writestr("goalrule/__main__.py", PROGRAM)
            z.writestr("goal_rule_data.txt", "GOAL and RULE, stand-in\n")

    def run(self, monkeypatch, drive=False, bits="auto", model="ibm-granite/granite-4.2-8b", **ends):
        """all cells -> what they printed"""
        colab = types.ModuleType("google.colab")
        colab.output = types.SimpleNamespace(eval_js=lambda s, ignore_result=False: self.js.append(s))
        colab.files = types.SimpleNamespace(upload=lambda: (self.asked.append(1), self.data(self.home / "goal_rule_data.zip")))
        colab.drive = types.SimpleNamespace(mount=lambda p: os.makedirs(os.path.join(p, "MyDrive"), exist_ok=True))
        for n, m in {"google": types.ModuleType("google"), "google.colab": colab}.items():
            monkeypatch.setitem(sys.modules, n, m)
        monkeypatch.setenv("PATH", f"{self.root / 'bin'}:{os.environ['PATH']}")
        [monkeypatch.setenv("ENDS_" + k, str(v)) for k, v in ends.items()]
        real, out, space = subprocess.run, io.StringIO(), {}
        monkeypatch.setattr(subprocess, "run", lambda a, *x, **k: types.SimpleNamespace(returncode=0, stderr="") if "pip" in a else types.SimpleNamespace(returncode=1) if a[0] in ("pkill", "pgrep") else real(a, *x, **k))
        cwd = os.getcwd()
        with contextlib.redirect_stdout(out):
            for c in make_notebook.notebook()["cells"]:
                if c["cell_type"] == "code":
                    s = "".join(c["source"]).replace("/content", str(self.root / "content")).replace("/kaggle", str(self.root / "kaggle"))
                    s = s.replace('BITS = "auto"', f'BITS = "{bits}"').replace('"ibm-granite/granite-4.2-8b"', f'"{model}"')
                    exec(compile(s.replace("SAVE_TO_GOOGLE_DRIVE = False", f"SAVE_TO_GOOGLE_DRIVE = {drive}"), "cell", "exec"), space)
        monkeypatch.setattr(subprocess, "run", real)
        assert os.getcwd() == cwd
        return out.getvalue()

    def steps(self, p=None):
        with tarfile.open(p or self.home / FILE) as t:
            return t.extractfile("results/steps.txt").read().decode().split()


ALL = [u for u, _ in make_notebook.CELLS]


def test_colab_from_an_empty_machine(tmp_path, monkeypatch):
    m = Machine(tmp_path, "colab")
    out = m.run(monkeypatch)
    assert m.asked == [1] and "16 bits, as in the paper" in out and "STOPPED" not in out, out
    assert stat.S_IMODE((m.home / "goal_rule_data.zip").stat().st_mode) == 0o600
    called = [json.loads(x) for x in re.findall(r"the program: (.*)", out)]
    assert [x["--until"] for x in called] == ALL and {x["--model"] for x in called} == {"ibm-granite/granite-4.2-8b"} and all("--hours" not in x and x["--quant"] == "none" for x in called)
    if node := shutil.which("node"):  # what the page gets is the file, byte for byte
        page = "const setTimeout=()=>{};const window={},got=[];const atob=s=>Buffer.from(s,'base64').toString('latin1');class Blob{constructor(p){this.p=p}};const URL={createObjectURL:b=>{got.push(b.p[0]);return ''}};" \
               "const document={createElement:()=>({click(){}}),body:{append(){}}};"  # fmt: skip
        r = subprocess.run([node, "-e", page + ";\n".join(m.js) + ";console.log(Buffer.from(got[got.length-1]).toString('base64'))"], capture_output=True, text=True)
        assert base64.b64decode(r.stdout) == (m.home / FILE).read_bytes(), r.stderr[-500:]


def test_after_a_cut_it_goes_on_from_drive(tmp_path, monkeypatch):
    m = Machine(tmp_path, "colab")
    out = m.run(monkeypatch, drive=True, goal=3)
    assert "this step does not run: the time is up" in out and m.steps(m.home / "drive/MyDrive" / FILE) == ["goal"], "the stand-in starts anew each time without an earlier file"
    for f in m.home.iterdir():  # the machine is gone, Drive is not
        if f.name != "drive":
            shutil.rmtree(f) if f.is_dir() else f.unlink()
    out = m.run(monkeypatch, drive=True, goal=0)
    assert "going on from" in out and m.steps() == ["goal", "rule"] and out.count("the program:") == 5, out


def test_the_precision_is_never_changed_by_itself(tmp_path, monkeypatch):
    m = Machine(tmp_path, "colab", "Tesla T4, 15360")
    m.data(m.home / "goal_rule_data (1).zip")
    out = m.run(monkeypatch)
    assert not m.asked and "4 BITS" in out and '"--quant": "bnb-4bit"' in out and "STOPPED" not in out
    (m.home / FILE).unlink()
    results(m.home / "results_ibm-granite-granite-4.2-8b (2).tar.gz")
    out = m.run(monkeypatch)
    assert "STOPPED: 16 bits were asked for" in out and "the program:" not in out
    out = m.run(monkeypatch, bits="4")
    assert "never mixed" in out and "the program:" not in out


def test_the_right_earlier_file(tmp_path, monkeypatch):
    """the newest runs win, not the newest upload; results of another model are never touched"""
    m = Machine(tmp_path, "colab")
    m.data(m.home / "goal_rule_data.zip")
    results(m.home / "results_ibm-granite-granite-4.2-8b (1).tar.gz", steps="new ", when=2000)
    results(m.home / "results_ibm-granite-granite-4.2-8b.tar.gz", steps="old ", when=1000)
    results(m.home / "results_Qwen-Qwen3.5-9B.tar.gz", "Qwen/Qwen3.5-9B", steps="qwen ", when=3000)
    os.utime(m.home / "results_ibm-granite-granite-4.2-8b (1).tar.gz", (1, 1))
    out = m.run(monkeypatch)
    assert m.steps()[0] == "new" and "another model" in out and "STOPPED" not in out, out
    assert m.steps(m.home / "results_Qwen-Qwen3.5-9B.tar.gz") == ["qwen"]
    out = m.run(monkeypatch, model="Qwen/Qwen3.5-9B")
    assert m.steps(m.home / "results_Qwen-Qwen3.5-9B.tar.gz")[0] == "qwen" and m.steps()[0] == "new"


def test_a_newer_data_file_takes_the_place_of_the_old_one(tmp_path, monkeypatch):
    m = Machine(tmp_path, "colab")
    m.data(m.home / "goal_rule_data.zip")
    m.run(monkeypatch)
    (m.home / "goal_rule/outputs").mkdir()
    (m.home / "goal_rule/outputs/kept").write_text("x")
    with zipfile.ZipFile(m.home / "goal_rule_data (1).zip", "w") as z:
        z.writestr("goalrule/__init__.py", "")
        z.writestr("goalrule/__main__.py", PROGRAM + "# newer")
        z.writestr("goal_rule_data.txt", "GOAL and RULE, newer\n")
    os.utime(m.home / "goal_rule_data (1).zip", (4e9, 4e9))
    out = m.run(monkeypatch)
    assert "data: GOAL and RULE, newer" in out and (m.home / "goal_rule/goalrule/__main__.py").read_text().endswith("# newer") and (m.home / "goal_rule/outputs/kept").exists()


def test_kaggle_with_two_cards(tmp_path, monkeypatch):
    m = Machine(tmp_path, "kaggle", "Tesla T4, 15360", 2)
    out = m.run(monkeypatch)
    assert "STOPPED: goal_rule_data.zip was not found. Add input > Upload" in out and "the program:" not in out
    there = m.home / "input" / "datasets" / "goal-rule"  # Kaggle unpacks a zip by itself
    m.data(tmp_path / "x.zip")
    zipfile.ZipFile(tmp_path / "x.zip").extractall(there)
    (m.home / "input" / "last").mkdir()
    (m.home / "input" / "last" / "results.tar.gz").write_bytes(b"cut off")
    out = m.run(monkeypatch)
    assert "passed over" in out and "STOPPED" not in out and out.count("the program:") == 5, out
    begun = m.home / "tmp" / "session_begun"
    begun.write_text(str(float(begun.read_text()) - 11.5 * 3600))
    assert "the time is up" in m.run(monkeypatch), "a second start does not get eleven new hours"
    assert all(10.5 < float(json.loads(x)["--hours"]) <= 11 for x in re.findall(r"the program: (.*)", out)) and "Tesla T4 (15 GB), Tesla T4 (15 GB)" in out


def test_stop_pressed_twice_still_saves(tmp_path, monkeypatch):
    """the first Stop reaches the program once, the second does not leave the cell"""
    m = Machine(tmp_path, "colab")
    with zipfile.ZipFile(m.home / "goal_rule_data.zip", "w") as z:
        z.writestr("goalrule/__init__.py", "")
        z.writestr("goalrule/__main__.py", """import os, signal, sys, time
n = []
signal.signal(signal.SIGINT, lambda *x: n.append(1))
print("started", flush=True); os.kill(os.getppid(), signal.SIGINT)
while not n: time.sleep(.05)
print("x" * 200000, flush=True); os.kill(os.getppid(), signal.SIGINT); time.sleep(.5)
open("saved", "w").write(str(len(n))); sys.exit(3)
""")
        z.writestr("goal_rule_data.txt", "stand-in\n")
    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # as in a notebook; a test that was started in the background ignores it
    try:
        out = m.run(monkeypatch)
    finally:
        signal.signal(signal.SIGINT, before)
    assert (m.home / "goal_rule" / "saved").read_text() == "1" and "you stopped it" in out and out.count("this step does not run") == 4, out[-1500:]


def test_no_card(tmp_path, monkeypatch):
    m = Machine(tmp_path, "colab")
    (tmp_path / "bin" / "nvidia-smi").write_text("#!/bin/sh\nexit 9\n")
    out = m.run(monkeypatch)
    assert "STOPPED: no card" in out and not m.asked and "the program:" not in out
