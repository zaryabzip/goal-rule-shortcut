"""The notebook and the packed file: they carry everything, save in the right order, and hold nothing that must not leave the machine."""

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

from goalrule import config, notebook
from goalrule.paths import ROOT, at

OPEN = "configs/any_model.yaml"


def settings(**more):
    return config.load(at(*OPEN.split("/")), model={"id": "owner/some-model"}, **more)


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    d = tmp_path_factory.mktemp("packed")
    path, _ = notebook.pack(settings(), str(d / "run_packed.py"))
    spec = importlib.util.spec_from_file_location("packed", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    path, _ = notebook.write(settings(), str(tmp_path_factory.mktemp("nb") / "run.ipynb"), "smoke")
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    assert nb["nbformat"] == 4 and all(isinstance(c["source"], list) and c["id"] and (c["cell_type"] == "markdown" or c["outputs"] == []) for c in nb["cells"])
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_the_packed_code_is_this_code(packed, tmp_path):
    root = packed.unpack(str(tmp_path))
    found = [os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs]
    assert {"goalrule/cli.py", "jobs/projects.json.xz", "transcripts/short_stories.json.xz", "requirements.txt", "requirements-vllm.txt", OPEN} <= set(found)
    for f in found:
        if not f.startswith("configs/packed/"):
            with open(os.path.join(root, f), "rb") as a, open(os.path.join(ROOT, f), "rb") as b:
                assert a.read() == b.read(), f
    assert {**config.load(os.path.join(root, packed.CONFIG)), "out": None} == {**settings(), "out": None}


def test_a_damaged_file_stops(packed, tmp_path, monkeypatch):
    monkeypatch.setattr(packed, "SHA", "0" * 64)
    with pytest.raises(SystemExit, match="damaged"):
        packed.unpack(str(tmp_path))


def test_the_same_sources_give_the_same_file(tmp_path):
    a, b = (notebook.pack(settings(), str(tmp_path / n))[0] for n in ("a.py", "b.py"))
    assert open(a).read() == open(b).read()


def test_published_directions_go_along(tmp_path):
    path, size = notebook.write(config.load(at("configs", "qwen3.5-9b.yaml")), str(tmp_path / "q.ipynb"))
    text = "".join(json.load(open(path))["cells"][2]["source"])
    ns = {}
    os.chdir(tmp_path)
    try:
        exec(text, ns)  # writes the launcher
    finally:
        os.chdir(ROOT)
    spec = importlib.util.spec_from_file_location("q", tmp_path / "run_packed.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert os.path.exists(os.path.join(m.unpack(str(tmp_path / "u")), "directions", "qwen3.5-9b", "bf16", "goal_rule.npz")) and size < 20e6


def test_cells_are_python_and_have_the_fields(cells):
    for c in cells:
        ast.parse(c)
    fields = {t.id: ast.literal_eval(n.value) for n in ast.parse(cells[0]).body for t in n.targets}
    assert {"MODEL", "QUANTIZATION", "ENGINE", "WHAT", "PUSHES", "SETTINGS", "HOURS", "SAVE_TO_DRIVE", "FOLDER", "TAKE_UP", "USE_HF_TOKEN"} == set(fields)
    assert fields["WHAT"] == "smoke" and fields["USE_HF_TOKEN"] is False


def test_the_fields_reach_the_launcher(cells, tmp_path, capsys):
    stub = tmp_path / "stub.py"
    stub.write_text("import sys, json; print(json.dumps(sys.argv[1:]))")
    ns = {"LAUNCHER": str(stub)}
    exec(cells[0], ns)
    ns.update(MODEL="owner/x", QUANTIZATION="bnb-4bit", PUSHES="rule=20,22:0.18  goal=0.5:0.1", SAVE_TO_DRIVE=False, WHAT="run")
    exec(cells[2], ns)
    got = json.loads(capsys.readouterr().out)
    assert got[:2] == ["--what", "run"] and "--save" not in got
    assert ["--set", "model=owner/x"] == got[2:4] and "quant=bnb-4bit" in got and got[-4:] == ["--push", "rule=20,22:0.18", "--push", "goal=0.5:0.1"]
    stub.write_text("import sys; sys.exit(1)")
    with pytest.raises(SystemExit, match="The reason stands above"):
        exec(cells[2], ns)


def test_no_name_no_path_no_token(cells, packed, tmp_path):
    text = "\n".join(cells) + open(packed.__file__).read()
    root = packed.unpack(str(tmp_path))
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith((".py", ".yaml", ".txt")):
                text += open(os.path.join(d, f), encoding="utf-8").read()
    home = os.path.expanduser("~")
    assert home not in text and os.path.basename(home) not in re.findall(r"[a-z0-9_-]+", text.lower())
    with pytest.raises(ValueError, match="looks like a token"):
        notebook._write(str(tmp_path / "x.py"), "token = 'hf_" + "a1B2" * 8 + "'")
    assert not (tmp_path / "x.py").exists()


def test_saving_and_taking_up(packed, tmp_path):
    here, there = tmp_path / "here", tmp_path / "there"
    (here / "layers").mkdir(parents=True)
    for n in ("runs.jsonl", "going.json", "about.json", "log.txt", ".lock", "half.part"):
        (here / n).write_text(n)
    (here / "layers" / "runs.jsonl").write_text("x")
    assert [f for f in packed.files(str(here)) if "/" not in f] == ["log.txt", "about.json", "going.json", "runs.jsonl"]  # finished runs last
    seen = {}
    assert packed.save(str(here), str(there), seen) is None and sorted(packed.files(str(there))) == sorted(packed.files(str(here)))
    (here / "runs.jsonl").write_text("runs.jsonl, longer")
    packed.save(str(here), str(there), seen)
    new = tmp_path / "new"
    new.mkdir()
    (new / "runs.jsonl").write_text("short")
    packed.restore(str(there), str(new))
    assert (new / "runs.jsonl").read_text() == "runs.jsonl, longer" and (new / "layers" / "runs.jsonl").exists()
    (new / "runs.jsonl").write_text("runs.jsonl, longer still")
    packed.restore(str(there), str(new))
    assert (new / "runs.jsonl").read_text().endswith("still")  # never replaced by an older one


def test_without_a_card_it_says_so(packed, tmp_path):
    if os.path.exists("/usr/bin/nvidia-smi"):
        pytest.skip("this machine has a card")
    r = subprocess.run([sys.executable, packed.__file__, "--work", str(tmp_path / "w")], capture_output=True, text=True)
    assert r.returncode != 0 and "no NVIDIA card" in r.stderr + r.stdout and "Traceback" not in r.stderr
