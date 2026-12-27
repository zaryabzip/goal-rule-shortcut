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
    assert {"MODEL", "QUANTIZATION", "ENGINE", "WHAT", "PUSHES", "SETTINGS", "HOURS", "SAVE_TO_DRIVE", "FOLDER", "TAKE_UP", "USE_HF_TOKEN", "NAME", "TOKENS_PER_RUN",
            "TOKENS_PER_MESSAGE"} == set(fields)  # fmt: skip
    assert fields["WHAT"] == "smoke" and fields["USE_HF_TOKEN"] is False


def test_the_fields_reach_the_launcher(cells, tmp_path, capsys):
    stub = tmp_path / "stub.py"
    stub.write_text("import sys, json; print(json.dumps(sys.argv[1:]))")
    ns = {"LAUNCHER": str(stub)}
    exec(cells[0], ns)
    ns.update(MODEL="owner/x", QUANTIZATION="bnb-4bit", PUSHES="rule=20,22:0.18  goal=0.5:0.1", SAVE_TO_DRIVE=False, WHAT="run", NAME="dose 2", TOKENS_PER_RUN="16000")
    exec(cells[2], ns)
    got = json.loads(capsys.readouterr().out)
    assert got[:4] == ["--what", "run", "--name", "dose 2"] and "--save" not in got and "tokens-per-run=16000" in got and "tokens-per-message=" in got
    assert ["--set", "model=owner/x"] == got[4:6] and "quant=bnb-4bit" in got and got[-4:] == ["--push", "rule=20,22:0.18", "--push", "goal=0.5:0.1"]
    stub.write_text("import sys; sys.exit(1)")
    with pytest.raises(SystemExit, match="The reason stands above"):
        exec(cells[2], ns)


def names_of_a_person(home, text):
    """does a text name this home folder or its owner? A home folder that is called like an ordinary word says nothing about anybody"""
    name = os.path.basename(home)
    ordinary = {"root", "user", "home", "ubuntu", "runner", "app", "code", "test", "content", "agent"}
    return name not in ordinary and home != "/" and (home in text or name in re.findall(r"[a-z0-9_-]+", text.lower()))


def test_a_home_folder_called_like_a_word():
    text = "the root of the repository; {'/root', '/home'}; a user"
    assert not names_of_a_person("/home/user", text) and names_of_a_person("/home/someone", text + " /home/someone/x") and names_of_a_person("/home/someone", "by someone")
    assert not names_of_a_person("/root", "the root of the repository")


def test_no_name_no_path_no_token(cells, packed, tmp_path):
    text = "\n".join(cells) + open(packed.__file__).read()
    root = packed.unpack(str(tmp_path))
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith((".py", ".yaml", ".txt")):
                text += open(os.path.join(d, f), encoding="utf-8").read()
    assert not names_of_a_person(os.path.expanduser("~"), text)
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


def test_another_name_or_folder_starts_empty(packed, tmp_path, monkeypatch, capfd):
    """a second dose gets a folder of its own, and a changed FOLDER does not get the runs of the old one. The Python here only looks and writes"""
    py = tmp_path / "python"
    py.write_text('#!/bin/sh\nwhile [ "$1" != "--out" ]; do last="$last $1"; shift; done\necho "ASKED:$last"\necho "FOUND: $(ls "$2" | tr "\\n" " ")"\necho x > "$2/runs.jsonl"\n')
    py.chmod(0o755)

    def start(save, *more):
        args = ["--work", str(tmp_path / "w"), "--save", str(tmp_path / save), "--python", str(py), "--set", "model=owner/m", *more]
        assert packed.main(args) == 0
        said = capfd.readouterr().out
        return said.split("FOUND:")[1].split("\n")[0].split(), said

    assert start("drive")[0] == [] and start("drive")[0] == ["runs.jsonl"], "the same settings go on"
    found, said = start("drive", "--name", "dose 2", "--set", "tokens-per-run=16000")
    assert found == [] and "--tokens-per-run 16000" in said and sorted(os.listdir(tmp_path / "drive")) == ["any_model_m", "dose_2"], os.listdir(tmp_path / "drive")
    assert start("other")[0] == [], "another FOLDER"
    assert start("drive", "--set", "dtype=float16")[0] == [] and start("drive", "--set", "thinking=off")[0] == []
    with pytest.raises(SystemExit, match="the same setting twice"):
        start("drive", "--set", "model=owner/n")
    with pytest.raises(SystemExit, match="--set knows"):
        start("drive", "--set", "dose=2")


def test_the_packages_of_the_engine(tmp_path, monkeypatch):
    """vLLM is installed only for a file or a field that names it"""
    for engine, want in (("auto", "requirements.txt"), ("cached", "requirements.txt"), ("vllm", "requirements-vllm.txt")):
        path, _ = notebook.pack(settings(engine=engine), str(tmp_path / f"{engine}.py"))
        spec = importlib.util.spec_from_file_location(engine, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        root, ran = m.unpack(str(tmp_path / engine)), []
        assert m.engine_in(os.path.join(root, m.CONFIG)) == engine
        monkeypatch.setattr(m.shutil, "which", lambda name: "/usr/bin/" + name)
        monkeypatch.setattr(m, "sh", lambda cmd, **_: ran.append(cmd) or 0)
        os.makedirs(tmp_path / engine / ("env_" + want.split(".")[0]))
        m.environment(str(tmp_path / engine), root, m.engine_in(os.path.join(root, m.CONFIG)), [])
        assert ran[-1][-1].endswith("/" + want), ran


def test_a_missing_file_is_not_left_out_without_a_word(tmp_path):
    for more in (dict(own_directions={"mine": {"file": "nowhere.npz"}}), dict(directions="nowhere.npz"), dict(more_directions=["nowhere.npz"])):
        for write, name in ((notebook.pack, "p.py"), (notebook.write, "n.ipynb")):
            with pytest.raises(ValueError, match="nowhere.npz is named in the settings and does not exist, so nothing was written"):
                write(settings(**more), str(tmp_path / name))
            assert not (tmp_path / name).exists()


def test_without_a_card_it_says_so(packed, tmp_path):
    if os.path.exists("/usr/bin/nvidia-smi"):
        pytest.skip("this machine has a card")
    r = subprocess.run([sys.executable, packed.__file__, "--work", str(tmp_path / "w")], capture_output=True, text=True)
    assert r.returncode != 0 and "no NVIDIA card" in r.stderr + r.stdout and "Traceback" not in r.stderr
