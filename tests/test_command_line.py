"""The real commands, each in a process of its own, with a tiny random model that lies in a folder: nothing is replaced. The agent's commands run
in the real sandbox of this machine. The model writes nonsense, so its messages are cut; what counts is that every step works."""

import json
import os
import re
import subprocess
import sys

import pytest
import tiny

from goalrule import notebook, sandbox, steps, work
from goalrule.config import ROOT, load
from goalrule.paths import at

ENV = {**os.environ, "HF_HUB_OFFLINE": "1", "GOALRULE_DEVICE": "cpu", "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1"}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    try:
        sandbox.start("auto", [])
    except sandbox.NoSandbox as e:
        pytest.skip(f"no sandbox on this machine: {e}")
    d = tmp_path_factory.mktemp("models") / "tiny-llama"
    tiny.model("llama").save_pretrained(d)
    tiny.tokenizer("llama3_1").save_pretrained(d)
    return str(d)


def call(args, cwd=ROOT, first=(sys.executable, "-m", "goalrule")):
    r = subprocess.run([*first, *args], cwd=cwd, env=ENV, capture_output=True, text=True, timeout=1500)
    return r.returncode, r.stdout + r.stderr


def test_smoke_then_check_run_table_read(folder, tmp_path):
    out = str(tmp_path / "out")
    code, said = call(["smoke", "--model", folder, "--engine", "transformers", "--dtype", "float32", "--out", out])
    assert code == 0, said[-3000:]
    for x in ("engine: transformers", "read point: the last token of the prompt", "PUSHED", "5 spoiled pushes were noticed", "every new word is pushed", "smoke test passed"):
        assert x in said, x
    rows = work.read_runs(out)
    assert len(rows) == 12 and len({r["key"] for r in rows}) == 12 and all((r["pushed"] > 0) == (r["setting"] != "none") for r in rows)
    about = json.load(open(os.path.join(out, "about.json")))
    assert about["about"]["copy"] == "fp32" and about["about"]["versions"]["torch"] and about["direction_files"]

    code, again = call(["smoke", "--model", folder, "--engine", "transformers", "--dtype", "float32", "--out", out])
    assert code == 0 and "12 are there already" in again and work.read_runs(out) == rows

    code, table = call(["table", "--out", out])
    assert code == 0 and "random_like_rule" in table and "automatic" in table.lower()
    code, text = call(["read", "--out", out])
    assert code == 0 and os.path.exists(os.path.join(out, "reading", "key.json")), text

    code, no = call(["run", "--model", folder, "--dtype", "bfloat16", "--engine", "transformers", "--directions", os.path.join(out, "directions", "goal_rule.npz"), "--out", str(tmp_path / "o2")])
    assert code == 1 and re.search(r"STOPPED: .*built on the copy fp32.*asks for bf16.*goalrule directions --model", no, re.S), no[-1500:]


def test_the_packed_file_does_the_same(folder, tmp_path):
    C = load(at("configs", "any_model.yaml"), model={"id": folder, "dtype": "float32", "quantization": "none"}, engine="transformers", out=str(tmp_path / "packed"))
    path, _ = notebook.pack(C, str(tmp_path / "p.py"), "smoke")
    args = ["--work", str(tmp_path / "w"), "--save", str(tmp_path / "drive"), "--python", sys.executable]
    code, said = call(args, tmp_path, (sys.executable, path))
    assert code == 0 and "smoke test passed" in said, said[-3000:]
    (saved,) = os.listdir(tmp_path / "drive")
    kept = work.read_runs(tmp_path / "drive" / saved)
    assert len(kept) == 12
    code, said = call(["--work", str(tmp_path / "another machine"), *args[2:]], tmp_path, (sys.executable, path))  # the first machine is gone
    assert code == 0 and "were taken from" in said and "12 are there already" in said, said[-3000:]
    assert work.read_runs(tmp_path / "drive" / saved) == kept and steps.table(str(tmp_path / "drive" / saved))
