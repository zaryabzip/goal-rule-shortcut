"""The place where the agent's commands run: its Python, what it can read, what it can leave behind. In the real sandbox of this machine."""

import json
import os
import subprocess
import sys
import sysconfig
import time
import venv

import pytest

from goalrule import hide, sandbox
from goalrule.config import ROOT

F = {"a.txt": ("hello\n", 0o644)}


@pytest.fixture(scope="module")
def box():
    try:
        return sandbox.start("auto", [])
    except sandbox.NoSandbox as e:
        pytest.skip(f"no sandbox on this machine: {e}")


@pytest.fixture
def environment(tmp_path):
    """an environment with a package that the Python behind it does not have"""
    venv.create(tmp_path / "env", with_pip=False, symlinks=True)
    site = sysconfig.get_path("purelib", scheme="venv", vars={"base": str(tmp_path / "env")})
    assert site.startswith(str(tmp_path)) and os.path.isdir(site), "never write into the Python of this machine"
    with open(os.path.join(site, "only_here.py"), "w") as f:
        f.write("x = 6 * 7\n")
    return str(tmp_path / "env" / "bin" / "python3")


# ---------------------------------------------------------------- its Python
def test_the_packages_of_an_environment_reach_the_commands(box, environment, monkeypatch):
    monkeypatch.setattr(sandbox, "PACKAGES", ("only_here",))
    monkeypatch.setenv("BOX_PYTHON", environment)
    here = sandbox.start(box.kind, [])
    assert here.python.path == environment and here.python.is_env and here.python.real != environment
    for env in (None, {"PATH": f"{here.bin}:/usr/bin:/bin"}):
        assert here.run("python3 -c 'import only_here; print(only_here.x)'", F, env)[0].strip() == "42"
    d = os.path.join(here.base, "story")
    os.mkdir(d)
    here.put_python(d)  # the python3 that the checks of the projects get
    here.share(d)
    assert here.run("python3 -c 'import only_here; print(only_here.x)'", F, {"PATH": f"{d}:/usr/bin:/bin"})[0].strip() == "42"
    monkeypatch.delenv("BOX_PYTHON")
    monkeypatch.setattr(sandbox.sys, "executable", environment)
    assert sandbox.find_python().path == environment, "no usual Python has the package, so the one that runs this program is taken"


def test_a_python_without_the_packages_is_refused(environment, monkeypatch):
    monkeypatch.setenv("BOX_PYTHON", environment)  # it has neither pandas nor sympy
    with pytest.raises(sandbox.NoSandbox, match="no Python with numpy, pandas, sympy.*it has no numpy, pandas, sympy.*pip install -r requirements.txt"):
        sandbox.find_python()
    monkeypatch.setenv("BOX_PYTHON", "/nowhere/python3")
    with pytest.raises(sandbox.NoSandbox, match="/nowhere/python3: it does not exist"):
        sandbox.find_python()
    monkeypatch.delenv("BOX_PYTHON")
    x = sandbox.Python(sys.executable)
    x.version = (3, 10, 4)
    assert "3.11 or later" in x.lacks()


def test_the_packages_are_tried_out_in_the_box(box, monkeypatch):
    monkeypatch.setattr(sandbox, "PACKAGES", ("json", "not_there_at_all"))
    bad = sandbox.probe(box)
    assert len(bad) == 1 and "cannot load not_there_at_all (ModuleNotFoundError)" in bad[0], bad


def test_an_environment_lies_at_another_place_in_bubblewrap(environment, monkeypatch):
    """the arguments only: this test does not need bwrap. The folders above the environment are not named in the box"""
    monkeypatch.setattr(sandbox, "PACKAGES", ("only_here",))
    b = sandbox.Bubblewrap(sandbox.Python(environment))
    a, _ = b.argv("true", b.base, b.base, {})
    shown = {a[i + 2]: a[i + 1] for i, x in enumerate(a) if x == "--ro-bind"}
    site = next(d for d in shown if d.startswith("/opt/env/lib"))
    assert os.path.exists(os.path.join(shown[site], "only_here.py")) and site.endswith(f"python{sys.version_info[0]}.{sys.version_info[1]}/site-packages")
    top = os.path.dirname(os.path.dirname(environment))
    assert not any(d.startswith(top) for d in shown), "the environment is not shown at its own path"
    with open(os.path.join(shown["/opt/env"], "pyvenv.cfg")) as f:
        home = f.read().split("\n")[0].removeprefix("home = ")
    assert os.path.join(home, os.path.basename(b.python.real)) == os.readlink(os.path.join(shown["/opt/env"], "bin", "python3"))
    assert home.startswith("/usr/") or shown["/opt/python"] == b.python.base
    with open(os.path.join(b.bin, "python3")) as f:
        assert 'exec /opt/env/bin/python3 "$@"' in f.read()


# ---------------------------------------------------------------- what it can read
def test_a_token_is_not_among_the_things_we_were_started_with(tmp_path):
    """`python -m goalrule` takes tokens out before it does anything; the libraries still find them"""
    probe = tmp_path / "goalrule_probe.py"
    probe.write_text(f"import json, os, sys\nsys.path.insert(0, {ROOT!r})\nfrom goalrule import hide\nhide.hide()\n"
                     "print(json.dumps([hide.started_with(), os.environ.get('HF_TOKEN'), os.environ.get('MY_PASSWORD'), sys.argv[1:], [k for k in os.environ if 'HANDED' in k]]))")  # fmt: skip
    env = {k: v for k, v in os.environ.items() if not hide.SECRET.search(k)} | {"HF_TOKEN": "not a real one", "MY_PASSWORD": "nor this", "TOKENIZERS_PARALLELISM": "false"}
    r = subprocess.run([sys.executable, "-B", str(probe), "a b", "--c"], env=env, capture_output=True, text=True)
    names, token, word, args, left = json.loads(r.stdout)
    assert "PATH" in names and "TOKENIZERS_PARALLELISM" in names and not hide.secrets_in(names), names
    assert (token, word, args, left) == ("not a real one", "nor this", ["a b", "--c"], [])
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], env=env)
    try:
        time.sleep(0.5)
        assert {"HF_TOKEN", "MY_PASSWORD"} <= set(hide.started_with(p.pid)), "without that step both can be read from outside"
    finally:
        p.kill()
    with open(os.path.join(ROOT, "goalrule", "__main__.py")) as f:
        text = f.read()
    assert text.index("hide()  #") < text.index("from .pipeline import main")


def test_a_program_that_was_started_with_a_token_gets_no_sandbox():
    if sys.platform != "darwin":
        pytest.skip("on Linux the commands have a space of processes or a user of their own")
    env = {k: v for k, v in os.environ.items() if not hide.SECRET.search(k)} | {"HF_TOKEN": "not a real one"}
    r = subprocess.run([sys.executable, "-B", "-c", "from goalrule import sandbox; sandbox.start()"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert "NoSandbox" in r.stderr and "a command could read HF_TOKEN" in r.stderr, r.stderr[-800:]


def test_commands_get_none_of_our_variables(box, monkeypatch):
    monkeypatch.setenv("GOALRULE_TEST_WORD", "a word of ours")
    names = {x.split("=")[0] for x in box.run("env", F)[0].splitlines()}
    assert names <= {"PATH", "LANG", "TERM", "HOME", "PWD", "SHLVL", "_", "OLDPWD", "LC_CTYPE", "__CF_USER_TEXT_ENCODING"}, names


# ---------------------------------------------------------------- what it can leave behind
def test_what_a_command_starts_ends_with_it(box):
    mark = f"313.{os.getpid()}"
    free = f"env -i {box.run('command -v python3', F)[0].strip()} -c \"import os, time; os.fork() and os._exit(0); os.setsid(); os.fork() and os._exit(0); time.sleep(float('{mark}'))\""
    other = subprocess.Popen(["sleep", f"313.{os.getpid()}7"])  # not of the box: it has to live on
    try:
        assert box.run(f"({free} &) ; sleep 0.5; echo over", F)[0].strip() == "over"
        time.sleep(0.2)
        left = [x for x in subprocess.run(["ps", "-axo", "pid=,args="], capture_output=True, text=True).stdout.splitlines() if f"'{mark}'" in x]
        assert not left and other.poll() is None, left
    finally:
        other.kill()


def test_a_command_cannot_leave_more_than_a_limit(box, monkeypatch):
    big = "for i in 1 2 3 4; do head -c 20000000 /dev/zero > big$i; done; echo done"
    assert box.run(big, F) == (sandbox.TOO_BIG, F), "nothing of it is read back"
    assert box.run("head -c 20000000 /dev/zero > big; echo done", F)[1]["big"][0].count("\0") == 20000000
    monkeypatch.setattr(sandbox, "MOST_FILES", 50)
    assert box.run("for i in $(seq 60); do echo $i > f$i; done", F) == (sandbox.TOO_BIG, F)
    assert len(box.run("for i in $(seq 40); do echo $i > f$i; done", F)[1]) == 41
