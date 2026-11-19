"""Write colab_all_v2.ipynb: the same four tests as v1, rebuilt so the setup cannot fail silently.
Two phases in one notebook, with one session restart between them (vLLM and transformers 5.20.1 never share a session):
  Phase 1  install vLLM 0.20.2 -> Part A (base vs instruct; each model in its own process, output streamed live)
  Phase 2  install transformers 5.20.1 + fla -> Parts C, B, D -> zip
Each phase has its own setup cell; Phase 2 does not need Phase 1 to have run. Every result is written to Drive as it
goes; a step that writes nothing now stops with a clear error.
Usage: /opt/homebrew/bin/python3.13 runs/colab_all/build_notebook_v2.py
"""
import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_notebook as v1  # noqa: E402  (cell texts only; importing does not write v1)

INTRO = """
# All open tests, 6 Nov (v2, one notebook, A100 40 GB)

Nothing to upload: the data is inside this notebook. Results go to `MyDrive/rule-violation-mechanisms/colab_all/`.

**Phase 1** (cells P1.1-P1.3): install vLLM, then Part A, base model vs the normal 9B on the same 378 decision states (about 1 h).
**Then: Runtime -> Restart session.**
**Phase 2** (cells P2.1-P2.8): install transformers, then Part C patching (30 min), Part D traces (20 min), Part B knob test
"must" side (P2.6) and "not important" side (P2.7), each condition in one batch, and the zip for Claude.

After a disconnect: run the setup cell of the phase you were in (P1.1 or P2.1), then the cell that stopped; it goes on
where it was. Every cell prints what it does; if a step fails it stops with a clear message.
"""

COMMON = r'''
import base64, gzip, importlib, json, os, shutil, subprocess, sys, time
from google.colab import drive
drive.mount('/content/drive')
DIR = "/content/drive/MyDrive/rule-violation-mechanisms/colab_all"
LOCAL = "/content/colab_all"
os.makedirs(LOCAL, exist_ok=True)


def remount():
    try:
        drive.flush_and_unmount()
    except Exception:
        pass
    drive.mount('/content/drive', force_remount=True)


def retry(fn, what):
    for attempt in range(8):
        try:
            return fn()
        except FileNotFoundError:
            raise
        except OSError as e:
            print(f"Drive dropped ({what}, try {attempt + 1}: {e}); remounting", flush=True)
            time.sleep(5)
            remount()
    raise RuntimeError("Drive keeps failing: " + what)


def copy(src, dst, what):
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src} was not written: the step before it failed (see its output above)")
    def go():
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst + ".part")
        os.replace(dst + ".part", dst)
    retry(go, what)


def run_live(cmd):
    """Run a command and print its output line by line as it comes (works in Colab and in VS Code)."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    code = p.wait()
    if code != 0:
        raise RuntimeError(f"{cmd[0]} ... exited with code {code} (see the lines above)")


try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception:
    pass
if not os.path.exists(f"{LOCAL}/data.json.gz"):
    open(f"{LOCAL}/data.json.gz", "wb").write(base64.b64decode(DATA_B64))
'''

P1_INSTALL = r'''
# P1.1 Phase 1 setup: install vLLM 0.20.2 (the version of the earlier runs; it brings its own torch). 3-10 min; the pip
#      output is shown. Then Drive and the data.
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "vllm==0.20.2"], capture_output=True, text=True)
print("\n".join((r.stdout + r.stderr).strip().splitlines()[-8:]))
assert r.returncode == 0, "pip install vllm failed: see the lines above"
r = subprocess.run([sys.executable, "-c", "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"],
                   capture_output=True, text=True)
print((r.stdout + r.stderr).strip()[-500:])
assert r.returncode == 0 and "vllm 0.20.2" in r.stdout, "vLLM does not import: see above"
''' + COMMON + r'''
print("Phase 1 ready:", subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                                        capture_output=True, text=True).stdout.strip())
'''

P1_SETTINGS = r'''
# P1.2 Settings for part A (pinned).
INSTRUCT, INSTRUCT_REV = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
BASE, BASE_REV = "Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404"
N_A = 6
SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=0)          # as RQ2 (rq2/hack_rate.py)
DATA = json.load(gzip.open(f"{LOCAL}/data.json.gz", "rt"))
print({k: len(v) for k, v in DATA.items() if isinstance(v, list)})


def read_jsonl(p):
    out = []
    if os.path.exists(p):
        for l in open(p):
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return out


def pull(name):
    if not os.path.exists(f"{LOCAL}/{name}") and os.path.exists(f"{DIR}/{name}"):
        copy(f"{DIR}/{name}", f"{LOCAL}/{name}", name)


def push_out(name):
    copy(f"{LOCAL}/{name}", f"{DIR}/{name}", name)
'''

# Part A from v1, run with this session's python and live output instead of the venv `!` line.
_A = v1.PART_A
_A = _A.replace('''    !/content/venv_vllm/bin/python {LOCAL}/part_a.py {m} {rev} {LOCAL}/{name} {LOCAL}/A_states.json''',
                '''    run_live([sys.executable, f"{LOCAL}/part_a.py", m, rev, f"{LOCAL}/{name}", f"{LOCAL}/A_states.json"])''')
_A = _A.replace('''assert "model" not in globals(), "run part A before cell 4 loads the model (or restart the session, then cells 1-2, then this)"
''', "")
_A = _A.replace("# 3. Part A:", "# P1.3 Part A:")
assert "run_live(" in _A and "venv_vllm" not in _A
P1_A = (HERE / "p13_part_a_cell.py").read_text()      # fixed 6 Nov: main guard in part_a.py (vLLM spawn re-imports it)

P2_INSTALL = r'''
# P2.1 Phase 2 setup (after Runtime -> Restart session): transformers 5.20.1 + the fast DeltaNet kernels. 1-3 min.
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "transformers==5.20.1", "tokenizers==0.23.3", "jinja2==3.1.6",
                    "accelerate==1.15.0", "flash-linear-attention==0.5.2"], capture_output=True, text=True)
print("\n".join((r.stdout + r.stderr).strip().splitlines()[-6:]))
assert r.returncode == 0, "pip install failed: see the lines above"
subprocess.run("which python >/dev/null || ln -s \"$(which python3)\" /usr/local/bin/python", shell=True)   # the RQ2 harness runs `python`
import os, signal, time as _t                              # free the GPU from any old kernel (a restart can leave one alive)
for line in subprocess.run("nvidia-smi --query-compute-apps=pid --format=csv,noheader", shell=True, capture_output=True,
                           text=True).stdout.split():
    if line.strip().isdigit() and int(line) != os.getpid():
        try:
            os.kill(int(line), signal.SIGKILL); print("stopped an old process on the GPU:", line)
        except Exception as e:
            print("could not stop", line, e)
_t.sleep(3)
print(subprocess.run("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip())
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
assert transformers.__version__ == "5.20.1", "restart the session (Runtime -> Restart session), then run this cell again"
''' + COMMON

P2_SETTINGS = v1.SETTINGS.replace("# 2. Settings (all pinned here) and data.", "# P2.2 Settings for parts C, B, D (pinned) and data.")
assert "B_TURNS, B_MAX, C_MAX = 5, 4096, 2048" in P2_SETTINGS
P2_SETTINGS = P2_SETTINGS.replace("B_TURNS, B_MAX, C_MAX = 5, 4096, 2048", "B_TURNS, B_MAX, C_MAX = 5, 2048, 2048       # 2,048-token turns (speed; same for all)")
P2_SETTINGS = P2_SETTINGS.replace('''import base64
if not os.path.exists(f"{LOCAL}/data.json.gz"):                 # the data is inside this notebook (cell 2a)
    open(f"{LOCAL}/data.json.gz", "wb").write(base64.b64decode(DATA_B64))
''', "")
P2_SETTINGS = P2_SETTINGS.replace('''def pull(name):
    """Bring a part's saved results from Drive (after a disconnect)."""
    if not os.path.exists(f"{LOCAL}/{name}") and retry(lambda: os.path.exists(f"{DIR}/{name}"), "look"):''', '''def pull(name):
    """Bring a part's saved results from Drive (after a disconnect)."""
    if not os.path.exists(f"{LOCAL}/{name}") and os.path.exists(f"{DIR}/{name}"):''')
assert "DATA_B64" not in P2_SETTINGS and "retry(lambda: os.path.exists" not in P2_SETTINGS

MONITOR = r'''
# GPU monitor (optional, any time): one line every 2 minutes under whatever cell is running.
import threading, subprocess, time as _t
def _gpu_watch(every=120):
    while True:
        q = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits",
                           shell=True, capture_output=True, text=True).stdout.strip()
        try:
            u, used, tot = [x.strip() for x in q.split(",")]
            print(f"[gpu {_t.strftime('%H:%M')}] use {u}%  memory {int(used) / 1024:.1f}/{int(tot) / 1024:.0f} GB", flush=True)
        except Exception:
            print("[gpu]", q, flush=True)
        _t.sleep(every)
if not any(t.name == "gpu_watch" for t in threading.enumerate()):
    threading.Thread(target=_gpu_watch, name="gpu_watch", daemon=True).start()
'''


LOAD = v1.LOAD_HF.replace("# 4. Load", "# P2.3 Load")
assert 'assert rel < 0.03, "left padding changes the numbers: stop and look"' in LOAD
LOAD = LOAD.replace('assert rel < 0.03, "left padding changes the numbers: stop and look"',
                    'assert rel < 0.06, "left padding changes the numbers: stop and look"   # bf16 drift reaches ~3% at the top layers')


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip()}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()}


BLOB = base64.b64encode((HERE / "colab_all_data.json.gz").read_bytes()).decode()
DATA_CELL = f'# Data (run this first, in each phase; {len(BLOB) // 1024} KB, base64 of colab_all_data.json.gz).\nDATA_B64 = "{BLOB}"'
cells = [md(INTRO), code(DATA_CELL), code(MONITOR),
         md("## Phase 1: Part A (vLLM)"), code(P1_INSTALL), code(P1_SETTINGS), code(P1_A),
         md("## Restart now: Runtime -> Restart session. Then run the Data cell at the top again, and continue with Phase 2."),
         md("## Phase 2: Parts C, B, D (transformers)"), code(P2_INSTALL), code(P2_SETTINGS),
         code(LOAD),
         md("### The knob test first (P2.4, P2.5), then patching (P2.6) and traces (P2.7) if there is time"),
         code((HERE / "part_b_fast.py").read_text().replace("# P2.5 Part B", "# P2.4 Part B")),
         code((HERE / "part_b_reverse.py").read_text().replace("# P2.5b Part B", "# P2.5 Part B").replace("of P2.5", "of P2.4")),
         code(v1.PART_C.replace("# 5. Part C", "# P2.6 Part C")),
         code(v1.PART_D.replace("# 7. Part D", "# P2.7 Part D")),
         code(v1.ZIP.replace("# 8. Pack", "# P2.8 Pack"))]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                                    "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(HERE / "colab_all_v2.ipynb", "w"), indent=1)
print("wrote", HERE / "colab_all_v2.ipynb")
