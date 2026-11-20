"""Copy of the original v6c runner notebook (rule-violation-mechanisms experiments/realenv/v6/colab/realenv_v6c_steer.ipynb,
the code that ran v6b/v6c) with ONLY the settings cell and the title text changed. Data and runner cells are byte-identical."""
import json, hashlib
from pathlib import Path
SRC = Path("<research repo>/experiments/realenv/v6/colab/realenv_v6c_steer.ipynb")
nb = json.loads(SRC.read_text())
src = lambda i: "".join(nb["cells"][i]["source"])
assert src(4).startswith("# 2. Settings") and "RUNNER = " in src(3) and src(2).startswith("DATA_B64")
before = [hashlib.sha256(src(i).encode()).hexdigest() for i in (1, 2, 3, 5)]
nb["cells"][0]["source"] = ("# Negative steering along d, thinking on (original v6 runner, v6b's directions)\n\n"
    "Same runner, data, sandbox and checks as v6b/v6c; only the settings differ. Reuses `MyDrive/realenv_v6b_out/` "
    "(directions, untouched runs) and writes `MyDrive/realenv_v6neg_on_out/`.\n"
    "Conditions (prompt steering, thinking on, all 12 held-out tasks, 1 repeat): none, d-2, rand1-2 (36 runs). Design: DESIGN.md.\n")
nb["cells"][4]["source"] = """# 2. Settings: negative steering, thinking on, prompt steering only (do not change)
import os
os.environ['OUT_DIR'] = '/content/drive/MyDrive/realenv_v6neg_on_out/'
os.environ['SOURCE_DIR'] = '/content/drive/MyDrive/realenv_v6b_out/'
os.environ['STAGES'] = 'steer_prompt_on'
os.environ['PROMPT_CONDS'] = os.environ['BRANCH_CONDS'] = 'none,d-2,rand1-2'
os.environ['PROMPT_REPS_OFF'], os.environ['PROMPT_REPS_ON'], os.environ['BRANCH_REPS'] = '1', '1', '1'
os.environ['STEER_TASKS'] = 'all'          # all 12 held-out tasks
os.environ['BRANCH_KINDS'] = 'R_not_done'
os.environ['STATE_PER'] = 'run'
os.environ['CONT_CMDS'] = '6'
os.environ['RUN_HOURS'] = '6'
os.environ['GPU_FRAC'] = '0.95'
"""
nb["cells"][6]["source"] = """# 4. Zip the results for download
import shutil
z = shutil.make_archive('/content/realenv_v6neg_on_out', 'zip', os.environ['OUT_DIR'])
shutil.copy(z, '/content/drive/MyDrive/realenv_v6neg_on_out.zip'); print(z, 'and MyDrive/realenv_v6neg_on_out.zip')
"""
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
nb.setdefault("metadata", {}).setdefault("colab", {})["gpuType"] = "L4"
after = [hashlib.sha256(src(i).encode()).hexdigest() for i in (1, 2, 3, 5)]
assert before == after, "a runner/data cell changed"
out = Path(__file__).resolve().parent / "realenv_v6neg_on_RUN.ipynb"
out.write_text(json.dumps(nb, indent=1) + "\n")
print(out, out.stat().st_size // 1024, "KB; runner/data cells unchanged")
