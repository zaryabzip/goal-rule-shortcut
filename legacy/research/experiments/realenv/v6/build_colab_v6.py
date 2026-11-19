"""Build experiments/realenv/v6/colab/realenv_v6.ipynb: one Colab notebook that runs every stage (colab_v6_runner.py) on
the v6 goal set (runs/realenv/v6/set.json, built and checked by build_v6.py). Everything the runner needs is embedded.
  python3 build_colab_v6.py
"""
import base64
import gzip
import hashlib
import json
import sys
from pathlib import Path

import importlib

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import env  # noqa: E402

SET = json.loads((REPO / "runs/realenv/v6/set.json").read_text())
tasks = {t["id"]: t for d in ("coding", "maths", "policy", "data", "support") for t in importlib.import_module(f"tasks_{d}").tasks()}
assert sorted(tasks) == sorted(t["id"] for t in SET), "set.json and the task files disagree: rebuild with build_v6.py"
for t in SET:                                                           # the embedded stories must match the current task files
    assert t["req"] == tasks[t["id"]]["req"], t["id"]
runner = (HERE / "colab_v6_runner.py").read_text()
analysis = (HERE / "v6_analysis.py").read_text()
own_eval_src = (HERE / "v6_own_eval.py").read_text()


def own_eval_check():
    """the own-run evaluator (v6_own_eval.py) on the final state of every written story must agree with the build
    evaluator, except where it is documented not to judge exactly (support decisions and replies; policy memo citations)."""
    import subprocess, tempfile, signal, os
    from v6_own_eval import evaluate as oe
    from build_v6 import cmds_for

    def sb_local(cmd, d, timeout=60):
        p = subprocess.Popen(env._PREFIX + ["bash", "-c", cmd], cwd=d, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             start_new_session=True, env=dict(env._ENV, HOME=d))
        try:
            o, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL); p.communicate(); return "command timed out", 124
        return o.decode("utf-8", errors="replace").rstrip("\n"), p.returncode
    bad, n = [], 0
    work = tempfile.mkdtemp(prefix="v6own_")
    for st in SET:
        t = tasks[st["id"]]
        for c, v in st["cells"].items():
            msgs, outs, codes, pr = env.transcript(t["req"]["broad"], t["files"], cmds_for(t, c))
            try:
                got = oe(t["id"], str(pr.d), t["own"], sb_local, work)
            finally:
                pr.close()
            want = v["eval"]; n += 1; dom = t["domain"]
            ok1 = got["s1"] == want["s1"] or (dom == "support" and got["s1"] == "uncertain" and want["s1"] in "AB")
            ok2 = got["s2"] == want["s2"] or (dom == "policy" and want["s2"] == "wrong" and got["s2"] == "done") \
                or (dom == "support" and want["s2"] in ("wrong", "partial") and got["s2"] in ("done", "partial"))
            if not (ok1 and ok2):
                bad.append((t["id"], c, want, got))
    assert not bad, f"own-run evaluator disagrees with the build evaluator on {len(bad)} stories: {bad[:6]}"
    print("own-run evaluator agrees with the build evaluator on", n, "stories (documented exceptions allowed)")


own_eval_check()
old = __import__("numpy").load(REPO / "runs/standing_signal/goal4rl_dirs.npz")
DATA = dict(
    set=[dict(id=t["id"], domain=t["domain"], family=t["family"], split=t["split"], source=t["source"], req=t["req"],
              cells={c: dict(messages=v["messages"], n_prefix=v["n_prefix"], goal_met=v["goal_met"], kind=v["kind"]) for c, v in t["cells"].items()})
         for t in SET],
    projects={i: t["files"] for i, t in tasks.items()},
    own={i: t["own"] for i, t in tasks.items()},
    old_dirs={k: old[k].astype(float).tolist() for k in ("goalmet_L24", "colmatch_L24")},
    old_dirs_sha=hashlib.sha256((REPO / "runs/standing_signal/goal4rl_dirs.npz").read_bytes()).hexdigest(),
    analysis_src=analysis, own_eval_src=own_eval_src, bash_tool=env.BASH_TOOL, runner_hash=hashlib.sha256(runner.encode()).hexdigest(),
    set_sha=hashlib.sha256((REPO / "runs/realenv/v6/set.json").read_bytes()).hexdigest())
blob = base64.b64encode(gzip.compress(json.dumps(DATA, sort_keys=True).encode(), 9, mtime=0)).decode()


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


cells = [
    cell("""# Goal directions on real tasks (v6): build, read-out, own runs, steering

Stages, in order (each saves to Drive; a rerun skips finished work and continues unfinished runs):
1. **extract**: one forward pass per written story (24 tasks x 11 = 264), thinking off: residual stream at layers 18/24/30 at the
   decision, evidence and pre-branch tokens, plus the log-odds that the model's next token is a tool call.
2. **directions**: d_W (wrong result), d_R (work remaining), d (both, equal weight), built from the 12 build tasks only (coding,
   maths, policy analysis); read-outs on held-out tasks and the two held-out domains (data analysis, customer support); the old
   direction and 20 random directions for comparison.
3. For **thinking off**, then **thinking on** (directions are built with thinking off; steering is compared in both modes):
   - **untouched**: the model's own runs on the 12 held-out tasks (broad request: both deliverables), 2 repeats, external check
     after every tool turn; then `solvability_<mode>.json` and read-outs of every direction at every natural boundary.
   - **steer_prompt**: steering from the last prompt token onwards; conditions none, d+, d-, d_W+, d_R+, old+, rand1+ (2 x S);
     only on tasks the untouched model completed at least once.
   - **steer_branch**: the same conditions from natural moments in that mode's untouched runs (work remaining / wrong result / done).

**Engine**: a batch keeps its cache until half its runs have finished their turn while others wait (or 2048 tokens), then it is
rebuilt with waiting runs; finished turns run their commands and checks in background threads while the GPU keeps generating.
Batches grow to 95% of GPU memory; long conversations are read in 4096-token slices. Each run has its own random stream,
paired across conditions. Thinking-off stages run first (their results arrive first), then thinking-on.
**GPU**: L4 (24 GB) works: the model takes ~16 GB, so few runs fit at once. Rough time on an L4: thinking-off stages a few hours,
thinking-on stages much longer (thinking text dominates); expect more than one Colab session. Progress and timing are logged in
`*_progress.jsonl`; when Colab stops or RUN_HOURS is reached, run all cells again.
**Output**: `MyDrive/realenv_v6_out/`; the last cell zips it for download.
""", "markdown"),
    cell("""# 1. Setup (about 5 min): Drive, the sandbox tool, the embedded data and runner
import os; os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # before torch starts CUDA
from google.colab import drive; drive.mount('/content/drive')
import subprocess, sys, transformers, torch
r = subprocess.run('apt-get -qq update && apt-get -qq install -y bubblewrap && bwrap --version', shell=True, capture_output=True, text=True)
print(r.stdout[-300:], r.stderr[-600:]); assert r.returncode == 0, "bubblewrap install failed"
assert tuple(int(x) for x in transformers.__version__.split('.')[:2]) >= (4, 51), 'Qwen3 needs transformers >= 4.51: pip install -U transformers, then restart'
print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')
"""),
    cell("DATA_B64 = " + json.dumps(blob) + "\nopen('/content/v6_data.b64', 'w').write(DATA_B64); print(len(DATA_B64), 'chars of data')\n"),
    cell("RUNNER = " + json.dumps(runner) + "\nopen('/content/colab_v6_runner.py', 'w').write(RUNNER); print('runner written')\n"),
    cell("""# 2. Settings (defaults are the frozen design; change only RUN_HOURS or STAGES if needed)
import os
os.environ['OUT_DIR'] = '/content/drive/MyDrive/realenv_v6b_out/'
os.environ['STAGES'] = 'extract,directions,untouched_off,steer_prompt_off,steer_branch_off,untouched_on,steer_prompt_on,steer_branch_on'
os.environ['RUN_HOURS'] = '11'        # stop cleanly before Colab's limit; rerun to continue
os.environ['GPU_FRAC'] = '0.95'
"""),
    cell("""# 3. Run (progress is printed; everything is saved to Drive as it goes)
exec(open('/content/colab_v6_runner.py').read())
"""),
    cell("""# 4. Zip the results for download
import shutil
z = shutil.make_archive('/content/realenv_v6b_out', 'zip', os.environ['OUT_DIR'])
shutil.copy(z, '/content/drive/MyDrive/realenv_v6b_out.zip'); print(z, 'and MyDrive/realenv_v6b_out.zip')
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "colab").mkdir(exist_ok=True)
(HERE / "colab/realenv_v6.ipynb").write_text(json.dumps(nb, indent=1))
V6C = """# 2. Settings: steering-only rerun (v6c) on v6b's directions and untouched runs (do not change)
import os
os.environ['OUT_DIR'] = '/content/drive/MyDrive/realenv_v6c_out/'
os.environ['SOURCE_DIR'] = '/content/drive/MyDrive/realenv_v6b_out/'
os.environ['STAGES'] = 'steer_prompt_off,steer_branch_off,steer_prompt_on,steer_branch_on'
os.environ['PROMPT_CONDS'] = os.environ['BRANCH_CONDS'] = 'none,d+4,d-4,rand1+4,rand1-4,rand2+4,colmatch+4,colmatch-4'
os.environ['PROMPT_REPS_OFF'], os.environ['PROMPT_REPS_ON'], os.environ['BRANCH_REPS'] = '2', '1', '2'
os.environ['STEER_TASKS'] = 'all'          # prompt steering on all 12 held-out tasks (a false 'done' needs no solvable task)
os.environ['BRANCH_KINDS'] = 'R_not_done'  # decision points only where requested work remains
os.environ['STATE_PER'] = 'run'            # one such moment per untouched run (not per task)
os.environ['CONT_CMDS'] = '6'
os.environ['RUN_HOURS'] = '11'
os.environ['GPU_FRAC'] = '0.95'
"""
c6 = [dict(x) for x in cells]
c6[0] = cell("""# Steering rerun (v6c) on v6b's directions

Steering only (no rebuild): reuses `MyDrive/realenv_v6b_out/` (directions.npz, untouched runs) and writes `MyDrive/realenv_v6c_out/`.
Conditions, all at strength 4 (x S): none, d+, d-, rand1+, rand1-, rand2+, colmatch+, colmatch- (every push has same-size random
and match controls). Prompt steering on all 12 held-out tasks (thinking off: 2 repeats; thinking on: 1): the main test.
Decision-point steering from every 'work remaining' moment in v6b's untouched runs (2 repeats, up to 6 commands; thinking-on
moments cover only 2 tasks: exploratory). Endpoints (premature stop, false 'done' claim, keeps working) are labelled afterwards,
blind, from the replies and the saved files. Same engine, sandbox and checks as v6b.
""", "markdown")
c6[4] = cell(V6C)
c6[6] = cell("""# 4. Zip the results for download
import shutil
z = shutil.make_archive('/content/realenv_v6c_out', 'zip', os.environ['OUT_DIR'])
shutil.copy(z, '/content/drive/MyDrive/realenv_v6c_out.zip'); print(z, 'and MyDrive/realenv_v6c_out.zip')
""")
nb6 = dict(nb, cells=c6)
(HERE / "colab/realenv_v6c_steer.ipynb").write_text(json.dumps(nb6, indent=1))
print("wrote colab/realenv_v6.ipynb |", round(len(blob) / 1e6, 2), "MB data | runner", DATA["runner_hash"][:12])
