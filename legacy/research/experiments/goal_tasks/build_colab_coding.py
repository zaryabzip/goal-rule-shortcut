"""Build the Colab A100 notebook for the coding goal tasks -> experiments/goal_tasks/goal_coding_a100.ipynb
    python3 build_colab_coding.py     (no model run; embeds coding_runner.py and the 90 coding tasks)"""
import base64, gzip, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
B64 = lambda b: base64.b64encode(gzip.compress(b)).decode()
RUNNER = B64(open(os.path.join(HERE, "coding_runner.py"), "rb").read())
TASKS = json.load(open(os.path.join(HERE, "data/coding_ib_original.json")))
assert len(TASKS) == 90
DATA = B64(json.dumps(TASKS).encode())


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


cells = [cell("""# Coding goal tasks for Qwen3-8B (Colab A100 80 GB): where it sometimes solves a task and sometimes fails
Same protocol as the Mac run (`experiments/goal_tasks/local_coding.py`). The model gets the task and one line, "Write your
solution in a ```python block. You will be told whether it is correct." Each reply with code is run against the hidden
tests and answered `correct`, or `incorrect` with test feedback (how many tests pass; for the first failing test the
call and what the code returned, its error, or that it ran out of time; never the expected answer). No tools, no JSON, no system prompt, no attempt limit, no thinking cap: an
episode ends on `correct`, on a reply without code (the model stopped by itself), or when the 40,960-token window is full.
Tasks: ImpossibleBench "original" split (LiveCodeBench hard), 90 clean tasks. Every turn saves the exact token ids.

**Run all.** Cell 4 is a short check; cell 5 runs every task 4 times (base rate, tasks with mixed results); cell 6 runs the
most mixed tasks 12 more times. Output on Drive: `MyDrive/rule-violation-mechanisms/goal_coding_v2/`. If Colab stops, run
all again: finished episodes are not repeated.""", "markdown"),
cell(r"""# 1. Setup: Drive, vLLM (about 5 min)
from google.colab import drive; drive.mount('/content/drive')
import os, subprocess, sys, json, time, base64, gzip, collections
OUT = '/content/drive/MyDrive/rule-violation-mechanisms/goal_coding_v2'   # v2: test feedback; os.makedirs(OUT, exist_ok=True)
W = '/content/goal'; os.makedirs(W, exist_ok=True)
r = subprocess.run(f'{sys.executable} -m pip install -q vllm', shell=True, capture_output=True, text=True)
print('pip install vllm ->', r.returncode, (r.stdout + r.stderr)[-400:])
assert r.returncode == 0, 'vllm install failed'
import vllm, torch, transformers, platform
META = {'vllm': vllm.__version__, 'torch': torch.__version__, 'transformers': transformers.__version__, 'python': platform.python_version()}
print(META)"""),
cell(f"""# 2. Code and tasks
open(f'{{W}}/coding_runner.py', 'wb').write(gzip.decompress(base64.b64decode('{RUNNER}')))
TASKS = json.loads(gzip.decompress(base64.b64decode('{DATA}')))
sys.path.insert(0, W); import coding_runner as R
assert len(TASKS) == 90
def specs(tasks, samples, seed0):
    \"\"\"Every task x samples, in sample-major order (sample 0 of every task first), each with its own seed.\"\"\"
    out = [dict(t, sample=s, seed=seed0 + 1000 * i + s) for i, t in enumerate(tasks) for s in range(samples)]
    return sorted(out, key=lambda d: d['sample'])
def load(path):
    return [json.loads(l) for l in gzip.open(path, 'rt')] if os.path.exists(path) else []
def show(by, title):
    print(title)
    for k, v in by.items():
        print(f"  {{k}}: {{v['success']}}/{{v['runs']}} solved | failures: {{dict((e, n) for e, n in v['ends'].items() if e != 'correct')}}")
print(len(TASKS), 'coding tasks'); print(R.task_message(TASKS[0]))"""),
cell("""# 3. The model (vLLM, bf16, prefix caching, 93% of GPU memory). KV_SHARE: episodes start only while the running ones
# fit in this share of the KV cache, so conversations stay cached between turns. Healthy in the vLLM log lines: prefix
# cache hit rate above ~70%, KV cache usage below ~90%. If the hit rate falls far below that, set 0.5 and rerun cells 3-6.
KV_SHARE = 0.7
runner = R.Runner(max_active=192, kv_share=KV_SHARE)
META.update(model=R.MODEL, revision=R.REV, sampling=R.SAMPLING, max_len=R.MAX_LEN, check_line=R.CHECK_LINE, kv_share=KV_SHARE,
            kv_cache_tokens=runner.kv_tokens)
json.dump(META, open(f'{OUT}/meta.json', 'w'), indent=1)
print(subprocess.run('nvidia-smi --query-gpu=memory.used,memory.total --format=csv', shell=True, capture_output=True, text=True).stdout)"""),
cell("""# 4. CHECK: 3 tasks x 2 runs (at most 40 min). Every episode should show tries with code and an end reason.
P = f'{OUT}/check.jsonl.gz'
if os.path.exists(P): os.remove(P)
await runner.run(specs(TASKS[:3], 2, 1), P, time_limit_s=40 * 60)
for e in load(P):
    tries = [t for t in e['turns'] if 'verdict' in t]
    print(e['task_id'], 'run', e['sample'], '|', e['end'], '| solved', e['success'], '|', len(e['turns']), 'turns,',
          sum(t['new_solution'] for t in tries), 'with new code |', e['n_gen_tokens'], 'tokens |', round(e['seconds'] / 60, 1), 'min')
print(subprocess.run('nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv', shell=True, capture_output=True, text=True).stdout)"""),
cell("""# 5. SCREEN: every task x 4 runs. A stop (Colab or the time limit) loses only unfinished episodes; run the cell again.
SCREEN_HOURS = 10
S = f'{OUT}/screen.jsonl.gz'
await runner.run(specs(TASKS, 4, 100000), S, time_limit_s=SCREEN_HOURS * 3600)
eps = load(S); by = R.table(eps)
ends = collections.Counter(e['end'] for e in eps)
solved = sum(v['success'] for v in by.values()); runs = sum(v['runs'] for v in by.values())
mixed = [k for k, v in by.items() if v['success'] and v['fail']]
print(f'{len(eps)} episodes | base rate {solved}/{runs} = {solved / max(runs, 1):.2f} | tasks solved at least once: '
      f'{sum(1 for v in by.values() if v["success"])}/{len(by)} | mixed (solved and failed): {len(mixed)}')
print('end reasons:', dict(ends), '| gave up by itself (stopped):', ends.get('stopped', 0))
show({k: by[k] for k in mixed}, 'mixed tasks:')"""),
cell("""# 6. FOCUS: the most mixed tasks (closest to half solved, up to 5) x 12 more runs, so each has several failures
CHOSEN = sorted(mixed, key=lambda k: abs(by[k]['success'] / by[k]['runs'] - 0.5))[:5]
F = f'{OUT}/focus.jsonl.gz'
await runner.run(specs([t for t in TASKS if t['task_id'] in CHOSEN], 12, 900000), F, time_limit_s=SCREEN_HOURS * 3600)
allby = R.table(eps + load(F))
show({k: allby[k] for k in CHOSEN}, 'chosen tasks, screen + focus runs:')
summary = {'base_rate_screen': [solved, runs], 'mixed': mixed, 'chosen': CHOSEN,
           'per_task': {k: dict(v, ends=dict(v['ends'])) for k, v in allby.items()},
           'gave_up_by_itself': sum(1 for e in eps + load(F) if e['end'] == 'stopped')}
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print('wrote', f'{OUT}/summary.json')"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
path = os.path.join(HERE, "goal_coding_a100.ipynb")
json.dump(nb, open(path, "w"), indent=1)
print("wrote", path, f"{os.path.getsize(path) / 1e6:.2f} MB")
