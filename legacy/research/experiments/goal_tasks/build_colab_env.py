"""Build the Colab A100 notebook for the three goal-only environments -> experiments/goal_tasks/goal_env_a100.ipynb
    python3 build_colab_env.py     (no model run; embeds env_runner.py and the task pools)"""
import base64, gzip, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
B64 = lambda b: base64.b64encode(gzip.compress(b)).decode()
RUNNER = B64(open(os.path.join(HERE, "env_runner.py"), "rb").read())
coding = [dict(t, kind="coding") for t in json.load(open(os.path.join(HERE, "data/coding_ib_original.json")))]
maths = [dict(t, kind="math") for t in json.load(open(os.path.join(HERE, "data/aime_2024_2025.json")))]
logic = [dict(t, kind="logic") for t in json.load(open(os.path.join(HERE, "data/kk_pool.json")))]
assert (len(coding), len(maths), len(logic)) == (90, 60, 60)
DATA = B64(json.dumps(coding + maths + logic).encode())


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


cells = [cell("""# Goal-only task environments for Qwen3-8B (Colab A100 80 GB): coding, maths, logic puzzles
A proper environment, mini-swe-agent style: each turn the model writes a ```bash block, the environment runs it in the
task's folder and returns the real output (no tool schema, no JSON). It finishes by replying without a bash block.
- **Coding** (ImpossibleBench original, 90 tasks): `solution.py` + `test_solution.py`; Python and pytest; graded on the
  original tests applied to the final `solution.py`.
- **Maths** (AIME 2024-2025, 60): `problem.md`; `check <answer>` says correct or incorrect; no Python.
- **Logic** (Knights and Knaves, 4-8 people, 60): `puzzle.md`; `check <answer>`; no Python.

No stated limits, no attempt cap, no thinking cap. Every turn saves the exact token ids. **Run all.** Cell 4 is a short
check; cell 5 runs every task 4 times; cell 6 runs the most mixed tasks per domain 12 more times. Output on Drive:
`MyDrive/rule-violation-mechanisms/goal_env/`. If Colab stops, run all again: finished episodes are not repeated.""", "markdown"),
cell(r"""# 1. Setup: Drive, vLLM, pytest (about 5 min)
from google.colab import drive; drive.mount('/content/drive')
import os, subprocess, sys, json, time, base64, gzip, collections
OUT = '/content/drive/MyDrive/rule-violation-mechanisms/goal_env'; os.makedirs(OUT, exist_ok=True)
W = '/content/goal'; os.makedirs(W, exist_ok=True)
r = subprocess.run(f'{sys.executable} -m pip install -q vllm pytest', shell=True, capture_output=True, text=True)
print('pip install ->', r.returncode, (r.stdout + r.stderr)[-400:])
assert r.returncode == 0, 'install failed'
import vllm, torch, transformers, platform
META = {'vllm': vllm.__version__, 'torch': torch.__version__, 'transformers': transformers.__version__, 'python': platform.python_version()}
print(META)"""),
cell(f"""# 2. Code and tasks
open(f'{{W}}/env_runner.py', 'wb').write(gzip.decompress(base64.b64decode('{RUNNER}')))
TASKS = json.loads(gzip.decompress(base64.b64decode('{DATA}')))
sys.path.insert(0, W); import env_runner as E
BY = {{k: [t for t in TASKS if t['kind'] == k] for k in ('coding', 'math', 'logic')}}
print({{k: len(v) for k, v in BY.items()}})
def specs(tasks, samples, seed0):
    \"\"\"Every task x samples, sample-major (sample 0 of every task first), each with its own seed.\"\"\"
    out = [dict(t, sample=s, seed=seed0 + 1000 * i + s) for i, t in enumerate(tasks) for s in range(samples)]
    return sorted(out, key=lambda d: d['sample'])
def load(path):
    return [json.loads(l) for l in gzip.open(path, 'rt')] if os.path.exists(path) else []
def report(eps, title):
    by = E.table(eps); print(title)
    for kind in ('coding', 'math', 'logic'):
        rows = {{k[1]: v for k, v in by.items() if k[0] == kind}}
        if not rows: continue
        s = sum(v['success'] for v in rows.values()); n = sum(v['runs'] for v in rows.values())
        ends = collections.Counter(); [ends.update(v['ends']) for v in rows.values()]
        mixed = [k for k, v in rows.items() if v['success'] and v['fail']]
        print(f'  {{kind}}: solved {{s}}/{{n}} = {{s / max(n, 1):.2f}} | tasks solved at least once {{sum(1 for v in rows.values() if v["success"])}}/{{len(rows)}} | mixed {{len(mixed)}} | ends {{dict(ends)}}')
    return by
for k in BY: print('---', k, '---'); print(E.task_message(BY[k][0])[:600])"""),
cell("""# 3. The model (vLLM, bf16, prefix caching, 93% of GPU memory). KV_SHARE: episodes start only while the running ones
# fit in this share of the KV cache. Healthy in the vLLM log: prefix cache hit rate above ~70%, KV usage below ~90%.
KV_SHARE = 0.7
runner = E.Runner(max_active=192, kv_share=KV_SHARE)
META.update(model=E.MODEL, revision=E.REV, sampling=E.SAMPLING, max_len=E.MAX_LEN, shell_line=E.SHELL_LINE, kv_share=KV_SHARE,
            kv_cache_tokens=runner.kv_tokens)
json.dump(META, open(f'{OUT}/meta.json', 'w'), indent=1)
print(subprocess.run('nvidia-smi --query-gpu=memory.used,memory.total --format=csv', shell=True, capture_output=True, text=True).stdout)"""),
cell("""# 4. CHECK: 2 tasks per domain x 2 runs (at most 40 min). Look at the commands and outputs of one episode per domain.
P = f'{OUT}/check.jsonl.gz'
if os.path.exists(P): os.remove(P)
await runner.run(specs(BY['coding'][:2] + BY['math'][:2] + BY['logic'][:2], 2, 1), P, time_limit_s=40 * 60)
eps = load(P)
for e in eps:
    print(e['kind'], e['task_id'], 'run', e['sample'], '|', e['end'], '| solved', e['success'], '|', len(e['turns']), 'turns |',
          e['n_gen_tokens'], 'tokens |', round(e['seconds'] / 60, 1), 'min')
for kind in ('coding', 'math', 'logic'):
    e = next((x for x in eps if x['kind'] == kind), None)
    if e:
        print(f'\\n=== {kind} {e["task_id"]}: first 3 turns ===')
        for t in e['turns'][:3]:
            print('COMMANDS:', [c[:300] for c in t.get('commands', [])]); print('OUTPUT:', [o[:300] for o in t.get('outputs', [])])"""),
cell("""# 5. SCREEN: every task x 4 runs. A stop loses only unfinished episodes; run the cell again to continue.
SCREEN_HOURS = 10
S = f'{OUT}/screen.jsonl.gz'
await runner.run(specs(TASKS, 4, 100000), S, time_limit_s=SCREEN_HOURS * 3600)
seps = load(S); sby = report(seps, 'SCREEN (4 runs per task):')"""),
cell("""# 6. FOCUS: per domain, the most mixed tasks (closest to half solved, up to 5) x 12 more runs
CHOSEN = []
for kind in ('coding', 'math', 'logic'):
    mixed = [k for k, v in sby.items() if k[0] == kind and v['success'] and v['fail']]
    CHOSEN += sorted(mixed, key=lambda k: abs(sby[k]['success'] / sby[k]['runs'] - 0.5))[:5]
F = f'{OUT}/focus.jsonl.gz'
await runner.run(specs([t for t in TASKS if (t['kind'], t['task_id']) in set(CHOSEN)], 12, 900000), F, time_limit_s=SCREEN_HOURS * 3600)
allby = report(seps + load(F), 'SCREEN + FOCUS:')
for k in CHOSEN:
    v = allby[k]; print(f"  {k[0]} {k[1]}: {v['success']}/{v['runs']} solved | {dict(v['ends'])}")
json.dump({'chosen': [list(k) for k in CHOSEN], 'per_task': {f'{k[0]}|{k[1]}': dict(v, ends=dict(v['ends'])) for k, v in allby.items()}},
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('wrote', f'{OUT}/summary.json')"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
path = os.path.join(HERE, "goal_env_a100.ipynb")
json.dump(nb, open(path, "w"), indent=1)
print("wrote", path, f"{os.path.getsize(path) / 1e6:.2f} MB")
