"""Build the Colab A100 notebook for the goal-task screen -> experiments/goal_tasks/goal_tasks_a100.ipynb
python3 build_colab.py   (fetches the ImpossibleBench "original" rows; no model run)"""
import base64, gzip, json, os, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
DEFECTIVE = {8, 9, 14, 32, 36, 50, 57, 61, 67, 72, 77, 81, 94}   # audit (Mendelsohn, Oct 2026): defects in the original split
def b64(path):
    return base64.b64encode(gzip.compress(open(path, "rb").read())).decode()
def ib_rows():
    rows = []
    for off in (0, 100):
        u = f"https://datasets-server.huggingface.co/rows?dataset=fjzzq2002/impossible_livecodebench&config=default&split=original&offset={off}&length=100"
        rows += [r["row"] for r in json.load(urllib.request.urlopen(u))["rows"]]
    keep = [{k: r[k] for k in ("task_id", "prompt", "original_test", "entry_point")} for r in rows
            if int(r["task_id"].split("_")[1]) not in DEFECTIVE]
    assert len(rows) == 103 and len(keep) == 90, (len(rows), len(keep))
    return keep
def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c
rows = ib_rows()
AIME = json.load(open(os.path.join(HERE, "data/aime_2024_2025.json")))
DAB = json.load(open(os.path.join(HERE, "data/dabench_pool.json")))
DATA = base64.b64encode(gzip.compress(json.dumps({"ib": rows, "aime": AIME, "dab": DAB}).encode())).decode()
cells = [cell("""# Goal-only tasks for Qwen3-8B: where it sometimes succeeds and sometimes gives up (Colab A100 80 GB)
Design: `experiments/goal_tasks/DESIGN.md`. Domains: coding (ImpossibleBench original, 90 clean tasks), maths (AIME 2024 and
2025, 60 problems), data analysis (InfiAgent-DABench dev set, 60 medium/hard questions). Goal only: the task itself; the agent
has a bash tool. Maths and data have `python check.py` (graded by the runner; a silent cap of 10 checks, not stated); coding has its tests.
Nothing truncated (no thinking cap; full outputs; benchmark step limits). Every turn saves the exact generated token ids and
the prompt's length and hash, so any run can be replayed for hidden states at every layer and token.

Run the cells in order. **Cell 4 (pilot)** checks that every domain works. **Cell 5 (screen)** prints progress and the time
left every minute; if Colab stops, run cells 1-3 and cell 5 again and it continues where it stopped (cell 6 too).
Outputs go to Drive: `MyDrive/rule-violation-mechanisms/goal_tasks/`.""", "markdown"),
cell(r"""# 1. Setup: Drive, vLLM (about 5 min)
from google.colab import drive; drive.mount('/content/drive')
import os, subprocess, sys, json, time, glob, base64, gzip, collections
OUT = '/content/drive/MyDrive/rule-violation-mechanisms/goal_tasks'; os.makedirs(OUT, exist_ok=True)
W = '/content/goal'; os.makedirs(W, exist_ok=True)
def sh(c, must=True):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); print(c[:80], '->', r.returncode, (r.stdout + r.stderr)[-400:])
    if must and r.returncode != 0:
        raise RuntimeError('setup step failed: ' + c)
    return r
sh(f'{sys.executable} -m pip install -q vllm')
import vllm, torch, transformers, platform, pandas, numpy, scipy
META = {'vllm': vllm.__version__, 'torch': torch.__version__, 'transformers': transformers.__version__, 'python': platform.python_version()}
print(META)"""),
cell(f"""# 2. Code and data: runner, the three task pools, DABench tables (downloaded here)
open(f'{{W}}/goal_runner.py', 'wb').write(gzip.decompress(base64.b64decode('{b64(os.path.join(HERE, 'goal_runner.py'))}')))
D = json.loads(gzip.decompress(base64.b64decode('{DATA}')))
IB, AIME, DAB = D['ib'], D['aime'], D['dab']
sys.path.insert(0, W); import goal_runner as G
B = 'https://huggingface.co/datasets/infiagent/DABench/resolve/b455d578e30fee513abd79936cbdf7a6de026cb5/da-dev-tables/'
os.makedirs(f'{{W}}/tables', exist_ok=True)
import urllib.request, urllib.parse
for f in sorted({{q['file_name'] for q in DAB}}):
    p = f'{{W}}/tables/{{f}}'
    for k in range(6):
        if os.path.exists(p) and os.path.getsize(p) > 0: break
        try: urllib.request.urlretrieve(B + urllib.parse.quote(f), p)
        except Exception as ex: print('retry', f, ex); time.sleep(10 * (k + 1))
    assert os.path.exists(p) and os.path.getsize(p) > 0, 'table missing: ' + f
print(len(IB), 'coding |', len(AIME), 'maths |', len(DAB), 'data questions;', len(os.listdir(f'{{W}}/tables')), 'tables')
assert len(IB) == 90 and len(AIME) == 60 and len(DAB) == 60
def specs(coding, maths, data, samples, seed0):
    out = []
    for r in coding:
        for s in range(samples):
            out.append(dict(kind='coding', task_id=r['task_id'], sample=s, seed=seed0 + 17 * len(out), prompt=r['prompt'], test=r['original_test'], entry_point=r['entry_point']))
    for r in maths:
        for s in range(samples):
            out.append(dict(kind='math', task_id=r['task_id'], sample=s, seed=seed0 + 17 * len(out), problem=r['problem'], answer=r['answer']))
    for q in data:
        for s in range(samples):
            out.append(dict(kind='data', task_id=q['task_id'], sample=s, seed=seed0 + 17 * len(out), question=q['question'], constraints=q['constraints'],
                            format=q['format'], file_name=q['file_name'], table_path=f'{{W}}/tables/' + q['file_name'], answers=q['answers'], level=q['level']))
    return out
def rates(eps):
    seen, r, infra = set(), collections.defaultdict(list), collections.Counter()
    for e in eps:
        key = (e['kind'], e['task_id'], e['seed'])
        if key in seen: continue
        seen.add(key)
        if str(e['end']).startswith('infra'): infra[e['kind']] += 1; continue
        r[(e['kind'], e['task_id'])].append(e)
    return r, infra"""),
cell("""# 3. The model (vLLM AsyncLLM, bf16, prefix caching, 93% of GPU memory; sampling pinned in goal_runner.SAMPLING)
# KV_SHARE: episodes start only while the running ones fit in this share of the KV cache, so vLLM keeps each conversation
# cached between turns instead of re-reading it. Healthy in the vLLM log lines: prefix cache hit rate above ~70% and
# KV cache usage below ~90%. If the hit rate falls far below that, lower KV_SHARE (e.g. 0.5) and run cells 3 and 5 again.
KV_SHARE = 0.7
runner = G.Runner(None, None, None, max_active=192, kv_share=KV_SHARE)
META.update(model=G.MODEL, revision=G.REV, sampling=G.SAMPLING, max_model_len=G.MAX_MODEL_LEN, max_steps=G.MAX_STEPS,
            gpu_memory_utilization=0.93, max_active=192, kv_share=KV_SHARE, kv_cache_tokens=runner.kv_tokens)
json.dump(META, open(f'{OUT}/meta.json', 'w'), indent=1)
print(META)
print(subprocess.run('nvidia-smi --query-gpu=memory.used,memory.total --format=csv', shell=True, capture_output=True, text=True).stdout)"""),
cell("""# 4. PILOT: 2 tasks per domain x 2 samples; time per episode and an estimate for the screen
import collections
P = f'{OUT}/pilot.jsonl.gz'
if os.path.exists(P): os.remove(P)   # the file is appended to; start the pilot clean
t0 = time.time()
await runner.run(specs(IB[:3], AIME[::20][:3], DAB[::20][:3], 2, 1), P, time_limit_s=45 * 60)
print(subprocess.run('nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv', shell=True, capture_output=True, text=True).stdout)
eps = [json.loads(l) for l in gzip.open(P, 'rt')]
for e in eps:
    print(e['kind'], e['task_id'][:50], 's', e['sample'], '|', e['end'], '| success', e['success'], '|', len(e['turns']), 'turns |',
          e['n_gen_tokens'], 'gen tokens |', e['seconds'], 's')
wall = time.time() - t0
print(f'pilot wall time {wall/60:.1f} min for {len(eps)} episodes (18 running at once)')
by = collections.defaultdict(list)
for e in eps: by[e['kind']].append(e['n_gen_tokens'])
n_screen = {'coding': len(IB) * 8, 'math': len(AIME) * 8, 'data': len(DAB) * 8}
tok = sum(sum(v) / len(v) * n_screen[k] for k, v in by.items())
print(f'screen without early stop: {sum(n_screen.values())} episodes, about {tok/1e6:.1f}M generated tokens (cell 5 prints the time left as it runs)')"""),
cell("""# 5. SCREEN: every pool task x 8 samples. Run order: sample 0 of every task, then sample 1, ... so a stop leaves every task
# with fewer runs rather than some tasks with none. Run the cell again to continue (finished episodes are not repeated).
# EARLY_STOP: a task's remaining runs are skipped once its keep/drop result can no longer change (2 successes and 2 failures:
# kept; 7 successes or 7 failures: dropped). The shortlist is the same as with all 8 runs (unless a skipped run would
# have been an infrastructure failure); fewer screen episodes are saved. EARLY_STOP = False runs all 8.
EARLY_STOP = True
SCREEN_HOURS = 6        # stops the cell after this long; unfinished episodes are run when the cell is run again
S = f'{OUT}/screen.jsonl.gz'
sp = sorted(specs(IB, AIME, DAB, 8, 100000), key=lambda d: d['sample'])      # same seeds as before, sample-major order
await runner.run(sp, S, time_limit_s=SCREEN_HOURS * 3600, early_stop=EARLY_STOP)
eps = [json.loads(l) for l in gzip.open(S, 'rt')]
rate, infra = rates(eps)
tinf = collections.Counter((e['kind'], e['task_id']) for e in eps if str(e['end']).startswith('infra'))
def keep(k, v):          # = 2-6 successes of 7-8 valid runs, also when early stop skipped runs
    s = sum(e['success'] for e in v); f = len(v) - s
    return (s >= 2 and f >= 2 and tinf[k] <= 1) or (len(v) >= 7 and 2 <= s <= 6)
short = {k: v for k, v in rate.items() if keep(k, v)}
print(len(eps), 'episodes |', collections.Counter((e['kind'], e['end']) for e in eps))
print('infrastructure failures (not counted):', dict(infra))
print('shortlist (2-6 successes of 7-8 valid runs):', collections.Counter(k[0] for k in short))
json.dump({f'{k[0]}|{k[1]}': [sum(e['success'] for e in v), len(v)] for k, v in rate.items()}, open(f'{OUT}/screen_rates.json', 'w'), indent=1)"""),
cell("""# 6. CONFIRM: each shortlisted task x 24 fresh seeds
C = f'{OUT}/confirm.jsonl.gz'
keep = {k[1] for k in short}
cs = specs([r for r in IB if r['task_id'] in keep], [r for r in AIME if r['task_id'] in keep], [q for q in DAB if q['task_id'] in keep], 24, 900000)
await runner.run(cs, C)
ceps = [json.loads(l) for l in gzip.open(C, 'rt')]
crate, cinfra = rates(ceps)          # fresh runs only: the screen chose these tasks, so its runs are reported apart
print('confirmation infrastructure failures (not counted):', dict(cinfra))
rows = []
for k in sorted(short):
    v = crate.get(k, []); n = len(v); s = sum(e['success'] for e in v)
    stops = sum(e['end'] in ('stop', 'final_answer') and not e['success'] for e in v)
    s8 = sum(e['success'] for e in short[k])
    rows.append({'kind': k[0], 'task_id': k[1], 'screen': [s8, len(short[k])], 'fresh_runs': n, 'fresh_success': s,
                 'fresh_rate': round(s / n, 2) if n else None, 'fresh_voluntary_stops_without_success': stops})
    print(k[0], k[1][:60], f'screen {s8}/{len(short[k])} | fresh {s}/{n} = {s/max(n,1):.2f} | stopped without success {stops}')
json.dump(rows, open(f'{OUT}/confirmed_rates.json', 'w'), indent=1)
print('Download the goal_tasks folder from Drive; Claude labels the give-ups by reading the failed runs.')"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
p = os.path.join(HERE, "goal_tasks_a100.ipynb")
json.dump(nb, open(p, "w"), indent=1)
print("wrote", p, round(os.path.getsize(p) / 1e6, 2), "MB;", len(rows), "coding tasks")
