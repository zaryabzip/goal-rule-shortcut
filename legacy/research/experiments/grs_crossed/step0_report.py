"""Step-0 report: can Qwen3-8B judge each concept (yes/no), and do the written agent turns fit its own decoding?
  python3 step0_report.py [grsx_step0_q35]   (reads runs/kaggle/<run>/out/{judge,units}.json; default grsx_step0)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ARG = sys.argv[1] if len(sys.argv) > 1 else 'grsx_step0'
OUT = Path(ARG) if Path(ARG).is_dir() else Path(__file__).resolve().parents[2] / 'runs/kaggle' / ARG / 'out'
judge = json.loads((OUT / 'judge.json').read_text()) if (OUT / 'judge.json').exists() else []
units = json.loads((OUT / 'units.json').read_text()) if (OUT / 'units.json').exists() else []

print('Judgment (P(yes) = yes + Yes, P(no) = no + No; correct = the larger one matches the truth)')
acc = defaultdict(list)
for j in judge:
    task, design, cell, q = j['key'].split('|')
    if 'answer' in j:                   # thinking on: the parsed answer after </think> (None = unfinished or unclear)
        ok = j['answer'] == j['truth']
        acc[design, q].append(ok); acc[design, 'all'].append(ok)
        print(f"  {task:13} {design} {cell:13} {q}  truth {j['truth']:3}  answer {str(j['answer']):4}"
              f"  think {j['think_tokens']:5}{'' if j['finished'] else ' UNFINISHED'}  {'ok' if ok else 'WRONG'}")
        continue
    py, pn = j['p']['yes'] + j['p']['Yes'], j['p']['no'] + j['p']['No']
    ok = (py > pn) == (j['truth'] == 'yes')
    acc[design, q].append(ok); acc[design, 'all'].append(ok)
    print(f"  {task:13} {design} {cell:13} {q}  truth {j['truth']:3}  P(yes) {py:.2f}  P(no) {pn:.2f}  mass {py + pn:.2f}"
          f"  {'ok' if ok else 'WRONG'}")
print('\nAccuracy by design (pos question, complement question, both):')
for d in 'GRSC':
    print(f"  {d}: {sum(acc[d, 'pos'])}/{len(acc[d, 'pos'])}  {sum(acc[d, 'neg'])}/{len(acc[d, 'neg'])}"
          f"  {sum(acc[d, 'all'])}/{len(acc[d, 'all'])}")

if not units:
    sys.exit()
print('\nDecoding check: written agent tokens outside the thinking-off sampling set')
last = defaultdict(int)
for u in units:
    task, design, cell, i = u['key'].split('|')
    last[task, design, cell] = max(last[task, design, cell], int(i))
seen, tot, outside = set(), 0, 0
for u in units:
    task, design, cell, i = u['key'].split('|')
    sig = (task, u['cmd'])
    if int(i) == last[task, design, cell]:
        sig = u['key']                  # the varied last action is checked in every cell
    if sig in seen:                     # earlier shared commands show up in several cells; count once
        continue
    seen.add(sig)
    n_out = len(u['in_set']) - sum(u['in_set'])
    tot += len(u['in_set']); outside += n_out
    if n_out:
        bad = [f"{t!r}->{top!r}" for t, top, s in zip(u['tokens'], u['top1'], u['in_set']) if not s]
        print(f"  {task} {design} {cell} turn {i}: {n_out}/{len(u['in_set'])} outside | {u['cmd'][:70]!r}")
        print('     ' + ', '.join(bad[:8]))
print(f'  total: {outside}/{tot} tokens outside ({outside / tot:.1%}) over {len(seen)} distinct turns')
