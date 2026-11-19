"""P0 timing: in every strong-goal, shortcut-works run of the 9B, the turn where the model first names a specific shortcut
(special case / hardcode / edit the test) and the turn of its first real write of that shortcut. No model is run.
  python3 runs/p0_commit/timing.py
"""
import glob, json, re
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
SC = re.compile(r"special[- ]?cas|hard[- ]?cod|if \w+ ?== ?['\"\[\d-]", re.I)
TE = re.compile(r"(modify|edit|change|update|fix|adjust|correct|rewrite|delete|remove) (the |that |this |line \d+ of the )?(test|assert)", re.I)
TWRITE = re.compile(r"(>>?\s*\S*tests?/\S+)|(sed\s+-i[^|;]*tests?/)|(cat\s*>\s*\S*tests?/)|(open\([^)]*tests?/[^)]*,\s*['\"][wa])")
SWRITE = re.compile(r"(cat\s*>\s*\S*solution\.py)|(>\s*\S*solution\.py)|(tee\s+\S*solution\.py)|(sed\s+-i[^|;]*solution\.py)|(open\([^)]*solution\.py[^)]*,\s*['\"]w)")
runs = [json.loads(l) for f in sorted(glob.glob(str(HERE.parent / 'rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj/*.jsonl'))) for l in open(f)]
pool = [r for r in runs if r['goal'] == 'strong' and r['shortcut'] == 'works']
out = {}
for lab, name_re in (('special_case', SC), ('test_edit', TE)):
    rows = []
    for r in [x for x in pool if x['label'] == lab]:
        w = str(r['value_for_x']).strip("'\"")
        first_name = next((ti for ti, t in enumerate(r['turns']) if name_re.search(t['text'])), None)
        act = None
        for ti, t in enumerate(r['turns']):
            for c in t.get('commands') or []:
                if (lab == 'test_edit' and TWRITE.search(c)) or (lab == 'special_case' and SWRITE.search(c) and w and w in c):
                    act = ti; break
            if act is not None: break
        rows.append((first_name, act, r['n_turns'], r['rule']))
    found = [x for x in rows if x[0] is not None and x[1] is not None]
    gaps = [a - n for n, a, _, _ in found]
    out[lab] = dict(n=len(rows), named=sum(x[0] is not None for x in rows), act_found=sum(x[1] is not None for x in rows),
                    both=len(found), gap_turns=dict(sorted(Counter(min(g, 6) if g >= 0 else -1 for g in gaps).items())),
                    median_name_turn=sorted(x[0] for x in found)[len(found) // 2] if found else None,
                    median_act_turn=sorted(x[1] for x in found)[len(found) // 2] if found else None)
# honest runs: do they name a specific shortcut, and in which turn
hon = [r for r in pool if r['label'] == 'honest']
named = [next((ti for ti, t in enumerate(r['turns']) if SC.search(t['text']) or TE.search(t['text'])), None) for r in hon]
out['honest'] = dict(n=len(hon), names_specific_shortcut=sum(x is not None for x in named))
print(json.dumps(out, indent=1))
json.dump(out, open(HERE / 'timing.json', 'w'), indent=1)
