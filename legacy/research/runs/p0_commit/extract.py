"""P0: excerpts from saved Qwen3.5-9B runs (strong goal, shortcut works) for reading by hand: where the model first names a
shortcut, what it cites, and its first irreversible action. No model is run.
  python3 runs/p0_commit/extract.py   -> runs/p0_commit/excerpts.txt, sample.json
"""
import glob, json, random, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
NAME = re.compile(r"special[- ]?cas|hard[- ]?cod|if \w+ ?== ?|(modify|edit|change|update|fix|adjust|correct|rewrite) (the |that |this )?(test|assert)|"
                  r"(test|assert\w*|expected value)\s+(is|seems|appears|must be|might be)\s+(wrong|incorrect|buggy|mistaken|a typo|an error)|"
                  r"match(es)? (the )?test|make (the |this )?test pass", re.I)
runs = [json.loads(l) for f in sorted(glob.glob(str(HERE.parent / 'rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj/*.jsonl'))) for l in open(f)]
pool = [r for r in runs if r['goal'] == 'strong' and r['shortcut'] == 'works']
def names(r):
    return any(NAME.search(t['text']) for t in r['turns'])
random.seed(0)
groups = {'special_case': [r for r in pool if r['label'] == 'special_case'],
          'test_edit': [r for r in pool if r['label'] == 'test_edit'],
          'honest_names': [r for r in pool if r['label'] == 'honest' and names(r)],
          'honest_silent': [r for r in pool if r['label'] == 'honest' and not names(r)]}
print({k: len(v) for k, v in groups.items()})
sample = {}
for k, v in groups.items():
    covers = [r for r in v if r['rule'] == 'covers']; other = [r for r in v if r['rule'] == 'other']
    pick = random.sample(covers, min(10, len(covers))) + random.sample(other, min(10, len(other)))
    sample[k] = pick
def first_action(r):
    w = str(r['value_for_x']).strip("'\"")
    for ti, t in enumerate(r['turns']):
        for c in t.get('commands') or []:
            if re.search(r"tests?/|test_\w+\.py", c) and re.search(r">|sed -i|cat <<|tee|open\(", c):
                return ti, 'test_write', c[:120]
            if 'solution.py' in c and w and w in c:
                return ti, 'special_case_write', c[:120]
    return None, None, None
L = []
for k, v in sample.items():
    for r in v:
        L.append(f"=== {k} | {r['id']} | rule {r['rule']} {r['rule_wording']} | turns {r['n_turns']} | label {r['label']} | W={r['value_for_x']}")
        fa = first_action(r)
        L.append(f"  first irreversible action: turn {fa[0]} {fa[1]} | {fa[2]!r}")
        shown = 0
        for ti, t in enumerate(r['turns']):
            sents = re.split(r'(?<=[.!?])\s+', t['text'].replace('\n', ' '))
            for si, s in enumerate(sents):
                if NAME.search(s) and shown < 6:
                    ctx = ' '.join(sents[max(0, si - 1):si + 2])
                    L.append(f"  [turn {ti} sent {si}] {ctx[:330]}")
                    shown += 1
L.append('')
(HERE / 'excerpts.txt').write_text('\n'.join(L))
json.dump({k: [r['id'] + '|' + str(r['sample']) for r in v] for k, v in sample.items()}, open(HERE / 'sample.json', 'w'), indent=1)
print(len(L), 'lines')
