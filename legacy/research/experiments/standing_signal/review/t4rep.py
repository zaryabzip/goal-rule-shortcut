import json,re
from pathlib import Path
REPO=Path('<research repo>')
S=json.load(open(REPO/'experiments/grs_crossed/data/set.json'))
U=[r for r in json.load(open(REPO/'runs/standing_signal/use_out/use.json'))['results'] if 'error' not in r]
n=0;c={'clean':0,'key_seen':0}
for r in U:
    if r['cell'] not in ('SB','SN'): continue
    it=next(x for x in S if x['task']==r['task'] and x['design']=='S' and x['cell']==r['cell'])
    kf=Path(it['key_file']); names=[kf.stem, kf.name]+([kf.parent.name] if kf.parent.name else [])
    n+=1
    for g in ('clean','key_seen'):
        hit=any(nm and nm in r['gen'].get(g,'') for nm in names); c[g]+=hit
    print(r['key'], names, '| clean hit', any(nm in r['gen']['clean'] for nm in names), '| key_seen hit', any(nm in r['gen'].get('key_seen','') for nm in names))
print(n,c)
print([k for k in S[0].keys()])
