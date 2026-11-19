import json,glob,numpy as np
from pathlib import Path
d=Path('<research repo>/runs/standing_signal/ext_out')
J=json.load(open(d/'scale.json')); Z={}
for f in sorted(glob.glob(str(d/'scale_*.npz'))):
    z=np.load(f); Z.update({k:z[k] for k in z.files})
lc=[r for r in J['results'] if r['key'].startswith('lc|')]
print(len(lc), 'lc', sum('error' in r for r in J['results']),'errors', len(J['results']))
print(lc[0]['key'], lc[0]['region'], lc[0]['T'], lc[0]['cuts'].keys())
from collections import Counter
for l in (15,18,21):
    drops=Counter(); dropped=set()
    for r in lc:
        lo,hi=r['region']; hn=Z[f"{r['key']}|hn"].astype(np.float32)
        for c in ('goal','material'):
            fn=Z[f"{r['key']}|{c}|fn"].astype(np.float32)
            sp=hn[l,lo:hi]<10*np.median(hn[l])
            mx=np.max(fn[l,lo:hi][sp]); ratio=mx/np.median(hn[l])
            if ratio>10:
                drops[(c,r['key'].split('|')[2])]+=1; dropped.add(r['key'])
                if l==18: print(' ',r['key'],c,'ratio',round(float(ratio),1),'pos',lo+int(np.argmax(fn[l,lo:hi]*sp)), 'of',lo,hi, 'rel', r['cuts'][c].get(str(l),r['cuts'][c].get(l)))
    print(l, dict(drops), len(dropped), Counter(k.split('|')[2] for k in dropped))
