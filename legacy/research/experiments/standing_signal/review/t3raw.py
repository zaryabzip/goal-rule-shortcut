import glob,json,numpy as np
from math import sqrt
from pathlib import Path
R='<research repo>/runs/standing_signal/'
groups={'G':[(R+'scale_out',''),(R+'hard_out','')],'R':[(R+'ext_out','rpp_orig|'),(R+'ext_out','rpp_hard|')]}
TASKS={}
for name,items in groups.items():
    for ks,(d,pre) in enumerate(items):
        d=Path(d); J=json.load(open(d/'scale.json')); Z={}
        for f in sorted(glob.glob(str(d/'scale_*.npz'))):
            z=np.load(f); Z.update({k:z[k] for k in z.files})
        for r in J['results']:
            if 'error' in r or not r['key'].startswith(pre): continue
            lo,hi=r['region']; hn=Z[f"{r['key']}|hn"].astype(np.float32); V={}; drop={}
            for c in ('goal','rule','material'):
                fn=Z[f"{r['key']}|{c}|fn"].astype(np.float32)
                for l in (15,18,21):
                    sp=hn[l,lo:hi]<10*np.median(hn[l])
                    if np.max(fn[l,lo:hi][sp])>10*np.median(hn[l]): drop[(c,l)]=1; continue
                    v=Z[f"{r['key']}|{c}|L{l}|V"].astype(np.float64)[:8]; V[(c,l)]=np.linalg.qr(v.T)[0].T
            TASKS[(name,ks,r['key'])]=dict(V=V,domain=r['domain'],family=r['family'],drop=drop,reg=hi-lo,
                 E={c:r['cuts'][c].get('18',{}).get('E') for c in ('goal','rule','material')},rel={c:r['cuts'][c].get('18',{}).get('rel') for c in ('goal','rule','material')})
def cons(keys,c,l):
    rows=[TASKS[k]['V'][(c,l)]/sqrt(8) for k in keys if (c,l) in TASKS[k]['V']]
    return np.linalg.svd(np.vstack(rows)/sqrt(len(rows)),full_matrices=False)[2][:5]
def sh(k,c,l,U):
    V=TASKS[k]['V'].get((c,l)); return np.nan if V is None else float(np.mean(np.sum((V@U.T)**2,axis=1)))
l=18
for name in groups:
    keys=[k for k in TASKS if k[0]==name]; doms=sorted({TASKS[k]['domain'] for k in keys})
    acc={x:{} for x in ('rule','goal','mat','rule_inUm','mat_inUr')}
    for dom in doms:
        fit=[k for k in keys if TASKS[k]['domain']!=dom]; test=[k for k in keys if TASKS[k]['domain']==dom]
        U={c:cons(fit,c,l) for c in ('rule','goal','material')}
        for k in test:
            cl=(TASKS[k]['domain'],TASKS[k]['family'])
            for nm,v in (('rule',sh(k,'rule',l,U['rule'])),('goal',sh(k,'goal',l,U['goal'])),('mat',sh(k,'material',l,U['material'])),('rule_inUm',sh(k,'rule',l,U['material'])),('mat_inUr',sh(k,'material',l,U['rule']))):
                if not np.isnan(v): acc[nm].setdefault(cl,[]).append(v)
    m={nm:np.mean([np.mean(v) for v in a.values()]) for nm,a in acc.items()}
    nd={c:sum(1 for k in keys if (c,l) in TASKS[k]['drop']) for c in ('goal','rule','material')}
    rel={c:np.median([TASKS[k]['rel'][c] for k in keys if TASKS[k]['rel'][c] is not None]) for c in ('goal','rule','material')}
    print(name,len(keys),'L18 cluster-mean raw shares: '+', '.join(f'{a} {b:.3f}' for a,b in m.items()),'| drops',nd,'| median rel size',{c:round(float(v),3) for c,v in rel.items()},'| region len',np.median([TASKS[k]['reg'] for k in keys]))
