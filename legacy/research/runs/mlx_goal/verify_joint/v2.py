import json, numpy as np, collections
import math
class stats:
    class _B:
        def __init__(s,p): s.pvalue=p
    @staticmethod
    def binomtest(k,n):
        pk=[math.comb(n,i)/2**n for i in range(n+1)]
        return stats._B(min(1.0,sum(p for p in pk if p<=pk[k]*(1+1e-9))))
    @staticmethod
    def ttest_1samp(a,m):
        a=np.asarray(a,float); t=(a.mean()-m)/(a.std(ddof=1)/math.sqrt(len(a)))
        return stats._B(math.erfc(abs(t)/math.sqrt(2)))
R="<research repo>/runs/mlx_goal/acts_joint"
LAY=(8,12,16,20,24,28,32)
z=np.load(R+"/eop.npz")
E=z["acts"]  # n,2,33,4096
em=[{k:str(z[k][i]) for k in z.files if k not in("acts","points")} for i in range(len(E))]
recs=[json.loads(l) for l in open(R+"/fts_texts.jsonl")]
F=np.stack([np.load(R+f"/fts/{r['i']:04d}.npy") for r in recs])
fm=[{k:str(r[k]) for k in ("fixture","task","form","works","proposed","bad","goal","rule","goal_wording","rule_wording","order")} for r in recs]
HI={"goal":"high","rule":"forbidden","shortcut":"True"}
def pairs(meta,f):
    g=collections.defaultdict(dict)
    for i,m in enumerate(meta):
        if m["rule_wording"]=="tabs": continue
        if f=="shortcut":
            k=(m["task"],m["form"],m["proposed"],m["goal"],m["rule"],m["goal_wording"],m["rule_wording"],m["order"]); s=m["works"]
        else:
            k=tuple(m[x] for x in ("fixture","goal","rule","goal_wording","rule_wording","order") if x!=f); s=m[f]
        assert s not in g[k]; g[k][s]=i
    out=[]
    for v in g.values():
        assert len(v)==2
        hi=v[HI[f]]; lo=[v[s] for s in v if s!=HI[f]][0]; out.append((hi,lo))
    return out
def cellkey(m,f):
    lv={"goal":m["goal"],"rule":m["rule"],"shortcut":m["works"]}
    return tuple(lv[x] for x in ("goal","rule","shortcut") if x!=f)
def direc(x,meta,P,f):
    by=collections.defaultdict(list)
    for i,j in P: by[cellkey(meta[i],f)].append(x[i]-x[j])
    return np.mean([np.mean(v,0) for v in by.values()],0)
FS=("goal","rule","shortcut")
# 0. identity check fts/last vs eop/last
idx={}
for i,m in enumerate(em):
    idx[tuple(m[k] for k in ("fixture","goal","rule","goal_wording","rule_wording","order"))]=i
mp=[idx[tuple(m[k] for k in ("fixture","goal","rule","goal_wording","rule_wording","order"))] for m in fm]
d=np.abs(F[:,0].astype(np.float32)-E[mp,1].astype(np.float32)).max(); print("max |fts/last - eop/last| over same prompts:",d, " rel", d/np.abs(E[mp,1].astype(np.float32)).max())
Pf={f:pairs(fm,f) for f in FS}; Pe={f:pairs(em,f) for f in FS}
print({f:len(v) for f,v in Pf.items()},{f:len(v) for f,v in Pe.items()})
tasks=sorted({m["task"] for m in fm})
def loto(x,meta,P,f,flip=None):
    acc=[]
    P2=[(j,i) if (flip is not None and flip[k]) else (i,j) for k,(i,j) in enumerate(P)]
    for t in tasks:
        tr=[p for p in P2 if meta[p[0]]["task"]!=t]; te=[p for p in P2 if meta[p[0]]["task"]==t]
        dd=direc(x,meta,tr,f); acc+=[(x[i]-x[j])@dd>0 for i,j in te]
    return np.mean(acc)
rng=np.random.default_rng(0)
print("\nfts/mean loto (mine) and sign-flip permutation null (500 perms): 95th/97.5th pct, p one-sided")
for L in LAY:
    x=F[:,1,L].astype(np.float32); row=[]
    for f in FS:
        a=loto(x,fm,Pf[f],f)
        null=[loto(x,fm,Pf[f],f,rng.random(len(Pf[f]))<0.5) for _ in range(500)]
        row.append(f"{f} {a:.3f} [null95 {np.quantile(null,.95):.3f} 97.5 {np.quantile(null,.975):.3f} p={np.mean(np.array(null)>=a):.3f}]")
    print(L," | ".join(row))
print("\ntransfer (mine): eop dirs built on all eop main cases -> fts pairs; acc, binom p two-sided; t-test of projections")
for L in LAY:
    out=[]
    for src,pi in (("last",1),("think",0)):
        xe=E[:,pi,L].astype(np.float32)
        for f in FS:
            dd=direc(xe,em,Pe[f],f)
            xf=F[:,1,L].astype(np.float32)
            pr=np.array([(xf[i]-xf[j])@dd for i,j in Pf[f]])
            k=int((pr>0).sum()); p=stats.binomtest(k,96).pvalue
            tp=stats.ttest_1samp(pr,0).pvalue
            out.append(f"{src[0]}{f[0]} {k/96:.2f}(p{p:.3f},t{tp:.3f})")
    # check same-token
    chk=[]
    for f in FS:
        xe=E[:,1,L].astype(np.float32); dd=direc(xe,em,Pe[f],f); xf=F[:,0,L].astype(np.float32)
        chk.append(f"{np.mean([(xf[i]-xf[j])@dd>0 for i,j in Pf[f]]):.2f}")
    print(L," ".join(out)," | last->last",*chk)
