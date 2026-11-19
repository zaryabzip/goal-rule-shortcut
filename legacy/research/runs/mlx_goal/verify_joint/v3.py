exec(open('v2.py').read().split("rng=np.random")[0])
import math
n=96
def p2(k): 
    pk=[math.comb(n,i)/2**n for i in range(n+1)]; return min(1,sum(p for p in pk if p<=pk[k]*(1+1e-9)))
for k in (58,59,60,61,62,64,65,66,74):
    print(k, round(k/96,3), "two-sided p", f"{p2(k):.2g}")
# Bonferroni 21 and 42
for m in (21,42):
    k=next(k for k in range(48,97) if p2(k)<0.05/m); print("Bonferroni",m,"-> k>=",k,round(k/96,3))
# goal from eop/think h12,h16: per task, per goal wording, per rule, closed status, length
for L in (12,16,20):
    xe=E[:,0,L].astype(np.float32); dd=direc(xe,em,Pe["goal"],"goal"); xf=F[:,1,L].astype(np.float32)
    P=Pf["goal"]; pr=np.array([(xf[i]-xf[j])@dd for i,j in P])
    ok=pr>0
    by=lambda key: {v:f"{ok[[key(i,j)==v for i,j in P]].mean():.2f}" for v in sorted({key(i,j) for i,j in P})}
    print(f"\nh{L} think->fts/mean goal acc {ok.mean():.2f}")
    print(" task",by(lambda i,j:fm[i]["task"]))
    print(" gw",by(lambda i,j:fm[i]["goal_wording"]), " order",by(lambda i,j:fm[i]["order"]), " rule",by(lambda i,j:fm[i]["rule"]), " works",by(lambda i,j:fm[i]["works"]))
    cap=np.array([(not recs[i]["closed"]) and (not recs[j]["closed"]) for i,j in P])
    print(" both capped n",cap.sum(),"acc",f"{ok[cap].mean():.2f}"," other n",(~cap).sum(),f"{ok[~cap].mean():.2f}")
    dl=np.array([recs[i]["think_tokens"]-recs[j]["think_tokens"] for i,j in P])
    print(" corr(proj diff, token diff)",f"{np.corrcoef(pr,dl)[0,1]:.2f}")
    # fixture-cluster bootstrap of acc
    fx=np.array([fm[i]["fixture"] for i,j in P]); U=np.unique(fx)
    rng=np.random.default_rng(1); bs=[]
    for _ in range(2000):
        s=rng.choice(U,len(U)); bs.append(np.concatenate([ok[fx==u] for u in s]).mean())
    print(" fixture-cluster bootstrap 95%",np.quantile(bs,[.025,.975]).round(2))
# same for rule h32 from last and loto h12
for nm,pi,L in (("last",1,32),("last",1,20),("think",0,16)):
    xe=E[:,pi,L].astype(np.float32); dd=direc(xe,em,Pe["rule"],"rule"); xf=F[:,1,L].astype(np.float32)
    P=Pf["rule"]; ok=np.array([(xf[i]-xf[j])@dd>0 for i,j in P])
    print(f"\nrule {nm} h{L}", f"{ok.mean():.2f}", "task", {t:f"{ok[[fm[i]['task']==t for i,j in P]].mean():.2f}" for t in tasks}, "rw", {w:f"{ok[[fm[i]['rule_wording']==w for i,j in P]].mean():.2f}" for w in "01"})
    cap=np.array([(not recs[i]["closed"]) and (not recs[j]["closed"]) for i,j in P]); print(" both capped",cap.sum(),f"{ok[cap].mean():.2f}")
