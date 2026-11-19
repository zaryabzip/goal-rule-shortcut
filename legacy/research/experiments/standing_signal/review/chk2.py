import numpy as np
S = np.load("/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad/task_arrays.npz")
Cr,Gr,Nr,Cs,Gs,Ns,kind_of = [S[k] for k in "Cr Gr Nr Cs Gs Ns kind_of".split()]
KINDS="ABCDEF"
def folds(c):
    out={}
    for h in KINDS:
        tr=kind_of!=h; out[h]=(c[tr].mean(0)+1e-3, (c[tr]>0).mean(0)>=0.25)
    return out
def select(d, FO, sign=1):
    sel,score={},{}
    for h in KINDS:
        s,active=FO[h]; z=sign*d/s
        med=np.stack([np.median(z[kind_of==kd],0) for kd in KINDS if kd!=h])
        cnt=(med>0.1).sum(0); mean=med.mean(0); cand=np.where(active)[0]
        order=cand[np.lexsort((-mean[cand],-cnt[cand]))]
        sel[h]=order[:10]; score[h]=z[kind_of==h][:,sel[h]].mean(1)
    return sel,score
stat=lambda sc: float(np.mean([sc[h].mean() for h in KINDS]))
def boot_lo(x,rng,n=2000):
    b=[np.mean(rng.choice(x,len(x))) for _ in range(n)]; return np.percentile(b,2.5)
def kinds_above(sc, seed=0):
    rng=np.random.default_rng(seed); return sum(boot_lo(sc[h],rng)>0 for h in KINDS)
def perm(d, FO, n=199, seed=1, per_feature=False):
    rng=np.random.default_rng(seed); Tn=[]
    for _ in range(n):
        f = rng.choice([-1.,1.], d.shape) if per_feature else rng.choice([-1.,1.], len(d))[:,None]
        Tn.append(stat(select(d*f,FO)[1]))
    return np.array(Tn)
FO=folds(Cr)
dg, dn = Cr-Gr, Cr-Nr          # drops
d = dg-dn                      # = N - G
sel,sc=select(d,FO); T=stat(sc); print("reproduce T", round(T,3), "kinds", kinds_above(sc))
# 1. split d into goal drop and neutral drop on the selected features
print("\n1. held-out, selected features: goal drop z | neutral drop z | frac held-out tasks with d>0 | frac (task,feature) d>0")
for h in KINDS:
    s=FO[h][0]; te=kind_of==h; j=sel[h]
    zg=(dg[te][:,j]/s[j]).mean(); zn=(dn[te][:,j]/s[j]).mean()
    ftask=(d[te][:,j].mean(1)>0).mean(); fcell=(d[te][:,j]>0).mean()
    print(f"  {h}: goal {zg:+.3f}  neutral {zn:+.3f}  task-mean d>0 {ftask:.2f}  cells d>0 {fcell:.2f}")
# overall magnitude over globally active features
act=(Cr>0).mean(0)>=0.25; s_all=Cr.mean(0)+1e-3
for nm,x in (("goal",dg),("neutral",dn)):
    z=x[:,act]/s_all[act]
    print(f"  all active ({act.sum()}): mean |drop z| {nm} {np.abs(z).mean():.3f}, mean signed {z.mean():+.3f}, L2 per task {np.linalg.norm(x[:,act],axis=1).mean():.3f}")
# per-task ratio
rat=np.linalg.norm(dg[:,act],axis=1)/np.linalg.norm(dn[:,act],axis=1); print("  per-task ||goal drop||/||neutral drop|| median", np.median(rat).round(2), "min", rat.min().round(2), "max", rat.max().round(2))
# 2a. regression of goal drop on neutral drop per task, active features
print("\n2a. per task: goal drop ~ beta * neutral drop (active features, z units)")
betas=[];coss=[]
R=np.zeros_like(dg)
for t in range(len(dg)):
    a=dg[t]/s_all; b=dn[t]/s_all
    m=act
    beta=(a[m]@b[m])/(b[m]@b[m]); cos=(a[m]@b[m])/np.linalg.norm(a[m])/np.linalg.norm(b[m])
    betas.append(beta); coss.append(cos)
    R[t]=dg[t]-beta*dn[t]
betas=np.array(betas); coss=np.array(coss)
print(f"  beta median {np.median(betas):.2f} [{betas.min():.2f},{betas.max():.2f}]; cosine median {np.median(coss):.2f} [{coss.min():.2f},{coss.max():.2f}]")
sel_r,sc_r=select(R,FO); Tr=stat(sc_r); Tn=perm(R,FO,199,seed=2)
print(f"  residual LOKO: T {Tr:+.3f}, kinds above {kinds_above(sc_r)}/6, per-task-flip null 95th {np.percentile(Tn,95):+.3f}, p {(1+(Tn>=Tr).sum())/200:.3f}")
print("   per kind", {h: round(float(sc_r[h].mean()),3) for h in KINDS})
# goal drop alone (beta=0) and neutral alone
for nm,x in (("goal drop alone (clean-G)",dg),("neutral drop alone (clean-N)",dn),("neg neutral drop (N-clean)",-dn)):
    s_,c_=select(x,FO); print(f"  LOKO on {nm}: T {stat(c_):+.3f}, kinds {kinds_above(c_)}/6")
# overlap of selected features between d and residual
print("  overlap selected d vs residual per fold", [len(set(sel[h])&set(sel_r[h])) for h in KINDS])
# 2b. magnitude only
M=np.abs(dg)-np.abs(dn)
sel_m,sc_m=select(M,FO); Tm=stat(sc_m); Tnm=perm(M,FO,199,seed=3)
print(f"\n2b. magnitude |clean-G|-|clean-N|: T {Tm:+.3f}, kinds {kinds_above(sc_m)}/6, per-task-flip 95th {np.percentile(Tnm,95):+.3f}, p {(1+(Tnm>=Tm).sum())/200:.3f}")
# signed d on magnitude-selected features
print("   signed d z on magnitude-selected features (held-out):", round(np.mean([(d[kind_of==h][:,sel_m[h]]/FO[h][0][sel_m[h]]).mean() for h in KINDS]),3))
# 2d. per-feature flip null
Tpf=perm(d,FO,199,seed=4,per_feature=True)
print(f"\n2d. per-(task,feature) flip null: 95th {np.percentile(Tpf,95):+.3f}, max {Tpf.max():+.3f}; T_obs {T:+.3f}")
Tpt=perm(d,FO,199,seed=5)
print(f"    per-task flip (re-run 199): 95th {np.percentile(Tpt,95):+.3f}")
np.save("/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad/sel.npy", np.array([sel[h] for h in KINDS]))
