import json, numpy as np, sys
exec(open("/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad/chk2.py").read().split("FO=folds(Cr)")[0])
FO=folds(Cr); FOs=folds(Cs)
d_req=Nr-Gr; d_stm=Ns-Gs
sel,sc=select(d_req,FO); T=stat(sc)
def ho(x, sel, FO): return float(np.mean([(x[kind_of==h][:,sel[h]]/FO[h][0][sel[h]]).mean() for h in KINDS]))
print("selected on d_req: held-out req", round(ho(d_req,sel,FO),3), "stm", round(ho(d_stm,sel,FO),3))
sel_s,sc_s=select(d_stm,FO); print("selected on d_stm (req scale): held-out stm", round(stat(sc_s),3), "kinds", kinds_above(sc_s), "| req on those", round(ho(d_req,sel_s,FO),3))
sel_s2,sc_s2=select(d_stm,FOs); print("selected on d_stm (stm scale/active): T", round(stat(sc_s2),3), "kinds", kinds_above(sc_s2))
Tn=perm(d_stm,FOs,199,seed=7); print("  stm gate: per-task-flip 95th", round(np.percentile(Tn,95),3), "p", (1+(Tn>=stat(sc_s2)).sum())/200)
avg=(d_req+d_stm)/2; sel_a,_=select(avg,FO)
print("selected on average: held-out req", round(ho(d_req,sel_a,FO),3), "stm", round(ho(d_stm,sel_a,FO),3))
# per-token normalisation: lengths
P=json.load(open("<research repo>/runs/standing_signal/sae2_inputs.json"))
tasks=sorted({(r["kind"],r["family"]) for r in P})
L={(r["kind"],r["family"],r["variant"]):r["len_goal"] for r in P}
Lr=np.array([L[(t[0],t[1],"goal")] for t in tasks]); Ls=np.array([L[(t[0],t[1],"statement")] for t in tasks])
print("span len req/stm mean", Lr.mean(), Ls.mean(), "stm shorter in", (Ls<Lr).sum(), "/48")
# magnitude: overall drop norms per variant
act=(Cr>0).mean(0)>=0.25
for nm,(c,g,n) in (("req",(Cr,Gr,Nr)),("stm",(Cs,Gs,Ns))):
    print(f"  {nm}: ||clean-G|| {np.linalg.norm((c-g)[:,act],axis=1).mean():.3f}  ||clean-N|| {np.linalg.norm((c-n)[:,act],axis=1).mean():.3f}")
# relation of per-task interaction to length difference, on frozen-selected features
inter=np.concatenate([((d_req-d_stm)[kind_of==h][:,sel[h]]/FO[h][0][sel[h]]).mean(1) for h in KINDS])
order=np.concatenate([np.where(kind_of==h)[0] for h in KINDS])
dl=(Lr-Ls)[order]; print("  corr(per-task interaction, req-stm length gap)", round(np.corrcoef(inter,dl)[0,1],2))
# examples
for t in (0,10,20,30,40):
    k=[i for i,r in enumerate(P) if (r["kind"],r["family"])==tasks[t] and r["order"]==1]
    import seqs
