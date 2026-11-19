import numpy as np, json
exec(open("/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad/chk2.py").read().split("FO=folds(Cr)")[0])
FO=folds(Cr); d=Nr-Gr
for nm,sg in (("falling",1),("rising",-1)):
    sel,_=select(d,FO,sign=sg)
    ss=[];rd=[];rz=[]
    for h in KINDS:
        s=FO[h][0]; j=sel[h]; te=kind_of==h
        ss+=list(s[j]); rd+=list(np.abs(d[te][:,j]).mean(0)); rz.append((sg*d[te][:,j]).mean())
    print(f"{nm}: median s {np.median(ss):.3f}, median raw |d| {np.median(rd):.4f}, mean signed raw d (held-out) {np.mean(rz):+.4f}")
M=np.abs(Cr-Gr)-np.abs(Cr-Nr); selm,_=select(M,FO)
print("magnitude-selected: median s", np.median(np.concatenate([FO[h][0][selm[h]] for h in KINDS])).round(3))
P=json.load(open("<research repo>/runs/standing_signal/sae2_inputs.json"))
c=np.concatenate([np.array(r["classes"]) for r in P if r["variant"]=="goal" and r["order"]==1])
print("content tokens: command", (c==1).sum(), "tool output", (c==2).sum(), "frac cmd", round((c==1).sum()/((c==1).sum()+(c==2).sum()),2))
