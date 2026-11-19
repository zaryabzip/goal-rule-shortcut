import json, numpy as np, sys
from pathlib import Path
REPO = Path("<research repo>")
sys.path.insert(0, str(REPO/"experiments/standing_signal")); import seqs
tok = seqs.tokenizer()
P = json.load(open(REPO/"runs/standing_signal/sae2_inputs.json"))
Z = np.load(REPO/"runs/standing_signal/sae2_out/sae2_qwenscope_L18.npz")
S = np.load("/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad/task_arrays.npz")
Cr,Gr,Nr,Cs,Gs,Ns,kind_of = [S[k] for k in "Cr Gr Nr Cs Gs Ns kind_of".split()]
KINDS="ABCDEF"
tasks = sorted({(r["kind"], r["family"]) for r in P})
d_req=Nr-Gr
s_all=Cr.mean(0)+1e-3; act=(Cr>0).mean(0)>=0.25; z=d_req/s_all
med=np.stack([np.median(z[kind_of==kd],0) for kd in KINDS]); cnt=(med>0.1).sum(0); mean=med.mean(0); cand=np.where(act)[0]
top=cand[np.lexsort((-mean[cand],-cnt[cand]))][:12]
sel=np.load("/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad/sel.npy")
union=sorted(set(top)|set(sel.ravel()))
fmax=Z["fmax"].astype(np.float32); farg=Z["farg"]
cc=Z["clean_content"].astype(np.float32); cm=Z["clean_markup"].astype(np.float32); cr=Z["clean_reply"].astype(np.float32)
req=[k for k,r in enumerate(P) if r["variant"]=="goal" and r["order"]==1]   # one transcript per task
cat_counts={"cmd":0,"out":0}
print("feature | tasks(48) w/ content mean>0 | distinct peak tokens over tasks w/ fmax>=0.3*max | mean clean content/markup/reply | peak class cmd/out")
for j in union:
    mx=fmax[req,j].max()
    on=[k for k in req if fmax[k,j]>=0.3*mx and fmax[k,j]>0]
    toks=[]; cls={1:0,2:0}
    for k in on:
        p=int(farg[k,j]); lo=P[k]["region"][0]; c=P[k]["classes"][p-lo]; cls[c]=cls.get(c,0)+1
        toks.append(tok.decode(P[k]["ids"][p:p+1]))
    from collections import Counter
    tc=Counter(toks).most_common(5)
    print(f" f{j}{'*' if j in top else ' '}: {(cc[req,j]>0).sum():2d} | n_on {len(on):2d} {tc} | {cc[req,j].mean():.3f}/{cm[req,j].mean():.3f}/{cr[req,j].mean():.3f} | {cls.get(1,0)}/{cls.get(2,0)}")
