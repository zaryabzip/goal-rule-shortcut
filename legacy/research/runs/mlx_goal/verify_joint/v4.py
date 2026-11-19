exec(open('v2.py').read().split("rng=np.random")[0])
# alternative thinking-built readouts, held-out task: (a) shrinkage-whitened mean difference (LDA-like) on paired diffs,
# (b) direction restricted to top-k PCs of the fts/mean case cloud
def lda_dir(D, lam):
    C=np.cov(D.T) if False else None
    # work in sample space: D (m x p); covariance of diffs minus mean; (S + lam I)^-1 mu via Woodbury
    mu=D.mean(0); X=D-mu; m=len(D)
    # (X^T X/m + lam I)^-1 mu = (1/lam)(mu - X^T (m*lam I + X X^T)^-1 X mu)
    G=X@X.T; v=np.linalg.solve(m*lam*np.eye(m)+G, X@mu)
    return (mu - X.T@v)/lam
for L in (12,16,20,24,28):
    x=F[:,1,L].astype(np.float64); row=[]
    sc=np.var(x,0).mean()
    for f in FS:
        res={}
        for lam_rel in (0.1,1.0):
            acc=[]
            for t in tasks:
                tr=[p for p in Pf[f] if fm[p[0]]["task"]!=t]; te=[p for p in Pf[f] if fm[p[0]]["task"]==t]
                D=np.array([x[i]-x[j] for i,j in tr]); d=lda_dir(D, lam_rel*sc)
                acc+=[(x[i]-x[j])@d>0 for i,j in te]
            res[lam_rel]=np.mean(acc)
        # PCA top-10 restriction
        acc=[]
        for t in tasks:
            tr=[p for p in Pf[f] if fm[p[0]]["task"]!=t]; te=[p for p in Pf[f] if fm[p[0]]["task"]==t]
            tri=sorted({k for p in tr for k in p}); Xc=x[tri]-x[tri].mean(0)
            U,S,Vt=np.linalg.svd(Xc,full_matrices=False); V=Vt[:10]
            d=direc(x,fm,tr,f); d=V.T@(V@d)
            acc+=[(x[i]-x[j])@d>0 for i,j in te]
        row.append(f"{f} lda.1 {res[0.1]:.2f} lda1 {res[1.0]:.2f} pc10 {np.mean(acc):.2f}")
    print(L," | ".join(row))
