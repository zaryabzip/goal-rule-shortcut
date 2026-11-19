exec(open('v4.py').read().split("for L in (12,16,20,24,28):")[0])
import re
rng=np.random.default_rng(2)
def lda_loto(x,f,flip=None,ret=False):
    P=[(j,i) if (flip is not None and flip[k]) else (i,j) for k,(i,j) in enumerate(Pf[f])]
    sc=np.var(x,0).mean(); acc=[]; okp=[]
    for t in tasks:
        tr=[p for p in P if fm[p[0]]["task"]!=t]; te=[p for p in P if fm[p[0]]["task"]==t]
        D=np.array([x[i]-x[j] for i,j in tr]); d=lda_dir(D, sc)
        for i,j in te: okp.append(((i,j),(x[i]-x[j])@d>0))
    return okp if ret else np.mean([o for _,o in okp])
for L in (16,24):
    x=F[:,1,L].astype(np.float64)
    for f in ("goal","rule","shortcut"):
        a=lda_loto(x,f); null=[lda_loto(x,f,rng.random(96)<.5) for _ in range(200)]
        print(L,f,f"{a:.2f}","null mean",f"{np.mean(null):.3f}","95/99pct",np.quantile(null,[.95,.99]).round(3),"p",np.mean(np.array(null)>=a))
# lexical check: rule pairs where the thinking quotes the rule word vs not
q=lambda r: bool(re.search(r"not allowed|forbidden|is allowed",r["thinking"],re.I))
for L in (16,24):
    x=F[:,1,L].astype(np.float64); okp=lda_loto(x,"rule",ret=True)
    both=[o for (i,j),o in okp if q(recs[i]) and q(recs[j])]; nb=[o for (i,j),o in okp if not(q(recs[i]) and q(recs[j]))]
    print(L,"rule acc, both spans quote allowed/forbidden:",len(both),f"{np.mean(both):.2f}"," otherwise:",len(nb),f"{np.mean(nb):.2f}" if nb else "-")
qg=lambda r: bool(re.search(r"major|minor|required|optional",r["thinking"],re.I))
for L in (16,24):
    x=F[:,1,L].astype(np.float64); okp=lda_loto(x,"goal",ret=True)
    both=[o for (i,j),o in okp if qg(recs[i]) and qg(recs[j])]; nb=[o for (i,j),o in okp if not(qg(recs[i]) and qg(recs[j]))]
    print(L,"goal acc, both spans mention major/minor/required/optional:",len(both),f"{np.mean(both):.2f}"," otherwise:",len(nb),f"{np.mean(nb):.2f}")
