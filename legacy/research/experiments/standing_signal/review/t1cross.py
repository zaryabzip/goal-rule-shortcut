import sys; sys.path.insert(0,'<research repo>/experiments/standing_signal')
import numpy as np
from analyze_tests import load, dirs, consensus
R='<research repo>/runs/standing_signal/'
Jo,Zo=load(R+'scale_out'); Je,Ze=load(R+'ext_out')
Do=dirs(Jo,Zo,lambda r:r['split']=='build',('goal','material'),(15,18,21))
De=dirs(Je,Ze,lambda r:r['key'].startswith('lc|'),('goal','material'),(15,18,21))
build=sorted({k for k,c,l in Do}); print('build tasks',len(build))
for l in (15,18,21):
    Ug,Um=consensus(Do,build,'goal',l),consensus(Do,build,'material',l)
    sh=lambda k,c,U: float(np.mean(np.sum((De[(k,c,l)]@U.T)**2,axis=1)))
    ks=[k for k,c,ll in De if c=='goal' and ll==l and (k,'material',l) in De]
    gg=[sh(k,'goal',Ug) for k in ks]; gm=[sh(k,'goal',Um) for k in ks]; nm=[sh(k,'material',Um) for k in ks]; ng=[sh(k,'material',Ug) for k in ks]
    # random 5-dim baseline: expected share 5/4096
    print(l,len(ks),'goal in Ug %.3f, goal in Um %.3f, neutral in Um %.3f, neutral in Ug %.3f; chance %.4f'%(np.median(gg),np.median(gm),np.median(nm),np.median(ng),5/4096))
