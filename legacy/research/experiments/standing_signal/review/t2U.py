import sys; sys.path.insert(0,'<research repo>/experiments/standing_signal')
import numpy as np, json
from analyze_tests import load, dirs, consensus
R='<research repo>/runs/standing_signal/'
Jo,Zo=load(R+'scale_out'); Do=dirs(Jo,Zo,lambda r:r['split']=='build',('goal','material'),(15,18,21))
build=sorted({k for k,c,l in Do}); Uz=np.load(R+'causal_U.npz'); print(Uz.files)
for c in ('goal','material'):
    for l in (15,18,21):
        A=consensus(Do,build,c,l); B=Uz[f'{c}|L{l}'].astype(np.float64)
        print(c,l,'subspace overlap (5=identical) %.3f'%np.sum((A@B.T)**2))
J=json.load(open(R+'causal_out/causal.json')); g=[r for r in J['results'] if r.get('kind')=='goalx']
print(len(g), len({r['cluster'] for r in g}), sorted({r['cluster'] for r in g})[:6])
