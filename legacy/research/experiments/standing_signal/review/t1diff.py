import json,difflib,numpy as np
P=json.load(open('<research repo>/runs/standing_signal/lc_inputs.json'))
D={r['key']:r for r in P}
fr=[]
for k in D:
    if not k.endswith('|DH'): continue
    p=k.split('|')[1]
    h=D[k]; 
    for c in ('DS','DC'):
        s=D[f'lc|{p}|{c}']
        a=h['ids'][h['region'][0]:h['region'][1]]; b=s['ids'][s['region'][0]:s['region'][1]]
        sm=difflib.SequenceMatcher(None,a,b,autojunk=False)
        same=sum(m.size for m in sm.get_matching_blocks())
        fr.append((c,len(a),len(b),same/len(b)))
for c in ('DS','DC'):
    x=[f for f in fr if f[0]==c]
    print(c,'region len DH mean',np.mean([f[1] for f in x]),'cell',np.mean([f[2] for f in x]),'share of cell region tokens identical to DH',round(np.mean([f[3] for f in x]),3))
# DS vs DC
y=[]
for k in D:
    if not k.endswith('|DS'): continue
    p=k.split('|')[1]; s=D[k]; c=D[f'lc|{p}|DC']
    a=s['ids'][s['region'][0]:s['region'][1]]; b=c['ids'][c['region'][0]:c['region'][1]]
    sm=difflib.SequenceMatcher(None,a,b,autojunk=False); y.append(sum(m.size for m in sm.get_matching_blocks())/len(a))
print('DS vs DC identical share', round(np.mean(y),3))
print(D['lc|easy_01|DS']['cuts'], D['lc|easy_01|DS']['order'], D['lc|easy_01|DS']['region'])
