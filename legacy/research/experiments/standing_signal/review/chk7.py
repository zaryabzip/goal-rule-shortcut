import json, numpy as np
R='runs/standing_signal/'
INP={r['key']:r for r in json.load(open(R+'pilot_inputs.json'))}
J=json.load(open(R+'pilot_out_crossed/footprint.json'))['results']
for idx,r in enumerate(J):
    k=r['key']; i=INP[k]; z=np.load(R+f'pilot_out_crossed/footprint_{idx:02d}.npz')
    hn=z[f'{k}|hn'].astype(np.float32); l=18
    ok=hn[l]<10*np.median(hn[l])
    g0=i['cuts']['goal'][0][0]
    um_end=next(t for t in range(g0,len(i['ids'])) if i['ids'][t]==151645)+1
    pe=i['prefix_end']; m100=i['cuts']['material'][0][1]+100
    out=[]
    for nm in ('goal','material'):
        fn=z[f'{k}|{nm}|fn'].astype(np.float32); s0=r['passes'][nm]['s0']
        v=ok.copy(); v[:s0]=False; e=(fn[l]**2)*v; E=e.sum()
        out.append(f"{nm}: user-msg {e[:um_end].sum()/E:.2f}, to mat+100 {e[um_end:m100].sum()/E:.2f}, S2 region {e[m100:pe].sum()/E:.2f}, thinking+reply {e[pe:].sum()/E:.2f}")
    print(k.split('|')[1], 'user msg ends',um_end, ' | '.join(out))
