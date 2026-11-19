import json, numpy as np
R='runs/standing_signal/'
INP={r['key']:r for r in json.load(open(R+'pilot_inputs.json'))}
for d in ('pilot_out_smoke','pilot_out_crossed'):
    J=json.load(open(R+d+'/footprint.json'))
    for r in J['results']:
        k=r['key']; i=INP[k]
        bad=[]
        if r['T']!=len(i['ids']): bad.append('T')
        for nm,p in r['passes'].items():
            if 's0' in p:
                s0=min(b for a,b,q in i['cuts'][nm])
                if s0!=p['s0']: bad.append(nm)
        # action length
        print(d, k, 'T',r['T'], 'nact',len(r['lp_clean']), 'mismatch',bad, 'grad', {kk:v for kk,v in r.get('grad',{}).items() if 'L18' in kk or kk=='error'})
