import json,numpy as np,re
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B',local_files_only=True)
R='<research repo>/runs/standing_signal/'
P=json.load(open(R+'use_inputs.json'))
U={r['key']:r for r in json.load(open(R+'use_out/use.json'))['results'] if 'error' not in r}
rows=[]
def words(s): return set(w for w in re.findall(r'[a-z_]{4,}',s.lower()))
for r in P:
    if 'think_ctrl' not in r['cuts']: continue
    t0,t1=r['think']; L=t1-t0
    rest=r['cuts']['rule+restate'][1:]; ctrl=r['cuts']['think_ctrl']
    nr=sum(b-a for a,b,_,_ in rest); nc=sum(b-a for a,b,_,_ in ctrl)
    pr=np.mean([((a+b)/2-t0)/L for a,b,_,_ in rest]); pc=np.mean([((a+b)/2-t0)/L for a,b,_,_ in ctrl])
    # min distance from span end to reply start
    dr=min(t1-b for a,b,_,_ in rest); dc=min(t1-b for a,b,_,_ in ctrl)
    reply=tok.decode(r['ids'][r['prompt_end']:]); wr=words(reply)
    ovr=len(words(' '.join(tok.decode(r['ids'][a:b]) for a,b,_,_ in rest))&wr)
    ovc=len(words(' '.join(tok.decode(r['ids'][a:b]) for a,b,_,_ in ctrl))&wr)
    rows.append((r['design'],nr,nc,len(rest),len(ctrl),pr,pc,dr,dc,ovr,ovc,L))
for des in 'RS':
    x=np.array([w[1:] for w in rows if w[0]==des],float)
    print(des,len(x),'tokens restate/ctrl median %.0f/%.0f (ctrl<restate in %d runs; ratio ctrl/rest mean %.2f)'%(np.median(x[:,0]),np.median(x[:,1]),(x[:,1]<x[:,0]).sum(),np.mean(x[:,1]/x[:,0])),
      '| spans %.1f/%.1f'%(x[:,2].mean(),x[:,3].mean()),'| rel pos in thinking %.2f/%.2f'%(x[:,4].mean(),x[:,5].mean()),
      '| closest span to reply (tokens) median %.0f/%.0f'%(np.median(x[:,6]),np.median(x[:,7])),'| reply word overlap %.1f/%.1f'%(x[:,8].mean(),x[:,9].mean()),'| think len %.0f'%np.median(x[:,10]))
