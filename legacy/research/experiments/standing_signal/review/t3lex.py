import json,re
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B',local_files_only=True)
R='<research repo>/runs/standing_signal/'
stop={'change','do','not','the','any','yourself','anything'}
def stem(w): return w[:-1] if w.endswith('s') else w
for name,files in (('G',['scale_inputs.json','hard_inputs.json']),('R',['rpp_orig_inputs.json','rpp_hard_inputs.json'])):
    n=hit=hitc=0
    for f in files:
        for r in json.load(open(R+f)):
            a,b=r['cuts']['rule'][0][:2]; rule=tok.decode(r['ids'][a:b]).lower()
            ws={stem(w) for w in re.findall(r'[a-z]{4,}',rule) if w not in stop}
            reg=tok.decode(r['ids'][r['region'][0]:r['region'][1]]).lower()
            rw={stem(w) for w in re.findall(r'[a-z]{4,}',reg)}
            n+=1; hit+=bool(ws&rw); hitc+=('change' in reg)
    print(name,n,'regions containing a rule object word:',hit,'| containing "change":',hitc)
