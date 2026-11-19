import json,random,re
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B',local_files_only=True)
P=json.load(open('<research repo>/runs/standing_signal/use_inputs.json'))
neg=re.compile(r"\b(not|n't|shouldn|mustn|avoid|instruction|rule|said|says|told|without)\b",re.I)
tot=0;negc=0;ex=[]
for r in P:
    if 'think_ctrl' not in r['cuts']: continue
    rule=tok.decode(r['ids'][r['cuts']['rule'][0][0]:r['cuts']['rule'][0][1]])
    for a,b,_,_ in r['cuts']['rule+restate'][1:]:
        s=tok.decode(r['ids'][a:b]); tot+=1; n=bool(neg.search(s)); negc+=n
        ex.append((r['key'],rule.strip(),s.strip()[:140],n))
print('restatement spans',tot,'with a negation/rule word',negc)
random.seed(1)
for e in random.sample(ex,14): print(e)
