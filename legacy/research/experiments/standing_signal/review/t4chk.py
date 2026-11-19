import json
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B',local_files_only=True)
P=json.load(open('<research repo>/runs/standing_signal/use_inputs.json'))
from collections import Counter
c=Counter(); n=Counter()
for r in P:
    if r['design']!='S': continue
    rep=tok.decode(r['ids'][r['prompt_end']:]); g=r['cell'] if r['cell'] in ('SB','SN') else 'BN/NN'
    n[g]+=1; c[g]+=('check.py' in rep)
print('S replies (teacher-forced) mentioning check.py:',dict(c),'of',dict(n))
