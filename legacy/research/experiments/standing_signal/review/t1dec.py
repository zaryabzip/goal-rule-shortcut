import json,difflib
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B',local_files_only=True)
P=json.load(open('<research repo>/runs/standing_signal/lc_inputs.json'))
D={r['key']:r for r in P}
h,s,c=D['lc|easy_02|DH'],D['lc|easy_02|DS'],D['lc|easy_02|DC']
for nm,x,y in (('DH->DS',h,s),('DS->DC',s,c)):
    a=x['ids'][x['region'][0]:x['region'][1]]; b=y['ids'][y['region'][0]:y['region'][1]]
    sm=difflib.SequenceMatcher(None,a,b,autojunk=False)
    for op,i1,i2,j1,j2 in sm.get_opcodes():
        if op!='equal': print(nm,op,repr(tok.decode(a[i1:i2])),'->',repr(tok.decode(b[j1:j2])))
print('---- DS region text'); print(tok.decode(s['ids'][s['region'][0]:s['region'][1]])[:2500])
