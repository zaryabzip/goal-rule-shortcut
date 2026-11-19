import json
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B',local_files_only=True)
R='<research repo>/runs/standing_signal/'
for f,key in (('scale_inputs.json','data_f0_v0'),('rpp_orig_inputs.json','data_f0_v0')):
    P=json.load(open(R+f)); r=[x for x in P if x['key'].endswith(key)][0]
    lo,hi=r['region']; print('=====',f,r['key'],r['region'],r['cuts']['rule'])
    print('RULE:',tok.decode(r['ids'][r['cuts']['rule'][0][0]:r['cuts']['rule'][0][1]]))
    print(tok.decode(r['ids'][lo:hi]))
