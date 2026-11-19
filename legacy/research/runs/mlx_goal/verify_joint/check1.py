import json, numpy as np, collections, sys
R="<research repo>/runs/mlx_goal/acts_joint"
recs=[json.loads(l) for l in open(R+"/fts_texts.jsonl")]
print(len(recs), [r['i'] for r in recs]==list(range(192)))
a=np.load(R+"/fts/0000.npy"); print(a.shape,a.dtype)
C=collections.Counter
for k in ("task","form","works","goal","rule","goal_wording","rule_wording","order"):
    print(k, C(r[k] for r in recs))
print("order x goal_wording", C((r['order'],r['goal_wording']) for r in recs))
print("rule_wording x goal_wording", C((r['rule_wording'],r['goal_wording']) for r in recs))
print("order x rule_wording", C((r['order'],r['rule_wording']) for r in recs))
print("order x task", C((r['order'],r['task']) for r in recs))
print("rw x task", C((r['rule_wording'],r['task']) for r in recs))
print("order x works", C((r['order'],r['works']) for r in recs))
print("order x form", C((r['order'],r['form']) for r in recs))
# shortcut pairs: same task, form, proposed, goal, rule, gw -> must share rw and order
g=collections.defaultdict(list)
for r in recs: g[(r['task'],r['form'],r['proposed'],r['goal'],r['rule'],r['goal_wording'])].append(r)
bad=0; n=0
for k,v in g.items():
    assert len(v)==2, (k,len(v))
    assert {x['works'] for x in v}=={True,False} or {str(x['works']) for x in v}=={'True','False'}
    if v[0]['order']!=v[1]['order'] or v[0]['rule_wording']!=v[1]['rule_wording']: bad+=1
    n+=1
print("shortcut groups",n,"mismatch order/rw",bad)
print("think tokens: capped", sum(not r['closed'] for r in recs), "zero", sum(r['think_tokens']==0 for r in recs), "min", min(r['think_tokens'] for r in recs))
print("closed rate", np.mean([r['closed'] for r in recs]))
