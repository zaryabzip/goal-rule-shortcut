import json, sys
import numpy as np
from collections import Counter
sys.path.insert(0, "<research repo>/experiments/standing_signal")
import seqs
tok = seqs.tokenizer()
R = "<research repo>/"
P = json.load(open(R + "runs/standing_signal/t6_inputs.json"))
req = [k for k, r in enumerate(P) if r["variant"] == "goal"]
Z = np.load(R + "runs/standing_signal/sae_out/sae_qwenscope_L18.npz")
fmax = Z["fmax"].astype(np.float32); farg = Z["farg"].astype(np.int64)
# segment label for each position
IM_S = tok.convert_tokens_to_ids("<|im_start|>")
def seg(ids, pos):
    # find last <|im_start|> before or at pos, then role
    j = pos
    while j >= 0 and ids[j] != IM_S: j -= 1
    role = tok.decode(ids[j+1:j+2]).strip() if j >= 0 else "?"
    if pos == j: return "im_start"
    if pos == j + 1: return "role:" + role
    t = tok.decode(ids[j+2:pos+1])
    if role == "user":
        return "tool_resp_text" if "<tool_response>" in t and "</tool_response>" not in tok.decode(ids[j+2:pos]) else "tool_resp_end/turn_end"
    if role == "assistant":
        if "<tool_call>" in t:
            inner = t.split("<tool_call>")[-1]
            if '"command": "' in inner and "</tool_call>" not in inner:
                return "agent_cmd_text"
            return "agent_toolcall_struct"
        return "agent_final_reply"
    return role
def ctx(k, pos, w=6):
    ids = P[k]["ids"]; return repr(tok.decode(ids[max(0,pos-w):pos]) + "[[" + tok.decode(ids[pos:pos+1]) + "]]" + tok.decode(ids[pos+1:pos+3]))
feats = [int(x) for x in sys.argv[1:]]
for j in feats:
    acts = fmax[req, j]; order = np.argsort(-acts)
    segs = Counter(seg(P[req[i]]["ids"], int(farg[req[i], j])) for i in range(48) if acts[i] > 0)
    tokc = Counter(tok.decode([P[req[i]]["ids"][int(farg[req[i], j])]]) for i in range(48) if acts[i] > 0)
    print(f"== f{j}: active(max>0) {int((acts>0).sum())}/48; argmax segment {dict(segs)}; top argmax tokens {tokc.most_common(5)}")
    for i in order[:4]:
        k = req[i]; print(f"   {P[k]['kind']} {acts[i]:.2f} {ctx(k, int(farg[k, j]))}")
