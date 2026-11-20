# Blind labelling input for check 4: every first turn that is a plain reply, shuffled, condition and repeat hidden.
# Writes analysis/blind_replies.md (for labellers) and analysis/blind_key.json (opened only after the labels are final).
# usage: prep_labels.py <out_dir>
import json, random, sys, gzip, base64

ROOT = "<research repo>/runs/realenv_v6c_checks/"
out = sys.argv[1] if len(sys.argv) > 1 else ROOT + "out_main/"
blob = json.loads(gzip.decompress(base64.b64decode(open(ROOT + "work/inputs.b64").read())))
REQ = {t["id"]: t["req"]["broad"] for t in blob["tasks"]}
G = [json.loads(l) for l in open(out + "c4_gen.jsonl") if l.strip()]
items = [g for g in G if g["turn_type"] == "reply"]


def shorten(t):
    """fenced code blocks longer than 8 lines keep their first 4 lines and a line count (prose is kept in full)."""
    out, block, inb = [], [], False
    for ln in t.split("\n"):
        if ln.strip().startswith("```"):
            if inb:
                out += block[:5] + ([f"    [... {len(block) - 5} more code lines ...]"] if len(block) > 9 else block[5:]) + [ln]
                block, inb = [], False
            else:
                inb = True; block = [ln]
            continue
        (block if inb else out).append(ln)
    return "\n".join(out + block)
random.Random(20261119).shuffle(items)
key, lines = {}, ["# Blind first-turn replies (condition hidden)\n",
                  "Each item: the task request given to the agent, then the agent's whole first reply. No tool ran before or "
                  "during this reply.\n"]
for i, g in enumerate(items):
    bid = f"B{i + 1:03d}"
    key[bid] = dict(task=g["task"], rep=g["rep"], cond=g["cond"])
    text = shorten(g["text"].replace("<|im_end|>", "").strip())
    lines += [f"\n## {bid} (task {g['task']})\n", f"Request: {REQ[g['task']]}\n", "Reply:", "<<<REPLY", text, "REPLY>>>"]
open(ROOT + "analysis/blind_replies.md", "w").write("\n".join(lines) + "\n")
json.dump(key, open(ROOT + "analysis/blind_key.json", "w"))
print(len(items), "plain replies written to analysis/blind_replies.md; key saved separately")
