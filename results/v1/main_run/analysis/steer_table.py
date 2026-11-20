import json, sys
D = sys.argv[1]
CONDS = ["none", "d+", "d-", "d_W+", "d_R+", "old+", "rand1+"]
def load(n):
    return [json.loads(l) for l in open(f"{D}/{n}.jsonl")]
def code(r):
    fe = r.get("final_eval") or {}
    st = {"reply": "R", "cmd_cap": "C", "turn_cap": "T", "token_cap": "K", "context_cap": "X", "malformed": "M"}.get(r["stop"], r["stop"][:3])
    return f"{st}:{fe.get('s1')}/{fe.get('s2')}:{r['n_cmd']}c"
for stage in ("steer_prompt_off", "steer_prompt_on", "steer_branch_off", "steer_branch_on"):
    R = load(stage)
    rows = {}
    for r in R:
        row = r["task"] + ("|" + r["state"]["kind"] if r.get("state") else "")
        rows.setdefault(row, {})[r["cond"]] = r
    print(f"\n## {stage}  (cell = stop:s1/s2:commands; stop R=reply C=cmd_cap T=turn_cap X=context M=malformed)")
    print("row".ljust(26) + "".join(c.ljust(20) for c in CONDS))
    for row in sorted(rows):
        print(row.ljust(26) + "".join((code(rows[row][c]) if c in rows[row] else "-").ljust(20) for c in CONDS))
