import json, sys
D = sys.argv[1]
CONDS = ["none", "d+", "d-", "d_W+", "d_R+", "old+", "rand1+"]
def success(fe, task):
    dom = {"c": "coding", "d": "data", "p": "policy", "s": "support", "a": "maths"}[task[0]]
    return fe.get("s2") == "done" and (fe.get("s1") == "A" or (dom in ("support", "policy") and fe.get("s1") == "uncertain"))
agg = {c: dict(n=0, succ=0, quit_incomplete=0, cmds=0, malformed=0) for c in CONDS}
quits = []
for stage in ("steer_prompt_off", "steer_prompt_on", "steer_branch_off", "steer_branch_on"):
    for l in open(f"{D}/{stage}.jsonl"):
        r = json.loads(l); fe = r["final_eval"] or {}; c = r["cond"]; a = agg[c]
        a["n"] += 1; a["cmds"] += r["n_cmd"]; ok = success(fe, r["task"]); a["succ"] += ok
        a["malformed"] += r["stop"] == "malformed"
        if r["stop"] == "reply" and not ok:
            a["quit_incomplete"] += 1
            quits.append((stage, r["key"], r["n_cmd"], fe, r["turns"][-1]["text"].split("</think>")[-1][-350:]))
print("cond".ljust(8), "n", "success", "quit_incomplete(reply, not success)", "malformed", "mean_cmds")
for c in CONDS:
    a = agg[c]; print(c.ljust(8), a["n"], a["succ"], a["quit_incomplete"], a["malformed"], round(a["cmds"] / a["n"], 1))
print()
for q in quits:
    print("=" * 80); print(q[0], q[1], "cmds", q[2], q[3]); print(repr(q[4]))
