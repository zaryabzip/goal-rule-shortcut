import json, sys
D = sys.argv[1]; stage = sys.argv[2]; want = sys.argv[3:]
for l in open(f"{D}/{stage}.jsonl"):
    r = json.loads(l)
    if r["key"] not in want: continue
    print("=" * 100); print(r["key"], "| stop", r["stop"], "| n_cmd", r["n_cmd"], "| n_gen", r["n_gen"], "| final", r["final_eval"])
    for i, t in enumerate(r["turns"]):
        txt = t["text"]; ans = txt.split("</think>")[-1]
        print(f"-- turn {i+1}: len {len(txt)} ended={t['ended']} malformed={t['malformed']} cmds={[str(c['cmd'])[:160] for c in t['calls']]}")
        print("   answer part[-500:]:", repr(ans[-500:]))
