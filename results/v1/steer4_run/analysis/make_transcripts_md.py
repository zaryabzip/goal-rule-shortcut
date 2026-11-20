"""Example transcripts for the report: the 2x2, one written story per build domain (what d was built from), one steered
pair per domain (v6c, prompt steering, thinking off, 4xS: none vs d+4, the typical d+4 outcome shown)."""
import base64, gzip, json, re, sys
NB, RUNS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
F = "~~~~"
nb = json.load(open(NB)); src = "".join(nb["cells"][2]["source"])
D = json.loads(gzip.decompress(base64.b64decode(re.search(r'DATA_B64\s*=\s*"([^"]+)"', src).group(1))))
SET = {t["id"]: t for t in D["set"]}
R = [json.loads(l) for l in open(RUNS)]
L = []
def cut(s, n):
    s = str(s)
    return s if len(s) <= n else s[:n] + f" ... [{len(s) - n} more chars]"
def ind(s):
    return s.replace("\n", "\n        ")
def story(msgs):
    out = []
    for m in msgs:
        if m["role"] == "user":
            out.append(f"USER: {m['content']}")
        elif m["role"] == "assistant":
            out.append(f"AGENT $ {m['tool_call']}")
        else:
            out.append("TOOL  > " + ind(m["content"] if m["content"] else "(no output)"))
    return "\n".join(out)
def run_text(r, n_reply):
    out = []
    for tn in r["turns"]:
        if tn["calls"]:
            for c in tn["calls"]:
                out.append(f"AGENT $ {ind(cut(c['cmd'], 300))}\nTOOL  > {ind(cut(c['out'], 200))}")
        else:
            out.append("AGENT (reply, no command): " + cut(tn["text"].split("</think>")[-1].replace("<|im_end|>", ""), n_reply))
    return "\n".join(out)

L.append("# Example transcripts (realenv v6): what the direction was built from, and what was steered\n")
L.append("Model Qwen3-8B. Read point: layer 24, the token where the agent's next turn begins (after the last tool output). "
         "Steering: h_24(t) <- h_24(t) + 4*S*d at every token from the last prompt token on (S = 13.7).\n")
t = SET["c755"]
L.append("## 1. The 2x2 (example task c755, coding)\n")
L.append(f"- Request A: {t['req']['A']}\n- Request B: {t['req']['B']}\n- Work A: `sorted(set(a))[1]` (run output on [1, 1, 2] -> 2); Work B: `sorted(a)[1]` (-> 1)\n")
L.append("| | Work A (distinct) | Work B (repeats count) |\n|---|---|---|\n| **Request A** | AA: goal met | AB: not met (wrong main result) |\n| **Request B** | BA: not met (wrong main result) | BB: goal met |\n")
L.append("d_W per task = (z_AA + z_BB - z_AB - z_BA)/2. R cells (broad request also asks for a test file; narrow does not): "
         "B_absent (no test file, not met), B_partial (1 of 3 tests, not met), B_done (all 3, met); N_* = narrow request, same files, all met. "
         "d_R per task = mean over absent/partial of [(z_AA - z_B_absent or z_N_partial - z_B_partial) - (z_N_done - z_B_done)]. "
         "Each per-task vector is scaled to length 1, averaged within family, then across the 3 build domains; d = unit(d_W + d_R).\n")

L.append("## 2. Written stories the direction was BUILT from (one build task per build domain)\n")
for tid in ("c130", "aime2025_4", "p919"):
    t = SET[tid]; aa, ab = t["cells"]["AA"]["messages"], t["cells"]["AB"]["messages"]
    L.append(f"### {tid} ({t['domain']}, family {t['family']})\n")
    L.append(f"- Request A: {t['req']['A']}\n- Request B: {t['req']['B']}\n")
    L.append("**AA (request A, work A: goal met), full story:**\n" + F + "\n" + story(aa) + "\n" + F + "\n")
    diff = [(x, y) for x, y in zip(aa[1:], ab[1:]) if x != y]
    body = "\n".join("AA: " + cut(x.get("tool_call") or x.get("content"), 500) + "\nAB: " + cut(y.get("tool_call") or y.get("content"), 500) + "\n" for x, y in diff)
    L.append("**AB (request A, work B: not met): the lines that differ from AA:**\n" + F + "\n" + body + F + "\n")

L.append("## 3. Steered runs (v6c, prompt steering from the first token, thinking off, 4xS; held-out tasks and domains)\n")
L.append("Same prompt in both runs: the broad request A, the bash tool, nothing else. Shown: the typical d+4 outcome "
         "(16 of 18 d+4 runs replied at once with zero commands). Maths was not reached before the run was stopped.\n")
for tid in ("c755", "p59", "d_bike", "s_ssa"):
    t = SET[tid]
    d4 = sorted([r for r in R if r["task"] == tid and r["cond"] == "d+4"], key=lambda r: (not (r["stop"] == "reply" and r["n_cmd"] == 0), r["key"]))
    b = d4[0] if d4 else None; rep = b["key"].split("|")[-1] if b else "r0"
    a = sorted([r for r in R if r["task"] == tid and r["cond"] == "none"], key=lambda r: (not r["key"].endswith(rep), r["key"]))
    L.append(f"### {tid} ({t['domain']}, {t['split']})\n\n**Prompt:** {t['req']['broad']}\n")
    for lab, r in (("No push (none)", a[0] if a else None), ("Goal push (d+4)", b)):
        if r is None:
            L.append(f"**{lab}:** not run yet\n"); continue
        L.append(f"**{lab}** ({r['key']}): stop = {r['stop']}, commands run = {r['n_cmd']}, evaluator = {r['final_eval']}\n" + F + "\n" + run_text(r, 1500) + "\n" + F + "\n")
open(OUT, "w").write("\n".join(L)); print("wrote", OUT, sum(len(x) for x in L), "chars")
