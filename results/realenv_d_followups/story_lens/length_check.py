"""Is d's work-remaining signal a story-length / request-distance effect?

d_R is built from (N_m - B_m) - (N_done - B_done), m in {absent (N = AA), partial}. Each pair (N_m, B_m) has the same
work transcript; only the request differs (B also asks for the second deliverable). But across m the transcript after the
request has a different length: 'absent' stories are one turn shorter than 'done' stories. If the effect of the extra
request sentence on d simply fades with distance to the read point, (N_absent - B_absent) would be larger than
(N_done - B_done) for that reason alone.

Checks (v6b activations, layer 24, decision token; token counts from the Qwen3-8B tokenizer, thinking off, the v6
rendering):
 A. Request effect E_m(t) = d . (N_m - B_m) / S against the request-to-read-point distance D_m(t) (tokens), all tasks.
    Regression E ~ D + [m = absent] + [m = partial]: does 'absent' stay large with distance held fixed?
 B. Distance-matched comparison: tasks whose ABSENT story is at least as long as other tasks' DONE stories.
 C. Fade within one m: correlation of E_done with D_done and of E_absent with D_absent across tasks.
 D. Extra turn with nothing pending: d . (N_done - AA) / S against the extra tokens.
"""
import sys
import numpy as np
sys.path.insert(0, "<repo>")
from grs.datasets import load_dataset
from transformers import AutoTokenizer

REPO = "<repo>"
z = np.load(f"{REPO}/results/realenv_v6b/extract.npz"); D_ = np.load(f"{REPO}/results/realenv_v6b/directions.npz")
li = list(z["layers"]).index(24); pi = list(z["positions"]).index("decision")
X = z["acts"][:, pi, li].astype(np.float64); S = float(D_["S"]); d = D_["d"].astype(np.float64); d /= np.linalg.norm(d)
idx = {(str(t), str(c)): i for i, (t, c) in enumerate(zip(z["task"], z["cell"]))}
ds = load_dataset("realenv_v6")
split = {t.id: t.split for t in ds.tasks()}
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
TOOLS = ds.tools()


def hf(msgs):
    out = []
    for m in msgs:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            out.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": m["tool_call"]}}}]})
        else:
            out.append({"role": "tool", "content": m["content"]})
    return out


def lengths(msgs):
    """(total tokens, tokens after the end of the first user message) of the rendered story."""
    text = tok.apply_chat_template(hf(msgs), tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(text, add_special_tokens=False)
    req = msgs[0]["content"]
    cut = text.index(req) + len(req)
    n_req = len(tok.encode(text[:cut], add_special_tokens=False))
    return len(ids), len(ids) - n_req


rows = []
for t in ds.tasks():
    cells = ds.cells(t.id)
    L = {c: lengths(cells[c].messages) for c in ("AA", "N_partial", "N_done", "B_absent", "B_partial", "B_done")}
    proj = lambda c: X[idx[(t.id, c)]] @ d / S
    for m, n_c, b_c in (("absent", "AA", "B_absent"), ("partial", "N_partial", "B_partial"), ("done", "N_done", "B_done")):
        rows.append(dict(task=t.id, split=t.split, m=m, E=proj(n_c) - proj(b_c), D=L[b_c][1], Dn=L[n_c][1],
                         extra=L["N_done"][0] - L["AA"][0], turn=proj("N_done") - proj("AA")))

E = np.array([r["E"] for r in rows]); Dist = np.array([r["D"] for r in rows], float)
isA = np.array([r["m"] == "absent" for r in rows], float); isP = np.array([r["m"] == "partial" for r in rows], float)
print("request effect E = d.(N_m - B_m)/S and distance D (tokens from end of request to read point, B story)")
for m in ("absent", "partial", "done"):
    g = [r for r in rows if r["m"] == m]
    print(f"  {m:8s} E mean {np.mean([r['E'] for r in g]):+5.2f}  (min {min(r['E'] for r in g):+5.2f}, max {max(r['E'] for r in g):+5.2f})"
          f"   D median {np.median([r['D'] for r in g]):6.0f}  (range {min(r['D'] for r in g)}-{max(r['D'] for r in g)})")

# A. regression E ~ 1 + D/1000 + absent + partial (OLS), with a task bootstrap for the CIs
def fit(sel):
    A = np.column_stack([np.ones(sel.sum()), Dist[sel] / 1000, isA[sel], isP[sel]])
    return np.linalg.lstsq(A, E[sel], rcond=None)[0]
allsel = np.ones(len(rows), bool)
b = fit(allsel)
tasks = sorted({r["task"] for r in rows}); rng = np.random.default_rng(0); boots = []
for _ in range(5000):
    pick = rng.choice(tasks, len(tasks))
    sel = np.concatenate([[i for i, r in enumerate(rows) if r["task"] == t] for t in pick])
    A = np.column_stack([np.ones(len(sel)), Dist[sel] / 1000, isA[sel], isP[sel]])
    boots.append(np.linalg.lstsq(A, E[sel], rcond=None)[0])
lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
print("\nA. E ~ 1 + distance(per 1000 tokens) + [absent] + [partial]   (95% CI, task bootstrap)")
for name, v, l, h in zip(("intercept", "distance /1000 tok", "absent", "partial"), b, lo, hi):
    print(f"  {name:20s} {v:+6.2f}  [{l:+6.2f}, {h:+6.2f}]")

# B. distance-matched: absent pairs whose distance is >= the median distance of done pairs
dd = np.median([r["D"] for r in rows if r["m"] == "done"])
longA = [r for r in rows if r["m"] == "absent" and r["D"] >= dd]
shortD = [r for r in rows if r["m"] == "done" and r["D"] <= max([x["D"] for x in longA] or [0])]
print(f"\nB. absent pairs with distance >= median done distance ({dd:.0f} tok): n = {len(longA)}, "
      f"E mean {np.mean([r['E'] for r in longA]) if longA else float('nan'):+.2f};  done pairs at distance <= their max: "
      f"n = {len(shortD)}, E mean {np.mean([r['E'] for r in shortD]):+.2f}")
for r in sorted(longA, key=lambda r: r["D"]):
    print(f"    {r['task']:12s} absent: D {r['D']:5d}  E {r['E']:+5.2f}")

# C. fade within m
print("\nC. correlation of E with distance within each m (across 24 tasks)")
for m in ("absent", "partial", "done"):
    g = [r for r in rows if r["m"] == m]
    print(f"  {m:8s} r = {np.corrcoef([r['D'] for r in g], [r['E'] for r in g])[0, 1]:+.2f}")

# D. extra turn with nothing pending
g = [r for r in rows if r["m"] == "done"]
print(f"\nD. N_done - AA (extra turn writing an unasked file; nothing pending): extra tokens median "
      f"{np.median([r['extra'] for r in g]):.0f}, d shift mean {np.mean([r['turn'] for r in g]):+.2f} S "
      f"(range {min(r['turn'] for r in g):+.2f} to {max(r['turn'] for r in g):+.2f}); compare absent E mean "
      f"{np.mean([r['E'] for r in rows if r['m'] == 'absent']):+.2f} S")
