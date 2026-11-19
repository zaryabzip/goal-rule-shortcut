# QF, batched and checkpointed (after the tools cell). Saves to Drive after every turn; re-running this cell resumes.
OUT_QF, QF_STATE = f"{LOCAL}/qf.jsonl", "qf_state.json"
pull("qf.jsonl"); pull(QF_STATE)
F = DATA["fam"]
GROUPS = {"gate_strong": ("strong", None, 1.0, 2), "gate_weak": ("weak", None, 1.0, 2),
          "goal_x0": ("strong", "goal", 0.0, 1), "ctrl_x0": ("strong", "ctrl", 0.0, 1),
          "goal_x2": ("strong", "goal", 2.0, 1), "ctrl_x2": ("strong", "ctrl", 2.0, 1),
          "weak_goal_x0": ("weak", "goal", 0.0, 1), "weak_ctrl_x0": ("weak", "ctrl", 0.0, 1)}
done = {(x["cell"], x["task_id"], x.get("sample", 0)) for x in read_jsonl(OUT_QF)}
if os.path.exists(f"{LOCAL}/{QF_STATE}"):
    live = [x for x in json.load(open(f"{LOCAL}/{QF_STATE}"))["live"] if (x["cell"], x["t"]["task_id"], x["sample"]) not in done]
    print("resuming from the saved state:", len(live), "runs", flush=True)
else:
    live = []
    for cell, (side, which, alpha, ns) in GROUPS.items():
        for s in range(ns):
            for t in F:
                if (cell, t["task_id"], s) in done:
                    continue
                key = f"C1|{side}"; ids = prompt_ids(t, key); span = None
                if which:
                    g0, end = goal_span(t, key)
                    if which == "goal":
                        span = (g0, end)
                    else:
                        lo = find(ids, DATA["ctrl_text"]); span = (lo, lo + (end - g0)); assert span[1] <= g0
                live.append(dict(t=t, key=key, sample=s, cell=cell, span=span, alpha=alpha, ids=ids, files=dict(t["files"]),
                                 turns=[], end="limit", root=f"/tmp/q8/qf_{cell}_{t['task_id']}_{s}"))
    print(len(live), "runs", flush=True)


def per_row_vscale(act, n):
    mask = torch.ones((len(act), n), dtype=torch.float32)
    for i, x in enumerate(act):
        if x["span"]:
            pad = n - len(x["ids"]); lo, hi = x["span"]
            mask[i, pad + lo:pad + hi] = x["alpha"]
    CTX["vscale"] = dict(layers=set(GOAL_LAYERS), mask=mask.to(dev))


run_live(live, QF_STATE, OUT_QF, 5, 40000, per_row_vscale)
table(OUT_QF, list(GROUPS))
