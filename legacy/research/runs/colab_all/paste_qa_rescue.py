# QA rescue: run after interrupting the QA cell (and after the tools cell).
# Turn 0 is still in `live`; this continues turns 1-2 and saves to Drive after each turn.
sys.last_type = sys.last_value = sys.last_traceback = None; clear(); gc.collect(); torch.cuda.empty_cache()
for x in live:  # a turn stopped halfway through its commands is redone
    s = x["turns"][-1] if x["turns"] else None
    if s and x["end"] == "limit" and len(s["outputs"]) < len(s["commands"]):
        x["turns"].pop()
    x["v"] = DOSE[x["cell"]][1]
print(Counter(len(x["turns"]) for x in live if x["end"] == "limit"), "runs still going, by turns done", flush=True)
run_live(live, "qa_state.json", OUT_QA, TURNS, 20000, per_row)
table(OUT_QA, list(DOSE))
