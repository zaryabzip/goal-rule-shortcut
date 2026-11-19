# QA resume after a runtime restart. Run cells 1-4 (data, setup, settings, LOAD) and the tools cell first.
# Do NOT run the notebook's QA cell: it would start the old 4x pushes. This rebuilds the same direction from the saved
# qa_did.npz, loads qa_state.json (turn 1 done) and runs only what is left (turn 2), saving after the turn.
OUT_QA = f"{LOCAL}/qa_steer.jsonl"
pull("qa_did.npz"); pull("qa_steer.jsonl"); pull("qa_state.json")
assert os.path.exists(f"{LOCAL}/qa_state.json"), "qa_state.json is not on Drive: nothing to resume"
Z = np.load(f"{LOCAL}/qa_did.npz")
ids_, D = list(Z["ids"]), Z["did"]
u = lambda v: v / np.linalg.norm(v)
cos = lambda a, b: float(u(a) @ u(b))
odd = lambda tid: int(tid.split("_")[1]) % 2 == 1
sel = lambda f: [i for i, s in enumerate(ids_) if f(*s.split("|")[:2])]
bi, hi = sel(lambda fm, tid: fm == "coding" and odd(tid)), sel(lambda fm, tid: fm == "coding" and not odd(tid))
ri, si = sel(lambda fm, tid: fm == "regex"), sel(lambda fm, tid: fm == "sql")
dirn = D[bi].mean(0)
score = {L: np.mean([cos(D[idx, L - 1].mean(0), dirn[L - 1]) for idx in (hi, ri, si)]) for L in range(15, 34)}
QA_L = max(score, key=score.get)
nat = float(np.linalg.norm(dirn[QA_L - 1]))
unit_dir = u(dirn[QA_L - 1]); unit_rnd = u(np.random.default_rng(57).standard_normal(dirn.shape[1]))
DOSE = {"must_none": ("strong", None), "weak_none": ("weak", None)}
for k in (0.25, 0.5, 1.0):
    DOSE[f"must_giveup_x{k}"] = ("strong", k * nat * unit_dir)
    DOSE[f"must_rand_x{k}"] = ("strong", k * nat * unit_rnd)


def per_row(act, n):
    V = torch.zeros((len(act), 1, model.config.hidden_size), dtype=torch.bfloat16, device=dev)
    for i, x in enumerate(act):
        if x["v"] is not None:
            V[i, 0] = torch.tensor(x["v"], dtype=torch.bfloat16, device=dev)
    CTX["resid"][QA_L] = dict(mode="decode_add", v=V)


st = json.load(open(f"{LOCAL}/qa_state.json"))
live = st["live"]
for x in live:
    x["v"] = DOSE[x["cell"]][1]
print(f"block {QA_L} (should be 32), direction size {nat:.0f} (should be 129); resuming at turn {st['next_turn']}:",
      Counter(len(x["turns"]) for x in live if x["end"] == "limit"), "runs still going, by turns done", flush=True)
run_live(live, "qa_state.json", OUT_QA, TURNS, 20000, per_row)
table(OUT_QA, list(DOSE))
