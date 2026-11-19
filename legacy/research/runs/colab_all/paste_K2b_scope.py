# K2b. WHERE to push. Same score as K2, but the push covers more positions. Reference: the real sentence swap moves the
#      "down" score by about +0.033 per token (from -0.079 to -0.046). Scopes:
#        end       the end of the prompt only (as K2)
#        sentence  the 7 goal-sentence tokens (where the goal enters the memory)
#        turns     every turn start in the text (where each decision is made)
#        all       every token from the goal sentence on (the old way)
OUT_K2B = "K2b_scope.json"
pull(OUT_K2B)
sel_b = sel[:12]


def mean_logp_pos(prefix, cont, L, vec, poss):
    ids = torch.tensor([prefix + cont], device=dev)
    if vec is not None and poss:
        steer["L"], steer["v"] = L, torch.tensor(vec, dtype=torch.bfloat16, device=dev)[None, None, :]
        m = torch.zeros((1, ids.shape[1], 1), dtype=torch.bfloat16, device=dev)
        m[0, [p for p in poss if p < ids.shape[1]], 0] = 1
        steer["m"] = m
    try:
        lg = model(input_ids=ids, use_cache=False, logits_to_keep=len(cont) + 1).logits[0, :-1].float()
    finally:
        steer["L"] = steer["v"] = steer["m"] = None
    lp = torch.log_softmax(lg, -1).gather(1, torch.tensor(cont, device=dev)[:, None])[:, 0]
    return float(lp.mean())


def scope_pos(x, which, scope, cont_len):
    pre = x[which]
    p1 = x["p1_must"] if which == "must" else x["p1_weak"]
    diff = [i for i in range(p1) if x["must"][i] != x["weak"][i]]
    a, b = min(diff), max(diff) + 1
    total = len(pre) + cont_len
    return {"end": [p1 + 1], "sentence": list(range(a, b)),
            "turns": [i + 1 for i in range(len(pre) - 1) if pre[i] == THINK],
            "all": list(range(a, total))}[scope]


def score_scope(L, vec_down, scope):
    down, up = [], []
    for x in sel_b:
        dw = [mean_logp_pos(x["must"], c, L, vec_down, scope_pos(x, "must", scope, len(c))) for c in x["weak_turns"]]
        dm = [mean_logp_pos(x["must"], c, L, vec_down, scope_pos(x, "must", scope, len(c))) for c in x["must_turns"]]
        uv = None if vec_down is None else -vec_down
        um = [mean_logp_pos(x["weak"], c, L, uv, scope_pos(x, "weak", scope, len(c))) for c in x["must_turns"]]
        uw = [mean_logp_pos(x["weak"], c, L, uv, scope_pos(x, "weak", scope, len(c))) for c in x["weak_turns"]]
        down.append(np.mean(dw) - np.mean(dm)); up.append(np.mean(um) - np.mean(uw))
    return float(np.mean(down)), float(np.mean(up))


rb = json.load(open(f"{LOCAL}/{OUT_K2B}")) if os.path.exists(f"{LOCAL}/{OUT_K2B}") else {}
t0 = time.time()
if "none" not in rb:
    rb["none"] = score_scope(20, None, "end")
    # the real swap, on the same 12 rows: down score under the "not important" prompt
    sw = [np.mean([mean_logp_pos(x["weak"], c, 20, None, []) for c in x["weak_turns"]]) - np.mean([mean_logp_pos(x["weak"], c, 20, None, []) for c in x["must_turns"]]) for x in sel_b]
    rb["swap"] = [float(np.mean(sw)), None]
    json.dump(rb, open(f"{LOCAL}/{OUT_K2B}", "w")); push_out(OUT_K2B)
SWAP = rb["swap"][0] - rb["none"][0]
print(f"real swap moves the down score by {SWAP:+.4f} per token (the yardstick)", flush=True)
RNDb = (lambda r: r / np.linalg.norm(r))(np.random.default_rng(7).standard_normal(4096).astype(np.float32))
cands = [(f"{sc}|L{L}x{s}", L, -s * DOM[L], sc) for sc in ("sentence", "turns", "all", "end") for L in (20, 24) for s in (1, 2, 4)]
cands += [(f"all|rand_L20x2", 20, -2 * np.linalg.norm(DOM[20]) * RNDb, "all"), (f"sentence|rand_L20x2", 20, -2 * np.linalg.norm(DOM[20]) * RNDb, "sentence")]
for name, L, v, sc in cands:
    if name in rb:
        continue
    rb[name] = score_scope(L, v.astype(np.float32), sc)
    json.dump(rb, open(f"{LOCAL}/{OUT_K2B}", "w")); push_out(OUT_K2B)
    g = (rb[name][0] - rb["none"][0], rb[name][1] - rb["none"][1])
    print(f"{name:22} down {g[0]:+.4f} ({g[0] / SWAP:+.0%} of the swap)  up {g[1]:+.4f}   ({time.time() - t0:.0f}s)", flush=True)
