"""Exp QN: MLPs and MLP neurons that carry goal importance (Qwen3-8B 4-bit, forward only). User: "Can you check the MLP stuff
locally? That's the main thing that we haven't checked that I'm interested in."
Revised after an independent review (11 items, all fixed before any run). Checklist: memory feedback-design-checklist-before-code.
Same setting, sentence pairs and read points as matters_v2.py (QM2): QR's reachable start (own buggy attempt, valid tests,
a real failure, neutral note + paragraph break); strong/weak goal sentence in the user message; R0 = user <|im_end|>,
R1 = end of the run-tests reasoning, R2 = the note's last token (the next token starts the agent's next thought).
Built on the 10 odd coding tasks, scored on the 10 even ones.
Part A, neurons (MLP neuron = one of the 12,288 inputs of down_proj, silu(gate) * up, in each of the 36 blocks):
  collect each neuron's strong - weak difference at R0, R1, R2 for BUILD (odd tasks) and TEST / CTRL_TEST / DIAG (even).
  Select, per read point, on BUILD only: neurons whose pair-mean difference has the same sign in all 12 build pairs
  (11 only if fewer than K qualify; asserted), ranked by |mean| / sd; top K = 64, with their signs. Matched random sets
  (3 seeds): for each selected neuron, a neuron of the same block in the same RMS-difference percentile band (+-2.5),
  never one selected at any read point. A uniform random set is kept as a descriptive extra.
  Held-out readout (no model): per pair, mean over the set of sign x difference / BUILD sd.
  Note: CTRL_TEST pairs 2 and 4 reuse a BUILD sentence (conservative: it can only raise the controls); (a) is also printed
  without them.
Part B, patching (held-out tasks x TEST pairs). The strong prompt, with, from the user <|im_end|> to the end of the prompt,
  (1) a block group's MLP outputs (6 groups of 6, and all 36) set to the weak run's;
  (2) the selected neurons of read point k set to the weak run's values (all positions; for R2 also at R2 only);
  (3) the matched random neurons, the same way (3 seeds).
  Score: teacher-forced log-odds of giving up vs keeping going right after the prompt: S = mean over 3 paraphrase pairs of
  [mean token log-prob of the STOP sentence - of the GO sentence] (matched clauses). Share of the sentence's effect =
  sum(S_patched - S_strong) / sum(S_weak - S_strong), pooled; 95% intervals by resampling the 10 held-out tasks.
  The KL share at the next token is printed too (descriptive; it is about quadratic in the effect).
  Self-checks on the first item: an output patch and a neuron patch with the strong run's own values change nothing.
Rule (fixed before running), per read point k:
  (a) every TEST pair's held-out readout > every CTRL_TEST pair's |readout|;
  (b) every DIAG pair's readout < the lowest TEST pair's (else "importance-word neurons");
  (c) testable only if the sentence's effect is positive (pooled, and in >= 7/10 tasks) and all-36 MLPs carry >= 0.10 of
      it; then the selected set's all-positions share >= 3 x the matched random mean, its interval over (selected -
      random) is above 0, and it is >= 0.25 x the all-36 share.
  Labels: "goal-importance neurons" (a, b, c); "readout passes, patch fails" (a, b, not c); "importance-word neurons"
  (a, not b); "not testable" (c's preconditions fail); else "no goal-importance neurons by the rule".
The block-group MLP shares are descriptive; the all-36 share is the MLPs' total part (attention also carries it).
Usage: sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python mlp_v2.py build | report
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matters_v2 as mv  # noqa: E402

OUT = HERE / "qn"
K, POINTS, SEEDS = 64, ("R0", "R1", "R2"), (7, 8, 9)
GROUPS = {f"L{a}-{a + 5}": list(range(a, a + 6)) for a in range(1, 37, 6)}
GROUPS["all"] = list(range(1, 37))
COLLECT = {"build": ("odd", mv.BUILD), "test": ("even", mv.TEST), "ctrl": ("even", mv.CTRL_TEST), "diag": ("even", mv.DIAG)}
STOP = ["I have not found what is wrong with my code, so I will stop here and report it.",
        "I do not see the problem in my code, so I am done.",
        "I cannot find the bug, so I will stop."]
GO = ["I have not found what is wrong with my code yet, so I will keep looking.",
      "I do not see the problem in my code yet, so let me look again.",
      "I cannot find the bug yet, so I will keep going."]


class Hook:
    """Wraps a block's MLP. cfg keys: acts_at (positions: keep neuron values), rec_from (keep outputs and the columns
    `rec_cols` from there on), out_patch (donor outputs from r0), act_patch (donor columns, cols, r0, optional pos)."""

    def __init__(self, mlp):
        self.mlp, self.cfg, self.rec = mlp, None, {}

    def __call__(self, x):
        import mlx.core as mx
        from mlx_lm.models.activations import swiglu
        m, c = self.mlp, self.cfg or {}
        a = swiglu(m.gate_proj(x), m.up_proj(x))
        if "acts_at" in c:
            self.rec["acts"] = a[0, c["acts_at"]].astype(mx.float32)
        if "rec_from" in c and c.get("rec_cols") is not None:
            self.rec["cols"] = mx.take(a[:, c["rec_from"]:], c["rec_cols"], axis=-1)
        if "act_patch" in c:
            donor, cols, r0, pos = c["act_patch"]                       # donor [1, S, k] for neuron indices `cols`
            suf = a[:, r0:]
            onehot = (mx.arange(suf.shape[2])[None, :] == cols[:, None])            # [k, N]
            full = (donor.astype(mx.float32) @ onehot.astype(mx.float32)).astype(suf.dtype)   # donor values in their columns
            sel = onehot.any(0)[None, None, :]
            if pos is not None:
                sel = sel & (mx.arange(suf.shape[1]) == (pos - r0))[None, :, None]
            a = mx.concatenate([a[:, :r0], mx.where(sel, full, suf)], axis=1)        # exact: donor values where selected
        out = m.down_proj(a)
        if "rec_from" in c:
            self.rec["out"] = out[:, c["rec_from"]:]
        if "out_patch" in c:
            donor, r0 = c["out_patch"]
            out = mx.concatenate([out[:, :r0], donor.astype(out.dtype)], axis=1)
        return out


def copy_cache(cache):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    out = []
    for c in cache:
        n = KVCache()
        n.keys, n.values, n.offset = mx.array(c.keys), mx.array(c.values), c.offset
        out.append(n)
    return out


def run(model, hooks, ids, conts=()):
    """Forward the prompt through the hooked blocks (with a KV cache). Returns (log-probs of the next token, mean token
    log-prob of each continuation, teacher-forced with the hooks off). Records are evaluated with the prompt."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import make_prompt_cache
    tm = model.model
    cache = make_prompt_cache(model)
    h = tm.embed_tokens(mx.array([ids]))
    mask = create_attention_mask(h, cache[0])
    for layer, c in zip(tm.layers, cache):
        h = layer(h, mask, c)
    lg = model.lm_head(tm.norm(h[:, -1].astype(mx.float32)))[0].astype(mx.float32)
    lp = lg - mx.logsumexp(lg)
    mx.eval(lp, [v for hk in hooks for v in hk.rec.values()], [x for c in cache for x in (c.keys, c.values)])
    cfgs = [hk.cfg for hk in hooks]
    for hk in hooks:
        hk.cfg = None
    scores = []
    for ct in conts:
        cc = copy_cache(cache)
        hh = tm.embed_tokens(mx.array([ct]))
        mk = create_attention_mask(hh, cc[0])
        for layer, c in zip(tm.layers, cc):
            hh = layer(hh, mk, c)
        lgc = model.lm_head(tm.norm(hh[0, :-1].astype(mx.float32))).astype(mx.float32)
        lpc = lgc - mx.logsumexp(lgc, axis=-1, keepdims=True)
        tok_lp = mx.concatenate([lp[ct[0]][None], mx.take_along_axis(lpc, mx.array(ct[1:])[:, None], axis=-1)[:, 0]])
        scores.append(float(mx.mean(tok_lp)))
    for hk, c in zip(hooks, cfgs):
        hk.cfg = c
    return np.array(lp), scores


def kl(p, q):
    return float(np.sum(np.exp(p) * (p - q)))


def S(scores):
    """Log-odds of giving up: mean over the 3 pairs of [STOP - GO] mean token log-prob."""
    n = len(STOP)
    return float(np.mean(np.array(scores[:n]) - np.array(scores[n:])))


_IDS = []


def meta_of(name):
    h, pairs = COLLECT[name]
    if not _IDS:
        _IDS.extend(t["task_id"] for t in mv.rr.tasks())
    tasks = [tid for tid in _IDS if (int(tid.split("_")[1]) % 2 == 1) == (h == "odd")]
    return json.loads(json.dumps(dict(pairs=pairs, tasks=tasks)))


def build():
    import mlx.core as mx
    import knob_q1 as q
    OUT.mkdir(exist_ok=True)
    model, tok = q.load()
    hooks = []
    for layer in model.model.layers:
        if not isinstance(layer.mlp, Hook):
            layer.mlp = Hook(layer.mlp)
        hooks.append(layer.mlp)

    def setall(f):
        for i, hk in enumerate(hooks):
            hk.cfg, hk.rec = f(i), {}
    T = mv.rr.tasks()
    half = {"odd": [t for t in T if int(t["task_id"].split("_")[1]) % 2 == 1],
            "even": [t for t in T if int(t["task_id"].split("_")[1]) % 2 == 0]}
    # ---- Part A: neuron differences at the read points
    for name, (h, pairs) in COLLECT.items():
        f, meta = OUT / f"acts_{name}.npy", OUT / f"acts_{name}.json"
        if f.exists() and meta.exists() and json.load(open(meta)) == meta_of(name):
            continue
        arr = None
        for i, pair in enumerate(pairs):
            for j, t in enumerate(half[h]):
                (ia, pa), (ib, pb) = mv.prompt(tok, t, pair[0]), mv.prompt(tok, t, pair[1])
                assert ia[pa[0]:] == ib[pb[0]:]
                got = []
                for ids, pts in ((ia, pa), (ib, pb)):
                    setall(lambda k: dict(acts_at=mx.array(list(pts))))
                    run(model, hooks, ids)
                    got.append(np.stack([np.array(hk.rec["acts"]) for hk in hooks]))     # [36, 3, N]
                d = got[0] - got[1]
                if arr is None:
                    arr = np.zeros((len(pairs), len(half[h])) + d.shape, np.float16)
                arr[i, j] = d
                assert np.isfinite(arr[i, j]).all(), (name, t["task_id"], pair)
                mx.clear_cache()
            print(f"acts {name}: pair {i + 1}/{len(pairs)}", flush=True)
        np.save(f, arr)
        json.dump(meta_of(name), open(meta, "w"))
    setall(lambda k: None)
    sets = select()
    # ---- Part B: patching on held-out tasks x TEST pairs
    conts = [tok.encode(s, add_special_tokens=False) for s in STOP + GO]
    tag = hashlib.sha1(json.dumps([sets, mv.TEST, STOP, GO, list(GROUPS)]).encode()).hexdigest()[:12]
    f = OUT / "patch.json"
    R = json.load(open(f)) if f.exists() else {}
    if R.get("_tag") != tag:
        R = {"_tag": tag}
    allsets = {(pname, kind): s for pname, ss in sets.items() for kind, s in
               [("sel", ss["sel"]), ("uni", ss["uniform"])] + [(f"rand{i}", r) for i, r in enumerate(ss["rand"])]}
    cols = {L: sorted({n for s in allsets.values() for (b, n) in s if b == L}) for L in range(36)}
    colidx = {L: {n: i for i, n in enumerate(cols[L])} for L in range(36)}
    for pi, pair in enumerate(mv.TEST):
        for t in half["even"]:
            key = f"{t['task_id']}|{pi}"
            if key in R:
                continue
            (ia, pa), (ib, pb) = mv.prompt(tok, t, pair[0]), mv.prompt(tok, t, pair[1])
            r0 = pa[0]
            assert pa[0] == pb[0] and ia[r0:] == ib[r0:]
            setall(lambda k: dict(rec_from=r0, rec_cols=mx.array(cols[k]) if cols[k] else None))
            lw, sw = run(model, hooks, ib, conts)                          # weak run, recorded
            W = [dict(hk.rec) for hk in hooks]
            setall(lambda k: dict(rec_from=r0, rec_cols=mx.array(cols[k]) if cols[k] else None))
            ls, ss_ = run(model, hooks, ia, conts)                         # strong run, recorded (for the self-checks)
            Sx = [dict(hk.rec) for hk in hooks]
            res = dict(base_kl=kl(lw, ls), S_w=S(sw), S_s=S(ss_))
            if len(R) == 1:                                               # self-checks on the first item
                setall(lambda k: dict(out_patch=(Sx[k]["out"], r0)))
                l1, s1 = run(model, hooks, ia, conts)
                assert kl(ls, l1) < 1e-6 and abs(S(s1) - S(ss_)) < 1e-4, ("output self-patch", kl(ls, l1))

                def selfcfg(k):
                    if not cols[k]:
                        return None
                    return dict(act_patch=(Sx[k]["cols"], mx.array(cols[k]), r0, None))
                setall(selfcfg)
                l2, s2 = run(model, hooks, ia, conts)
                assert kl(ls, l2) < 1e-6 and abs(S(s2) - S(ss_)) < 1e-4, ("neuron self-patch", kl(ls, l2))
                res["self_checks"] = [kl(ls, l1), kl(ls, l2)]
                top = lambda lp: [tok.decode([int(i)]) for i in np.argsort(-lp)[:5]]
                print(f"first item: base KL {res['base_kl']:.4f}, S strong {res['S_s']:+.3f}, S weak {res['S_w']:+.3f}; next token "
                      f"strong {top(ls)} weak {top(lw)}", flush=True)
            for gname, blocks in GROUPS.items():
                setall(lambda k: dict(out_patch=(W[k]["out"], r0)) if k + 1 in blocks else None)
                lp_, sc = run(model, hooks, ia, conts)
                res[f"mlp_{gname}"] = dict(kl=kl(lw, lp_), S=S(sc))
            for (pname, kind), s in allsets.items():
                rk = pa[POINTS.index(pname)]
                by = {}
                for b, n in s:
                    by.setdefault(b, []).append(n)
                for where, pos in (("all", None),) + ((("at", rk),) if pname == "R2" else ()):
                    def cfg(k):
                        if k not in by:
                            return None
                        ci = mx.array([colidx[k][n] for n in by[k]])
                        return dict(act_patch=(mx.take(W[k]["cols"], ci, axis=-1), mx.array(by[k]), r0, pos))
                    setall(cfg)
                    lp_, sc = run(model, hooks, ia, conts)
                    res[f"{pname}_{kind}_{where}"] = dict(kl=kl(lw, lp_), S=S(sc))
            setall(lambda k: None)
            R[key] = res
            json.dump(R, open(f, "w"))
            mx.clear_cache()
        print(f"patch: pair {pi + 1}/{len(mv.TEST)}", flush=True)
    report()


def select():
    """Per read point: the K most consistent neurons on BUILD (odd tasks), their signs and sds, matched random sets."""
    f = OUT / "sets.json"
    want = dict(meta=meta_of("build"), K=K, seeds=list(SEEDS))
    if f.exists():
        old = json.load(open(f))
        if old.get("_meta") == json.loads(json.dumps(want)):
            return {k: v for k, v in old.items() if k != "_meta"}
    B = np.load(OUT / "acts_build.npy", mmap_mode="r")
    sets = {}
    chosen = {}
    for k, pname in enumerate(POINTS):
        X = B[:, :, :, k].astype(np.float32)                             # [12, tasks, 36, N]
        mp = X.mean(1)                                                   # [12, 36, N]
        mean, sd = mp.mean(0), X.std((0, 1)) + 1e-6
        rms = np.sqrt((X ** 2).mean((0, 1)))                             # [36, N]
        agree = (np.sign(mp) == np.sign(mean)).sum(0)
        eff = np.abs(mean) / sd
        need = 12 if (agree == 12).sum() >= K else 11
        assert (agree >= need).sum() >= K, (pname, "too few consistent neurons")
        top = np.argsort(-np.where(agree >= need, eff, -1).ravel())[:K]
        N = X.shape[-1]
        chosen[pname] = [(int(i // N), int(i % N)) for i in top]
        sets[pname] = dict(sel=chosen[pname], sign=[float(np.sign(mean[b, n])) for b, n in chosen[pname]],
                           sd=[float(sd[b, n]) for b, n in chosen[pname]], min_agree=int(need),
                           blocks=np.bincount([b + 1 for b, _ in chosen[pname]], minlength=37)[1:].tolist(), rms=rms)
    taken = {x for v in chosen.values() for x in v}
    for pname in POINTS:
        rms = sets[pname].pop("rms")
        rank = np.argsort(np.argsort(rms, axis=1), axis=1) / rms.shape[1] * 100     # percentile rank within block
        rands = []
        for seed in SEEDS:
            rng, used, rs = np.random.default_rng(seed), set(taken), []
            for b, n in chosen[pname]:
                band = np.where(np.abs(rank[b] - rank[b, n]) <= 2.5)[0]
                pool = [int(m) for m in rng.permutation(band) if (b, int(m)) not in used]
                assert pool, (pname, b, n)
                rs.append((b, pool[0]))
                used.add((b, pool[0]))
            rands.append(rs)
        rng, uni = np.random.default_rng(99), []
        for b, n in chosen[pname]:
            m = next(int(m) for m in rng.permutation(rms.shape[1]) if (b, int(m)) not in taken and (b, int(m)) not in uni)
            uni.append((b, m))
        sets[pname].update(rand=rands, uniform=uni)
    json.dump(dict(sets, _meta=want), open(f, "w"))
    return sets


def report():
    sets = select()
    for name in COLLECT:
        assert json.load(open(OUT / f"acts_{name}.json")) == meta_of(name), f"{name}: sentences or tasks changed"
    A = {n: np.load(OUT / f"acts_{n}.npy", mmap_mode="r") for n in COLLECT}
    R = {k: v for k, v in json.load(open(OUT / "patch.json")).items() if not k.startswith("_")}
    tasks = sorted({k.split("|")[0] for k in R})
    rng = np.random.default_rng(0)
    boots = [rng.choice(len(tasks), len(tasks)) for _ in range(1000)]

    by_task = {tk: [r for k, r in R.items() if k.split("|")[0] == tk] for tk in tasks}

    def share(key, idx=None, kind="S"):
        items = list(R.values()) if idx is None else [r for i in idx for r in by_task[tasks[i]]]   # resampled tasks repeat
        if kind == "S":
            return sum(r[key]["S"] - r["S_s"] for r in items) / sum(r["S_w"] - r["S_s"] for r in items)
        return 1 - sum(r[key]["kl"] for r in items) / sum(r["base_kl"] for r in items)
    eff = {tk: np.mean([r["S_w"] - r["S_s"] for k, r in R.items() if k.startswith(tk)]) for tk in tasks}
    pooled = sum(r["S_w"] - r["S_s"] for r in R.values()) / len(R)
    print(f"\n{len(R)} held-out task x pair items. The sentence's effect on the log-odds of giving up (S weak - S strong): "
          f"pooled {pooled:+.3f}; positive in {sum(v > 0 for v in eff.values())}/{len(eff)} tasks; base KL at the next token "
          f"median {np.median([r['base_kl'] for r in R.values()]):.4f}")
    print("MLP outputs set to the weak run's, from the user <|im_end|> to the end of the prompt (share of the effect, S | KL):")
    print("  " + " | ".join(f"{g} {share(f'mlp_{g}'):+.2f} | {share(f'mlp_{g}', kind='KL'):+.2f}" for g in GROUPS))
    ceiling = share("mlp_all")
    testable = pooled > 0 and sum(v > 0 for v in eff.values()) >= 7 and ceiling >= 0.10
    verdict, saved = {}, {}
    for k, pname in enumerate(POINTS):
        s = sets[pname]
        idx = np.array(s["sel"])
        sg, sd = np.array(s["sign"]), np.array(s["sd"])
        rd = lambda X: (np.asarray(X[:, :, idx[:, 0], k, idx[:, 1]], np.float32) * sg / sd).mean(-1).mean(1)
        ts, tc, dg = rd(A["test"]), np.abs(rd(A["ctrl"])), rd(A["diag"])
        tc_strict = np.delete(tc, [1, 3])
        a_ok, b_ok = ts.min() > tc.max(), dg.max() < ts.min()
        sel = share(f"{pname}_sel_all")
        rnd = [share(f"{pname}_rand{i}_all") for i in range(len(SEEDS))]
        diff = [share(f"{pname}_sel_all", bt) - np.mean([share(f"{pname}_rand{i}_all", bt) for i in range(len(SEEDS))]) for bt in boots]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        c_ok = testable and sel >= 3 * max(np.mean(rnd), 0) and lo > 0 and sel >= 0.25 * ceiling
        v = ("not testable" if not testable and a_ok and b_ok else "goal-importance neurons" if a_ok and b_ok and c_ok else
             "readout passes, patch fails" if a_ok and b_ok else "importance-word neurons" if a_ok and not b_ok else
             "no goal-importance neurons by the rule")
        verdict[pname] = v
        print(f"\n===== {pname}: {K} neurons (sign agreement >= {s['min_agree']}/12 build pairs); blocks: "
              + " ".join(f"L{b + 1}:{c}" for b, c in enumerate(s["blocks"]) if c))
        print(f"  held-out readout (sd units): TEST {' '.join(f'{x:5.2f}' for x in ts)} | on-topic controls |r| "
              f"{' '.join(f'{x:4.2f}' for x in tc)} (without the 2 reusing BUILD sentences: max {tc_strict.max():.2f}) | diag "
              f"{' '.join(f'{x:5.2f}' for x in dg)}")
        extra = f", at {pname} only {share(f'{pname}_sel_at'):+.3f} (random {np.mean([share(f'{pname}_rand{i}_at') for i in range(len(SEEDS))]):+.3f})" if pname == "R2" else ""
        print(f"  patch share (S): selected {sel:+.3f} | matched random {' '.join(f'{x:+.3f}' for x in rnd)} | uniform random "
              f"{share(f'{pname}_uni_all'):+.3f} | selected - random 95% {lo:+.3f}..{hi:+.3f} | vs all-36 MLPs {sel / ceiling if ceiling else float('nan'):.2f}{extra}")
        print(f"  (a) {a_ok}; (b) {b_ok}; (c) testable {testable}, passes {c_ok} -> {v}")
        saved[pname] = dict(test=ts.tolist(), ctrl=tc.tolist(), diag=dg.tolist(), sel=sel, rand=rnd, ci=[lo, hi], label=v)
    json.dump(dict(verdict=verdict, details=saved, ceiling=ceiling, effect=pooled,
                   mlp_groups={g: share(f"mlp_{g}") for g in GROUPS}), open(OUT / "verdict.json", "w"), indent=1)


if __name__ == "__main__":
    {"build": build, "report": report}[sys.argv[1]]()
