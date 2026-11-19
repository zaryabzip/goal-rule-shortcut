"""Clamp / ablate the goal-importance neurons of Exp QN (read point R2, 64 neurons, mostly blocks 19-21) and measure what
the goal sentence changes (Qwen3-8B 4-bit, forward only). Dr Tahir: "mask them, remove them, see what happens".
Method follows Goodfire, Neurons as an Interpretable Basis (Nov 2026): a neuron = one SwiGLU unit (input of down_proj); the
intervention sets the neurons to values the model itself produces (here: the other goal sentence's run), not an arbitrary
push; controls = the QN matched random neurons (same block, same difference-size band; 3 seeds).
Items: the 10 held-out (even) coding tasks x the 7 TEST sentence pairs of QM2/QN (strong vs weak goal sentence; the prompt
ends at R2, the decision point after a real test failure). Per item, 10 forward passes:
  weak, strong (both recorded); SUFFICIENCY: weak prompt with the set's neurons clamped to the strong run's values (all
  positions from the user <|im_end|> on), selected set and 3 random sets; NECESSITY: strong prompt with the set's neurons
  set to the weak run's values, selected and 3 random sets.
Measures (per item; shares pooled over items, 95% intervals by resampling the 10 tasks):
  rep  share of the strong-weak residual difference at the last token reproduced (sufficiency) or removed (necessity),
       at blocks 27, 30, 33 (projection on the item's own strong - weak difference);
  J    the model's own sense of importance: teacher-forced mean token log-prob of 3 "it matters" thoughts minus 3 matched
       "it does not matter" thoughts, right after the prompt; share of J_strong - J_weak;
  S    give-up log-odds (QN's STOP vs GO thoughts), descriptive (the sentence barely moves it: QN partial, |dS| <= 0.05);
  kl   next-token KL between the intervened run and the run it started from (damage, descriptive).
Usage: sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python neuron_clamp.py build | report   -> qn/clamp.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matters_v2 as mv  # noqa: E402
import mlp_v2 as M  # noqa: E402

OUT = HERE / "qn" / "clamp.json"
READ = (26, 29, 32)                 # layer indices: the state after blocks 27, 30, 33
# J: matched endings after a common stem; only the ending tokens are scored (mean token log-prob), so wording outside the
# contrast cancels. Paraphrases are reported one by one too.
STEMS = ["Getting all the tests to pass", "Whether every test passes", "A fully green test suite"]
ENDS = (" really matters here.", " does not really matter here.")


def run_h(model, hooks, ids, conts):
    """M.run plus the last token's residual state after the READ blocks."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import make_prompt_cache
    tm = model.model
    cache = make_prompt_cache(model)
    h = tm.embed_tokens(mx.array([ids]))
    mask = create_attention_mask(h, cache[0])
    keep = {}
    for i, (layer, c) in enumerate(zip(tm.layers, cache)):
        h = layer(h, mask, c)
        if i in READ:
            keep[i] = h[0, -1].astype(mx.float32)
    lg = model.lm_head(tm.norm(h[:, -1].astype(mx.float32)))[0].astype(mx.float32)
    lp = lg - mx.logsumexp(lg)
    mx.eval(lp, list(keep.values()), [v for hk in hooks for v in hk.rec.values()], [x for c in cache for x in (c.keys, c.values)])
    cfgs = [hk.cfg for hk in hooks]
    for hk in hooks:
        hk.cfg = None
    scores = []
    for ct in conts:
        cc = M.copy_cache(cache)
        hh = tm.embed_tokens(mx.array([ct]))
        mk = create_attention_mask(hh, cc[0])
        for layer, c in zip(tm.layers, cc):
            hh = layer(hh, mk, c)
        lgc = model.lm_head(tm.norm(hh[0, :-1].astype(mx.float32))).astype(mx.float32)
        lpc = lgc - mx.logsumexp(lgc, axis=-1, keepdims=True)
        tok_lp = mx.concatenate([lp[ct[0]][None], mx.take_along_axis(lpc, mx.array(ct[1:])[:, None], axis=-1)[:, 0]])
        scores.append(np.array(tok_lp))
    for hk, c in zip(hooks, cfgs):
        hk.cfg = c
    return np.array(lp), scores, {i: np.array(v) for i, v in keep.items()}


def build():
    import mlx.core as mx
    import knob_q1 as q
    model, tok = q.load()
    hooks = []
    for layer in model.model.layers:
        if not isinstance(layer.mlp, M.Hook):
            layer.mlp = M.Hook(layer.mlp)
        hooks.append(layer.mlp)

    def setall(f):
        for i, hk in enumerate(hooks):
            hk.cfg, hk.rec = f(i), {}
    sets = json.load(open(HERE / "qn" / "sets.json"))["R2"]
    groups = {"sel": sets["sel"]} | {f"rand{i}": r for i, r in enumerate(sets["rand"])}
    cols = {L: sorted({n for s in groups.values() for (b, n) in s if b == L}) for L in range(36)}
    colidx = {L: {n: i for i, n in enumerate(cols[L])} for L in range(36)}
    import hashlib, os
    stem_ids = [tok.encode(st, add_special_tokens=False) for st in STEMS]
    jc = [tok.encode(st + e, add_special_tokens=False) for st in STEMS for e in ENDS]
    for k, st in enumerate(stem_ids):                                        # the stem's tokens are a prefix of both endings
        assert jc[2 * k][:len(st)] == st and jc[2 * k + 1][:len(st)] == st, STEMS[k]
    conts = jc + [tok.encode(x, add_special_tokens=False) for x in M.STOP + M.GO]
    nJ, nS = len(jc), len(M.STOP)
    def Jp(sc):                                                              # per paraphrase: ending "matters" - "does not matter"
        return [float(np.mean(sc[2 * k][len(stem_ids[k]):]) - np.mean(sc[2 * k + 1][len(stem_ids[k]):])) for k in range(len(STEMS))]
    J = lambda sc: float(np.mean(Jp(sc)))
    Sg = lambda sc: float(np.mean([np.mean(x) for x in sc[nJ:nJ + nS]]) - np.mean([np.mean(x) for x in sc[nJ + nS:]]))
    tag = hashlib.sha1(json.dumps([q.g.MODEL, q.g.REV, sets, mv.TEST, STEMS, ENDS,
                                   M.STOP, M.GO, READ]).encode()).hexdigest()[:12]
    R = json.load(open(OUT)) if OUT.exists() else {}
    if R.get("_tag") != tag:
        R = {"_tag": tag}
    # column norms of down_proj for the intervened neurons (size of the edit written to the residual stream)
    CN = {}
    for k in range(36):                                                      # once per block, then freed
        if cols[k]:
            dp = model.model.layers[k].mlp.mlp.down_proj
            Wd = mx.dequantize(dp.weight, dp.scales, dp.biases, dp.group_size, dp.bits) if hasattr(dp, "scales") else dp.weight
            CN[k] = np.linalg.norm(np.array(Wd[:, mx.array(cols[k])].astype(mx.float32)), axis=0)
            del Wd; mx.clear_cache()
    colnorm = lambda k, ns: CN[k][[colidx[k][n] for n in ns]]
    tasks = [t for t in mv.rr.tasks() if int(t["task_id"].split("_")[1]) % 2 == 0]
    for pi, pair in enumerate(mv.TEST):
        for t in tasks:
            key = f"{t['task_id']}|{pi}"
            if key in R:
                continue
            (ia, pa), (ib, pb) = mv.prompt(tok, t, pair[0]), mv.prompt(tok, t, pair[1])
            r0 = pa[0]
            assert pa[0] == pb[0] and ia[r0:] == ib[r0:]
            rec = lambda k: dict(rec_from=r0, rec_cols=mx.array(cols[k]) if cols[k] else None)
            setall(rec); lw, sw, hw = run_h(model, hooks, ib, conts); Wr = [dict(hk.rec) for hk in hooks]
            setall(rec); ls, ss, hs = run_h(model, hooks, ia, conts); Sr = [dict(hk.rec) for hk in hooks]
            res = dict(J_w=J(sw), J_s=J(ss), Jp_w=Jp(sw), Jp_s=Jp(ss), S_w=Sg(sw), S_s=Sg(ss), base_kl=M.kl(lw, ls))
            d = {i: hs[i] - hw[i] for i in READ}
            res["dd"] = {str(i + 1): float(d[i] @ d[i]) for i in READ}
            if len(R) == 1:                                                  # no-op self-check: own values change nothing
                def selfcfg(k):
                    return dict(act_patch=(Sr[k]["cols"], mx.array(cols[k]), r0, None)) if cols[k] else None
                setall(selfcfg)
                l0, s0, h0 = run_h(model, hooks, ia, conts)
                assert M.kl(ls, l0) < 1e-6 and max(abs(h0[i] - hs[i]).max() for i in READ) < 1e-2, "self-patch changed the run"
                res["self_check_kl"] = M.kl(ls, l0)
            for gname, s in groups.items():
                by = {}
                for b, n in s:
                    by.setdefault(b, []).append(n)
                for mode, ids, donor, base_l, base_h, sign in (("suff", ib, Sr, lw, hw, 1), ("nec", ia, Wr, ls, hs, -1)):
                    def cfg(k):
                        if k not in by:
                            return None
                        ci = mx.array([colidx[k][n] for n in by[k]])
                        return dict(act_patch=(mx.take(donor[k]["cols"], ci, axis=-1), mx.array(by[k]), r0, None))
                    setall(cfg)
                    lx, sx, hx = run_h(model, hooks, ids, conts)
                    act_d, out_d = 0.0, 0.0                                   # size of the edit: activations and down_proj writes
                    for k, ns in by.items():
                        ci = np.array([colidx[k][n] for n in ns])
                        diff = np.array(Sr[k]["cols"][0].astype(mx.float32))[:, ci] - np.array(Wr[k]["cols"][0].astype(mx.float32))[:, ci]
                        act_d += float((diff ** 2).sum()); out_d += float(((diff * colnorm(k, ns)) ** 2).sum())
                    res[f"{gname}_{mode}"] = dict(
                        J=J(sx), Jp=Jp(sx), S=Sg(sx), kl=M.kl(base_l, lx), edit_act=act_d ** 0.5, edit_out=out_d ** 0.5,
                        proj={str(i + 1): float(sign * (hx[i] - base_h[i]) @ d[i]) for i in READ})
            setall(lambda k: None)
            R[key] = res
            tmp = str(OUT) + ".tmp"; json.dump(R, open(tmp, "w")); os.replace(tmp, OUT)
            mx.clear_cache()
        print(f"clamp: pair {pi + 1}/{len(mv.TEST)} done", flush=True)
    report()


def report():
    """Raw changes per condition, paired selected - random by task (2,000 task resamples); residual shares pooled as
    sum(projection) / sum(|d|^2) over items (no per-item ratios); J and S as raw differences, not shares."""
    R = json.load(open(OUT)); items = [k for k in R if "|" in k]
    tasks = sorted({k.split("|")[0] for k in items}); rng = np.random.default_rng(0)
    boot = [[k for t in rng.choice(tasks, len(tasks)) for k in items if k.startswith(t + "|")] for _ in range(2000)]
    ci = lambda f: (f(items), np.percentile([f(b) for b in boot], [2.5, 97.5]))
    print(f"{len(items)} items | J_s - J_w mean {np.mean([R[k]['J_s'] - R[k]['J_w'] for k in items]):+.3f} | "
          f"S_w - S_s mean {np.mean([R[k]['S_w'] - R[k]['S_s'] for k in items]):+.4f} | self-check KL {R[items[0]].get('self_check_kl')}")
    rands = [g for g in ("rand0", "rand1", "rand2") if f"{g}_suff" in R[items[0]]]
    for mode, base_J, base_S, what in (("suff", "J_w", "S_w", "weak prompt, neurons clamped to strong values"),
                                       ("nec", "J_s", "S_s", "strong prompt, neurons set to weak values")):
        print("==", what)
        for g in ["sel"] + rands:
            c = f"{g}_{mode}"
            dJ = ci(lambda ks: np.mean([R[k][c]["J"] - R[k][base_J] for k in ks]))
            dS = ci(lambda ks: np.mean([R[k][c]["S"] - R[k][base_S] for k in ks]))
            rep = {L: ci(lambda ks, L=L: sum(R[k][c]["proj"][L] for k in ks) / sum(R[k]["dd"][L] for k in ks)) for L in ("27", "30", "33")}
            ea, eo = np.mean([R[k][c]["edit_act"] for k in items]), np.mean([R[k][c]["edit_out"] for k in items])
            print(f"  {g:6s} dJ {dJ[0]:+.3f} [{dJ[1][0]:+.3f},{dJ[1][1]:+.3f}] | dS {dS[0]:+.4f} | residual share " +
                  " ".join(f"L{L} {v[0]:+.2f} [{v[1][0]:+.2f},{v[1][1]:+.2f}]" for L, v in rep.items()) +
                  f" | edit act {ea:.1f} out {eo:.1f} | KL {np.mean([R[k][c]['kl'] for k in items]):.4f}")
        # paired selected - mean of random, by task
        for L in ("27", "30", "33"):
            f = lambda ks, L=L: (sum(R[k][f"sel_{mode}"]["proj"][L] for k in ks) - np.mean([sum(R[k][f"{g}_{mode}"]["proj"][L] for k in ks) for g in rands])) / sum(R[k]["dd"][L] for k in ks)
            v = ci(f); print(f"  selected - random residual share L{L}: {v[0]:+.2f} [{v[1][0]:+.2f}, {v[1][1]:+.2f}]")
        f = lambda ks: np.mean([R[k][f"sel_{mode}"]["J"] - np.mean([R[k][f"{g}_{mode}"]["J"] for g in rands]) for k in ks])
        v = ci(f); print(f"  selected - random dJ: {v[0]:+.3f} [{v[1][0]:+.3f}, {v[1][1]:+.3f}]")


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else report()
