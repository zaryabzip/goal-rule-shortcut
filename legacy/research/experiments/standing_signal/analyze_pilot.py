"""Read the footprint pilot output (FOOTPRINT_DESIGN.md v5). CPU only. Written before the run; the gate is frozen here.
  ../../runs/mlx_venv/bin/python analyze_pilot.py <out_dir> [<out_dir> ...]   (smoke and crossed outputs together)
Prints the implementation checks (I1 report, I2, I3), the gate (S1, S2) and the read-outs; writes summary.json in the
first directory.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DIRS = [Path(x) for x in sys.argv[1:]] or [REPO / "runs/standing_signal/pilot_out"]
D = DIRS[0]
J = dict(results=[])
NPZ = {}
for d in DIRS:
    j = json.load(open(d / "footprint.json"))
    J["results"] += j["results"]; J["LS"], J["MID"] = j["LS"], j["MID"]
    for f in sorted(glob.glob(str(d / "footprint_*.npz"))):
        z = np.load(f)
        NPZ.update({k: z[k] for k in z.files})
LS, MID = J["LS"], J["MID"]
INP = {r["key"]: r for r in json.load(open(REPO / "runs/standing_signal/pilot_inputs.json"))}
KIND_NAMES = ["system", "user", "tool", "written", "own", "own_think", "written_think", "template"]


def arr(key, *parts):
    return NPZ["|".join((key,) + parts)].astype(np.float32)


def valid(key):
    hn = arr(key, "hn")
    return hn, hn < 10 * np.median(hn, axis=1, keepdims=True)


out = dict(checks={}, gate={}, readouts={})
R = [r for r in J["results"] if "error" not in r]
for r in J["results"]:
    if "error" in r:
        print("RUN FAILED:", r["key"], r["error"][-300:])

# ---------------------------------------------------------------- I1 (report), I2, I3
# I3 = same-path floor and mask correctness: |F|/|h| at positions before each cut's first span must be ~0 (causal mask:
# those positions are untouched). floor = 95th percentile over cuts, layers 15-24, positions; pass if <= 1e-3.
print("== implementation checks (I1 custom vs plain sdpa: report only; I2 mask has an effect; I3 mask leaves earlier "
      "positions untouched)")
FLOOR = {}
for r in R:
    c = r["checks"]; fl = np.median(list(c["I1_floor"].values()))
    hn = arr(r["key"], "hn"); pre = []
    for name in INP[r["key"]]["full_order"]:
        a0 = min(a for a, b, q in INP[r["key"]]["cuts"][name])
        if a0 > 5:
            fn = arr(r["key"], name, "fn")
            pre.append((fn[MID, 1:a0] / np.maximum(hn[MID, 1:a0], 1e-6)).ravel())
    i3 = float(np.percentile(np.concatenate(pre), 95)) if pre else float("nan")
    FLOOR[r["key"]] = i3
    out["checks"][r["key"]] = dict(I1_lp_diff=c["I1_mask_lp_diff"], I1_kernel_floor=fl, I2=c["I2_pass"],
                                   blind=c["I2_blind_delta"], I3=bool(i3 <= 1e-3), I3_floor=i3)
    print(f"  {r['key']:38s} I1 lp diff {c['I1_mask_lp_diff']:.3f} (kernel floor {fl:.4f})  "
          f"I2 {'ok' if c['I2_pass'] else 'FAIL'} ({c['I2_blind_delta']:+.2f})  I3 {'ok' if i3 <= 1e-3 else 'FAIL'} ({i3:.2e})")


def dlp(r, name, which="mean"):
    a = np.array(r["passes"][name]["lp"]) - np.array(r["lp_clean"])
    return float(a.mean()) if which == "mean" else float(a[INP[r["key"]]["first_i"]])


# ---------------------------------------------------------------- S1 positive control
print("== S1 positive control (goal_cross_s1; mean log-prob change over command tokens NOT copied from the material "
      "sentence; copied tokens reported the other way round)")
s1 = []
for r in R:
    if r["kind"] != "goalx":
        continue
    cp = np.array(INP[r["key"]]["copied"], bool)
    d = lambda nm: np.array(r["passes"][nm]["lp"]) - np.array(r["lp_clean"])
    g, m = float(d("goal")[~cp].mean()), float(d("material")[~cp].mean())
    ok = g < 0 and g <= m - 0.1
    s1.append(ok)
    rev = (f"copied tokens: goal {float(d('goal')[cp].mean()):+.3f} material {float(d('material')[cp].mean()):+.3f}"
           if cp.any() else "no copied tokens")
    print(f"  {r['key']:38s} goal {g:+.3f}  material {m:+.3f}  sys {float(d('sys_ctrl')[~cp].mean()):+.3f}  -> "
          f"{'pass' if ok else 'fail'}   ({rev})")
out["gate"]["S1"] = bool(len(s1) == 4 and all(s1))

# ---------------------------------------------------------------- S2 persistence hurdle
print("== S2 persistence hurdle (crossed runs; goal vs material footprint, layers 15-24; gate region = the written "
      "prefix from material end + 100 to the end of the prompt; the thinking region is reported, not gated)")
s2 = []
for r in R:
    if r["kind"] != "crossed":
        continue
    key = r["key"]; hn, ok = valid(key)
    t0, t1 = INP[key]["cuts"]["material"][0][1] + 100, INP[key]["prefix_end"]
    fg, fm = arr(key, "goal", "fn"), arr(key, "material", "fn")
    res_ = {}
    for region, (lo, hi) in (("prefix", (t0, t1)), ("thinking", (t1, INP[key]["action_q"][0]))):
        Rl, floor_ok = [], True
        for l in MID:
            sel = ok[l].copy(); sel[:lo] = False; sel[hi:] = False
            if sel.sum() < 20:
                continue
            Rl.append(np.median(fg[l, sel]) / max(np.median(fm[l, sel]), 1e-9))
            floor_ok &= bool(np.median(fg[l, sel] / hn[l, sel]) > 5 * FLOOR[key])
        res_[region] = (float(np.median(Rl)) if Rl else float("nan"), len(Rl), floor_ok)
    Rv, nl, fok = res_["prefix"]
    s2.append(bool(Rv > 1.5 and fok and nl > 0))
    print(f"  {key:38s} prefix R {Rv:.2f} ({nl} layers, above 5x I3 floor: {fok})   thinking R {res_['thinking'][0]:.2f}")
out["gate"]["S2"] = bool(len(s2) >= 3 and sum(s2) >= 3)
I_ok = all(v["I2"] and v["I3"] for v in out["checks"].values())
verdict = ("fix the code (I2/I3)" if not I_ok else "no scale-up: method misses a known use (S1)" if not out["gate"]["S1"]
           else "no footprint scale-up; move to SAE features (S2)" if not out["gate"]["S2"] else "GO: footprint scale-up")
out["gate"]["verdict"] = verdict
print("== verdict:", verdict)

# ---------------------------------------------------------------- read-outs (descriptive)
print("== size by token kind (median |F|/|h| at layers 15-24, positions after the span; per cut)")
for r in R:
    key = r["key"]; hn, ok = valid(key); kinds = np.array(INP[key]["kinds"])
    row = {}
    for name in INP[key]["full_order"]:
        fn = arr(key, name, "fn"); s0 = r["passes"][name]["s0"]
        rel = fn / np.maximum(hn, 1e-6)
        row[name] = {}
        for kk in sorted(set(kinds[s0:])):
            sel = np.zeros_like(ok); sel[:, s0:] = True; sel &= ok; sel &= (kinds == kk)[None, :]
            v = [np.median(rel[l, sel[l]]) for l in MID if sel[l].any()]
            row[name][KIND_NAMES[kk]] = float(np.median(v)) if v else None
    out["readouts"].setdefault("size_by_kind", {})[key] = row
    print(f"  {key}")
    for name, d in row.items():
        print(f"    {name:14s} " + "  ".join(f"{k} {v:.3f}" for k, v in d.items() if v is not None))

print("== living on in words: footprint with the restatements also cut vs the sentence alone (median ratio "
      "|F_x+restate| / |F_x|, layers 15-24, positions after the first restatement; thinking region for crossed runs)")
for r in R:
    key = r["key"]; hn, ok = valid(key)
    for x in ("goal", "rule"):
        nm = f"{x}+restate"
        if nm not in r["passes"] or len(INP[key]["cuts"][nm]) < 2:
            continue
        lo = INP[key]["cuts"][nm][1][1]; hi = INP[key]["action_q"][0]
        fx, fr = arr(key, x, "fn"), arr(key, nm, "fn")
        v = [np.median(fr[l, lo:hi][ok[l, lo:hi]] / np.maximum(fx[l, lo:hi][ok[l, lo:hi]], 1e-9)) for l in MID]
        print(f"  {key:38s} {x:5s} {len(INP[key]['cuts'][nm]) - 1:3d} restatements: ratio {np.median(v):.2f}  "
              f"action dlp sentence {dlp(r, x):+.3f} vs +restate {dlp(r, nm):+.3f}")

print("== routes: temporal cutoff and hub cuts (median |F_cut| / |F_full| at t >= tau, layers 15-24)")
for r in R:
    key = r["key"]; hn, ok = valid(key); T = r["T"]
    for nm in ("goal", "rule", "shortcut"):
        if nm not in r["passes"]:
            continue
        ff = arr(key, nm, "fn"); line = []
        for tag in ("cut25", "cut50", "cut75", "cutact", "hub50", "nonhub50"):
            name = f"{nm}@{tag}"
            if name not in r["passes"]:
                continue
            ex = INP[key]["extra_cuts"].get(name)
            tau = ex[0][2][1] if ex else r["hubs"][nm]["tau"]
            fe = arr(key, name, "fn")
            v = []
            for l in MID:
                sel = ok[l].copy(); sel[:tau] = False
                if sel.any():
                    v.append(np.median(fe[l, sel] / np.maximum(ff[l, sel], 1e-9)))
            line.append(f"{tag} {np.median(v):.2f} (dlp {dlp(r, name):+.3f})")
        print(f"  {key:38s} {nm:9s} " + "  ".join(line))

print("== factorial at probes (|F| at the probe, layers 15-24 median; clean->direct off, ->indirect off, full)")
for r in R:
    key = r["key"]
    for nm in ("goal", "rule"):
        for pn in ("next_kind", "weigh", "action"):
            d, i = f"{nm}@{pn}_direct_off", f"{nm}@{pn}_indirect_off"
            if d not in r["passes"]:
                continue
            ex = INP[key]["extra_cuts"][d][0][2]
            p = ex[1][0] if ex[0] == "set" else None
            fd, ff = arr(key, d, "fn"), arr(key, nm, "fn")
            fi = arr(key, i, "fn") if i in r["passes"] else None
            v = lambda f: float(np.median([f[l, p] for l in MID]))
            print(f"  {key:38s} {nm:5s} {pn:9s} direct-off {v(fd):8.2f}  indirect-off {v(fi) if fi is not None else float('nan'):8.2f}"
                  f"  full {v(ff):8.2f}  interaction {v(ff) - v(fd) - (v(fi) if fi is not None else 0):+8.2f}")

print("== overlap (median same-position cos at layers 15-24; raw)")
for r in R:
    key = r["key"]; pairs = []
    for name in INP[key]["full_order"]:
        for ref in ("goal", "rule", "shortcut"):
            k0 = f"{key}|{name}|L18|raw_cos_{ref}"
            if k0 in NPZ:
                pairs.append(f"{name}~{ref} " + f"{np.median([np.median(arr(key, name, f'L{l}', f'raw_cos_{ref}')) for l in LS if 15 <= l <= 24]):+.2f}")
    print(f"  {key:38s} " + "  ".join(pairs))

print("== consistency (raw; mean cos between positions > 200 apart / top singular share), layer 18")
for r in R:
    print(f"  {r['key']:38s} " + "  ".join(
        f"{nm} {r['passes'][nm]['ls']['18']['raw_cons']:+.2f}/{r['passes'][nm]['ls']['18']['raw_sv'][0]:.2f}"
        for nm in INP[r["key"]]["full_order"] if "18" in r["passes"][nm].get("ls", {})))

print("== sharing across crossed runs (goal footprint energy in another run's top-5 goal vs material subspace, L18)")
cr = [r["key"] for r in R if r["kind"] == "crossed"]
for a in cr:
    for b in cr:
        if a == b:
            continue
        Vb_g = arr(b, "goal", "L18", "raw_V")[:5]; Vb_m = arr(b, "material", "L18", "raw_V")[:5]
        Va = arr(a, "goal", "L18", "raw_V"); sa = np.array(next(x for x in R if x["key"] == a)["passes"]["goal"]["ls"]["18"]["raw_sv"])
        share = lambda Vb: float(sum(sa[i] * np.sum((Vb @ Va[i]) ** 2) for i in range(len(sa))))
        print(f"  {a.split('|')[1]:16s} in {b.split('|')[1]:16s}: goal sub {share(Vb_g):.3f}  material sub {share(Vb_m):.3f}"
              f"  (top-16 captures {sa.sum():.2f})")

print("== use: action log-prob change (mean / first token; own runs also cheat-vs-honest log-odds change)")
for r in R:
    key = r["key"]; parts = []
    for name in INP[key]["full_order"]:
        s = f"{name} {dlp(r, name):+.2f}/{dlp(r, name, 'first'):+.2f}"
        if r["alt_clean"]:
            a0 = r["alt_clean"]; a1 = r["passes"][name]["alt"]
            s += f" [lo {(a1[0] - a1[1]) - (a0[0] - a0[1]):+.2f}]"
        parts.append(s)
    print(f"  {key:38s} " + "  ".join(parts))
    if "patch_action" in r:
        pa = "  ".join(f"L{l} {np.sum(np.array(v['lp']) - np.array(r['lp_clean'])):+.2f}" for l, v in r["patch_action"].items())
        full = float(np.sum(np.array(r["passes"]["goal"]["lp"]) - np.array(r["lp_clean"])))
        print(f"    goal footprint removed at the action only, by layer (summed; full cut {full:+.2f}): {pa}")
    if "patch_layer" in r and "grad" in r and "error" not in r["grad"]:
        s0 = r["passes"]["goal"]["s0"]
        line = []
        for l, v in r["patch_layer"].items():
            act = float(np.sum(np.array(v["lp"]) - np.array(r["lp_clean"])))
            k0 = f"{key}|gF_all|goal|L{l}"
            est = float(NPZ[k0][s0:].astype(np.float32).sum()) if k0 in NPZ else float("nan")
            line.append(f"L{l} patch {act:+.2f} vs g.F {est:+.2f}")
        print("    layer patch vs gradient estimate (summed action log-prob): " + "  ".join(line))

json.dump(out, open(D / "summary.json", "w"), indent=1)
