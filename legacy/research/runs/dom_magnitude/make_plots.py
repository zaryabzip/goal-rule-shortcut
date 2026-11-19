"""Plots for dom_magnitude.json as plain SVG (no plotting library), collected in dom_magnitude.html."""
import json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
o = json.load(open(HERE / "dom_magnitude.json"))
C = {"goal": "#2563eb", "rule": "#dc2626", "shortcut": "#16a34a", "ref": "#6b7280", "keep": "#9333ea", "extra": "#ea580c"}
FN = {"goal": "goal (strong - weak)", "rule": "rule (covers - other)", "shortcut": "shortcut (works - blocked)"}


def nice_ticks(lo, hi, n=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.floor(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        if t >= lo - 1e-9:
            out.append(round(t, 10))
        t += step
    return out


def chart(title, series, ylab, log=False, ymin=None, ymax=None, w=760, h=330, hline=None):
    """series: list of (label, ys over layers 0..32, colour, dash). The legend sits to the right of the plot."""
    L, R, T, B, LEG = 58, 16, 34, 44, 210
    PW = w - L - R - LEG
    ok = lambda y: y is not None and not math.isnan(y) and (y > 0 or not log)
    vals = [y for _, ys, _, _ in series for y in ys if ok(y)]
    lo = ymin if ymin is not None else (min(vals) if log else min(0, min(vals)))
    hi = ymax if ymax is not None else max(vals) * 1.08
    f = (lambda v: math.log10(v)) if log else (lambda v: v)
    lo_t, hi_t = (math.log10(max(lo, 1e-3)), math.log10(hi)) if log else (lo, hi)
    X = lambda i: L + PW * i / 32
    Y = lambda v: T + (h - T - B) * (1 - (f(v) - lo_t) / (hi_t - lo_t))
    s = [f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="11">',
         f'<rect width="{w}" height="{h}" fill="#fff"/>', f'<text x="{L}" y="18" font-size="13" font-weight="600" fill="#111">{title}</text>']
    ticks = [10 ** k for k in range(math.ceil(lo_t), math.floor(hi_t) + 1)] if log else nice_ticks(lo, hi)
    for t in ticks:
        y = Y(t)
        s.append(f'<line x1="{L}" x2="{L + PW}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        s.append(f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#444">{t:g}</text>')
    for i in range(0, 33, 4):
        s.append(f'<text x="{X(i):.1f}" y="{h - B + 16}" text-anchor="middle" fill="#444">{i}</text>')
    s.append(f'<text x="{L + PW / 2}" y="{h - 8}" text-anchor="middle" fill="#333">layer</text>')
    s.append(f'<text x="14" y="{(T + h - B) / 2}" transform="rotate(-90 14 {(T + h - B) / 2})" text-anchor="middle" fill="#333">{ylab}</text>')
    s.append(f'<line x1="{L}" x2="{L}" y1="{T}" y2="{h - B}" stroke="#999"/><line x1="{L}" x2="{L + PW}" y1="{h - B}" y2="{h - B}" stroke="#999"/>')
    if hline is not None:
        s.append(f'<line x1="{L}" x2="{L + PW}" y1="{Y(hline):.1f}" y2="{Y(hline):.1f}" stroke="#111" stroke-width="1" stroke-dasharray="2 3"/>')
    for k, (lab, ys, col, dash) in enumerate(series):
        pts = [(X(i), Y(y)) for i, y in enumerate(ys) if ok(y) and lo <= y <= hi]
        d = " ".join(f"{'M' if j == 0 else 'L'}{x:.1f},{y:.1f}" for j, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2"{da}/>')
        ly = T + 8 + 17 * k
        s.append(f'<line x1="{L + PW + 16}" x2="{L + PW + 40}" y1="{ly}" y2="{ly}" stroke="{col}" stroke-width="2"{da}/>')
        s.append(f'<text x="{L + PW + 46}" y="{ly + 4}" fill="#222">{lab}</text>')
    s.append("</svg>")
    return "\n".join(s)


A = o["A"]
g = lambda fac, p, key: [r.get(key) for r in A[FN[fac]][p]]
ratio = lambda xs, ys: [x / y if (x is not None and y) else None for x, y in zip(xs, ys)]
figs = []
# 1. sizes
figs.append(("Sizes at P2 (after the test-file output), log scale",
             chart("Hidden-state length vs. DoM length, P2", [
                 ("typical |h|", g("goal", "P2", "norm_h"), C["ref"], ""),
                 ("spread between rows", g("goal", "P2", "spread"), C["extra"], ""),
                 ("|DoM| goal", g("goal", "P2", "dom"), C["goal"], ""),
                 ("|DoM| rule", g("rule", "P2", "dom"), C["rule"], ""),
                 ("|DoM| shortcut", g("shortcut", "P2", "dom"), C["shortcut"], ""),
                 ("paired noise (goal, 95%)", g("goal", "P2", "null_p95"), C["ref"], "4 3")], "length", log=True, ymin=0.001),
             "About 98% of |h|&#178; is an offset that every transcript shares (layer 20, P2: 48.7 of 49.1; five dimensions hold 38% "
             "of that offset). A transcript is about 6.3 from the mean (two transcripts about 8.9 apart). Values of 0 (layer 0, and "
             "the shortcut before layer 7) cannot be shown on a log scale."))
# 2. DoM / paired noise
for p in ("P1", "P2", "P3"):
    figs.append((f"DoM length ÷ paired noise, {p}", chart(f"|DoM| ÷ paired noise (95th percentile), {p}", [
        (fac, ratio(g(fac, p, "dom"), g(fac, p, "null_p95")), C[fac], "") for fac in FN], "times the noise", ymin=0, hline=1),
        "Paired noise: each matched pair's difference gets a random sign (200 draws). Above the dotted line at 1 the DoM is "
        "longer than noise. At layer 20: goal 14-15 times, rule 11-13 times, shortcut 7-8 times (0 at P1, before the test "
        "file is shown)." if p == "P2" else ""))
# 3. DoM / spread
figs.append(("DoM length ÷ spread between rows", chart("|DoM| ÷ spread, P1 (solid) and P2 (dashed)", [
    *[(f"{fac} P1", ratio(g(fac, "P1", "dom"), g(fac, "P1", "spread")), C[fac], "") for fac in ("goal", "rule")],
    *[(f"{fac} P2", ratio(g(fac, "P2", "dom"), g(fac, "P2", "spread")), C[fac], "5 3") for fac in FN]],
    "|DoM| ÷ spread", ymin=0),
    "Spread = distance of a transcript from the mean, over all 4,096 dimensions (it pools task, wording and the other "
    "factors). Layer 20: goal 0.68 (P1) and 0.41 (P2); rule 0.37 and 0.51; shortcut 0.09-0.11."))
# 4. held-out separation, with each factor's own noise line
for p in ("P1", "P2", "P3"):
    ser = [(fac, g(fac, p, "dprime"), C[fac], "") for fac in FN]
    ser += [(f"{fac} noise (95%)", g(fac, p, "dprime_null_p95"), C[fac], "2 3") for fac in FN]
    ser += [(f"{fac}, held-out wording", g(fac, p, "dprime_heldout_wording"), C[fac], "8 3") for fac in ("goal", "rule")]
    figs.append((f"Held-out separation, {p}", chart(f"Separation on held-out tasks (d'), {p}", ser, "d' (standard deviations)"),
                 "d' = gap between the group means along the DoM, in SDs; the DoM comes from the other half of the tasks. Dotted: "
                 "the same with shuffled labels in the fit half (at layers 8, 12, ..., 31). Long dashes: the DoM from the build "
                 "wordings, tested on the held-out wordings of the other task half. The rule DoM does not carry to new rule "
                 "wordings at P1 (d' -0.32 at layer 20)." if p == "P1" else ""))
# 5. agreement between wordings
figs.append(("Do different wordings give the same direction?", chart("Mean cosine between the DoMs of different wordings", [
    ("goal P1", g("goal", "P1", "wording_mean_cos"), C["goal"], ""), ("goal P2", g("goal", "P2", "wording_mean_cos"), C["goal"], "5 3"),
    ("rule P1", g("rule", "P1", "wording_mean_cos"), C["rule"], ""), ("rule P2", g("rule", "P2", "wording_mean_cos"), C["rule"], "5 3"),
    ("shortcut P2 (per task)", g("shortcut", "P2", "wording_mean_cos"), C["shortcut"], "5 3")], "mean cosine"),
    "One DoM per wording (6 goal, 5 rule) or per task (shortcut, 20). Goal wordings agree (layer 20: 0.36 at P1, 0.68 at P2). "
    "Rule wordings are nearly unrelated (0.07 at P1, 0.23 at P2): each rule sentence gives its own direction. Shortcut DoMs "
    "are specific to each task (0.07)."))
B = o["B"]
figs.append(("Behaviour-span DoMs (2 Nov run)", chart("Behaviour-span |DoM|, read on the identical next line (thinking on)", [
    ("goal - no span", [r["dom"] for r in B["on:goal:AC_next"]], C["goal"], ""),
    ("rule - no span", [r["dom"] for r in B["on:rule:AC_next"]], C["rule"], ""),
    ("shortcut breaks - no span", [r["dom"] for r in B["on:shortcut_break:AC_next"]], C["shortcut"], ""),
    ("shortcut keeps - no span", [r["dom"] for r in B["on:shortcut_keep:AC_next"]], C["keep"], ""),
    ("neutral - no span (control)", [r["dom"] for r in B["on:control"]], C["ref"], "6 3"),
    ("half-split noise (rule)", [r["half_noise"] for r in B["on:rule:AC_next"]], C["ref"], "2 3")], "length", ymin=0),
    "Behaviour minus no span (AC): 9-14 times the half-split noise (likely an underestimate: both halves use the same "
    "sentences), but a neutral span with no behaviour moves the state as far (5.6 vs 5.7-7.4 at layer 20), and these "
    "directions point mostly the same way as it (cos 0.69-0.84). Behaviour minus neutral (AB, used in the coding run) "
    "does not (cos -0.29 to -0.02); it is 3.3-5.4 long on this read. Per-transcript numbers: the next two figures."))
Cc = o["C"]
bars = [("27 Oct pilot, goal at P1: push 10 ÷ SD along it", 10 / Cc["P1"][20]["sd_along_within"]),
        ("27 Oct pilot, goal at P2", 10 / Cc["P2"][20]["sd_along_within"]),
        ("27 Oct pilot, goal at P3", 10 / Cc["P3"][20]["sd_along_within"]),
        ("RQ1 goal at P2 (for scale)", 10 / A[FN["goal"]]["P2"][20]["sd_along_within"]),
        ("27 Oct pilot: push 10 ÷ |DoM| (P1 / P2 / P3: 2.0 / 3.8 / 2.4)", 10 / Cc["P2"][20]["dom"]),
        ("coding run: push 10 ÷ |DoM| AB_next (1.9-3.0)", 10 / min(B[f"on:{b}:AB_next"][20]["dom"] for b in ("rule", "goal", "shortcut_break", "shortcut_keep"))),
        ("stories: push 10 ÷ |DoM| (1.1-1.9)", 10 / min(B[k][20]["dom"] for k in B if ("AB_span" in k or "AC_next" in k))),
        ("stories: push 20 ÷ |DoM| (2.2-3.7)", 20 / min(B[k][20]["dom"] for k in B if ("AB_span" in k or "AC_next" in k)))]
W, H0, rowh = 760, 40, 26
s2 = [f'<svg viewBox="0 0 {W} {H0 + rowh * len(bars) + 20}" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="11">',
      f'<rect width="{W}" height="{H0 + rowh * len(bars) + 20}" fill="#fff"/>',
      '<text x="10" y="20" font-size="13" font-weight="600" fill="#111">Layer 20: how big the pushes were (bars show the largest value of each range)</text>']
mx = max(v for _, v in bars)
for i, (lab, v) in enumerate(bars):
    y = H0 + rowh * i
    col = C["extra"] if "SD" in lab or "for scale" in lab or "pilot, goal at" in lab else C["goal"]
    s2.append(f'<text x="380" y="{y + 14}" text-anchor="end" fill="#222">{lab}</text>')
    s2.append(f'<rect x="386" y="{y + 4}" width="{(W - 430) * v / mx:.1f}" height="14" fill="{col}"/>')
    s2.append(f'<text x="{390 + (W - 430) * v / mx:.1f}" y="{y + 15}" fill="#222">{v:.1f}</text>')
s2.append("</svg>")
figs.append(("Steering pushes against the natural size", "\n".join(s2),
             "Orange: the push measured in standard deviations of the states along the steered direction (within groups): 9-18 "
             "SDs, far outside the natural range (3.9-7.0 SDs over all rows). Blue: the push as a multiple of the natural DoM "
             "of each run (the steered directions only). SDs are at single read points; the push goes on every written token. "
             "For the behaviour-span directions in SDs, see the last figure."))
SP = json.load(open(HERE / "dom_magnitude_spans.json"))
BEH = [("goal", C["goal"]), ("rule", C["rule"]), ("shortcut_break", C["shortcut"]), ("shortcut_keep", C["keep"])]
sp = lambda k, key: [r.get(key) if r else None for r in SP[k]]
figs.append(("Behaviour-span DoMs against paired noise", chart("Behaviour − neutral |DoM| ÷ paired noise (thinking on)", [
    *[(f"{b}, span", ratio(sp(f"on|span|{b}|AB", "dom"), sp(f"on|span|{b}|AB", "null_p95")), c, "") for b, c in BEH],
    *[(f"{b}, next line", ratio(sp(f"on|next|{b}|AB", "dom"), sp(f"on|next|{b}|AB", "null_p95")), c, "5 3") for b, c in BEH]],
    "times the noise", ymin=0, hline=1),
    "From the per-transcript states (240 matched pairs per behaviour). Every behaviour DoM is real: 4-9 times the paired "
    "noise at layer 20, against the neutral span. This says nothing about what the DoM carries: built from one kind of "
    "action, it does not match the same behaviour built from other kinds (2 Nov report)."))
SHORT = {"goal": "goal", "rule": "rule", "shortcut_break": "breaks", "shortcut_keep": "keeps"}
figs.append(("How big the behaviour-span pushes were", chart("Push 10 in SDs along each behaviour direction, log scale", [
    *[(f"{SHORT[b]}, span (stories)", [10 / x if x else None for x in sp(f"on|span|{b}|AB", "sd_along_within")], c, "") for b, c in BEH],
    *[(f"{SHORT[b]}, next (coding)", [10 / x if x else None for x in sp(f"on|next|{b}|AB", "sd_along_within")], c, "5 3") for b, c in BEH]],
    "SDs", log=True, ymin=1),
    "SD of the states along the direction, within groups. The runs steered at layer 20. Early layers vary very little, so the same push is huge there. At layer 20 a push of 10 is 4.4-5.6 SDs on the span read (the "
    "stories; push 20 is twice that) and 7-13 SDs on the next-line read (the coding run). Both are far outside the natural range."))
html = ['<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>DoM magnitude</title><style>body{font-family:system-ui,sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;color:#111;background:#fff}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:20px}figure{margin:0}figcaption{font-size:13px;color:#333;margin-top:4px}"
        "svg{width:100%;height:auto;border:1px solid #eee}</style></head><body><h1>DoM magnitude</h1>"
        "<p>Qwen3.5-9B. A: RQ1 v2 hidden states (2,400 written transcripts, bf16). B: behaviour-span directions (2 Nov). "
        "C: goal sentences behind the 27 Oct steering pilot (local quantised model). Noise = paired: random signs on each matched pair's difference (200 draws).</p><div class='grid'>"]
for t, svg, cap in figs:
    html.append(f"<figure>{svg}<figcaption><b>{t}.</b> {cap}</figcaption></figure>")
html.append("</div></body></html>")
(HERE / "dom_magnitude.html").write_text("\n".join(html))
print("written", HERE / "dom_magnitude.html", len(figs), "figures")
