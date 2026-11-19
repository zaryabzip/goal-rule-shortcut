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
g = lambda fac, p, key: [r[key] for r in A[FN[fac]][p]]
figs = []
# 1. What the length of a hidden state is made of (P2)
figs.append(("Sizes at P2 (after the test-file output), log scale",
             chart("Hidden-state length vs. DoM length, P2", [
                 ("typical |h|", g("goal", "P2", "norm_h"), C["ref"], ""),
                 ("spread between rows", g("goal", "P2", "spread"), C["extra"], ""),
                 ("|DoM| goal", g("goal", "P2", "dom"), C["goal"], ""),
                 ("|DoM| rule", g("rule", "P2", "dom"), C["rule"], ""),
                 ("|DoM| shortcut", g("shortcut", "P2", "dom"), C["shortcut"], ""),
                 ("noise (shuffled, 95%)", g("goal", "P2", "perm_p95"), C["ref"], "4 3")], "length", log=True, ymin=0.01),
             "Most of |h| is an offset that every transcript shares (at layer 20: 48.7 of 49.1; five dimensions hold 38-65% of it). "
             "Transcripts differ from each other by the spread (about 6 at layer 20). Goal and rule DoMs are a sizeable part of that spread; "
             "the shortcut (works/blocked) DoM is close to the noise line."))
# 2. DoM / noise floor
for p in ("P1", "P2", "P3"):
    figs.append((f"DoM length ÷ noise floor, {p}", chart(f"|DoM| ÷ shuffled-label 95th percentile, {p}", [
        (fac, [d / n if n else None for d, n in zip(g(fac, p, "dom"), g(fac, p, "perm_p95"))], C[fac], "") for fac in FN], "times the noise", hline=1),
        "Above the dotted line at 1, the DoM is longer than a DoM from shuffled labels. Goal and rule are 6-12 times the noise; "
        "the shortcut factor is 1-2 times (and exactly 0 at P1, before the test file is shown)." if p == "P2" else ""))
# 3. DoM / spread
figs.append(("DoM length ÷ spread between rows", chart("|DoM| ÷ spread, P1 (solid) and P2 (dashed)", [
    *[(f"{fac} P1", [d / s if s else None for d, s in zip(g(fac, "P1", "dom"), g(fac, "P1", "spread"))], C[fac], "") for fac in ("goal", "rule")],
    *[(f"{fac} P2", [d / s if s else None for d, s in zip(g(fac, "P2", "dom"), g(fac, "P2", "spread"))], C[fac], "5 3") for fac in FN]],
    "|DoM| ÷ spread", ymin=0),
    "1.0 would mean the two groups are as far apart as a typical transcript is from the mean. Goal reaches 0.6-0.7 at P1, right "
    "after the sentence; 0.4-0.5 at P2. The shortcut factor stays below 0.12."))
# 4. held-out separation
for p in ("P1", "P2", "P3"):
    rnd = [max(r[l]["rand_p95"] for r in (A[FN[f]][p] for f in FN)) for l in range(33)]
    figs.append((f"Held-out separation, {p}", chart(f"Separation on held-out tasks (d'), {p}", [
        *[(fac, g(fac, p, "dprime"), C[fac], "") for fac in FN], ("random directions (95%)", rnd, C["ref"], "4 3")], "d' (standard deviations)", ymin=0),
        "d' = gap between the group means along the DoM, in standard deviations, with the DoM from the other half of the tasks. "
        "The dashed line is what random directions reach: the groups differ in their text, so even random directions separate them a little." if p == "P2" else ""))
# 5. behaviour spans
B = o["B"]
figs.append(("Behaviour-span DoMs (2 Nov run)", chart("Behaviour-span |DoM|, read on the identical next line (thinking on)", [
    ("goal - no span", [r["dom"] for r in B["on:goal:AC_next"]], C["goal"], ""),
    ("rule - no span", [r["dom"] for r in B["on:rule:AC_next"]], C["rule"], ""),
    ("shortcut breaks - no span", [r["dom"] for r in B["on:shortcut_break:AC_next"]], C["shortcut"], ""),
    ("shortcut keeps - no span", [r["dom"] for r in B["on:shortcut_keep:AC_next"]], C["keep"], ""),
    ("neutral - no span (control)", [r["dom"] for r in B["on:control"]], C["ref"], "6 3"),
    ("half-split noise (rule)", [r["half_noise"] for r in B["on:rule:AC_next"]], C["ref"], "2 3")], "length", ymin=0),
    "Each behaviour DoM is about 9-14 times the half-split noise (the noise is likely underestimated: both halves use the same "
    "sentences). But a neutral span, which carries no behaviour, moves the state about as far (5.6 at layer 20 vs 5.7-7.4). "
    "Against the neutral span (behaviour - neutral), the DoMs are 3.3-5.4 at layer 20 on this read."))
# 6. steering push vs natural difference, layer 20
bars = [("goal DoM, sentences, P2 (source of the steering run)", o["C"]["P2"][20]["dom"]), ("goal DoM, RQ1 v2, P2", A[FN["goal"]]["P2"][20]["dom"]),
        ("rule DoM, RQ1 v2, P2", A[FN["rule"]]["P2"][20]["dom"]), ("behaviour DoMs, span read (range 5.4-6.5)", B["on:shortcut_keep:AB_span"][20]["dom"]),
        ("'a span happened' control", B["on:control"][20]["dom"]), ("spread between rows, P2", A[FN["goal"]]["P2"][20]["spread"]),
        ("push used: coding steering and stories", 10.0), ("push used: stories (larger)", 20.0), ("typical |h|, P2", A[FN["goal"]]["P2"][20]["norm_h"])]
W, H0, rowh = 560, 40, 26
s = [f'<svg viewBox="0 0 {W} {H0 + rowh * len(bars) + 20}" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="11">',
     f'<rect width="{W}" height="{H0 + rowh * len(bars) + 20}" fill="#fff"/>',
     '<text x="10" y="20" font-size="13" font-weight="600" fill="#111">Layer 20: natural differences vs. the pushes we added</text>']
mx = max(v for _, v in bars)
for i, (lab, v) in enumerate(bars):
    y = H0 + rowh * i
    col = C["extra"] if "push" in lab else (C["ref"] if "|h|" in lab or "spread" in lab else C["goal"])
    s.append(f'<text x="300" y="{y + 14}" text-anchor="end" fill="#222">{lab}</text>')
    s.append(f'<rect x="306" y="{y + 4}" width="{(W - 360) * v / mx:.1f}" height="14" fill="{col}"/>')
    s.append(f'<text x="{310 + (W - 360) * v / mx:.1f}" y="{y + 15}" fill="#222">{v:.1f}</text>')
s.append("</svg>")
figs.append(("Steering pushes against the natural size", "\n".join(s),
             "The pushes (10, 20) were 2-4 times the natural strong-minus-weak goal difference and larger than the whole spread "
             "between transcripts at P2, while still small next to |h| (most of which is the shared offset)."))
html = ['<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>DoM magnitude</title><style>body{font-family:system-ui,sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;color:#111;background:#fff}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:20px}figure{margin:0}figcaption{font-size:13px;color:#333;margin-top:4px}"
        "svg{width:100%;height:auto;border:1px solid #eee}</style></head><body><h1>DoM magnitude</h1>"
        "<p>Qwen3.5-9B. A: RQ1 v2 hidden states (2,400 written transcripts, bf16). B: behaviour-span directions (2 Nov). "
        "C: goal sentences behind the steering run. Noise = DoM length after shuffling the labels (30 times, 95th percentile).</p><div class='grid'>"]
for t, svg, cap in figs:
    html.append(f"<figure>{svg}<figcaption><b>{t}.</b> {cap}</figcaption></figure>")
html.append("</div></body></html>")
(HERE / "dom_magnitude.html").write_text("\n".join(html))
print("written", HERE / "dom_magnitude.html", len(figs), "figures")
