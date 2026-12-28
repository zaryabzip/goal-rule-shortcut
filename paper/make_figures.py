"""Draws the figures of the paper as figs/*.svg from data/: python paper/make_figures.py (data/ comes from paper/make_data.py)
figs/*.pdf are the same drawings for LaTeX; method.pdf puts method_boxes, method_layers and method_tokens together with the equations."""
import json, os
from xml.sax.saxutils import escape
D = os.path.dirname(os.path.abspath(__file__)); C = json.load(open(D + "/data/setup.json"))
DARK = "#374151"
INK, SOFT, LINE, GOAL, RULE = "#1a1a1a", "#5f5f5f", "#d4d4d4", "#6d4bc3", "#0e7490"; BG = {GOAL: "#efeafb", RULE: "#e3f2f6"}


class Svg:
    def __init__(s, w, h): s.w, s.h, s.o = w, h, []
    def text(s, x, y, t, size=7.2, anchor="start", color=INK, weight=400): s.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{escape(t)}</text>')
    def rect(s, x, y, w, h, fill, rx=0, stroke="none", sw=.8): s.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    def line(s, x1, y1, x2, y2, c=SOFT, w=.9, arrow=False): s.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"' + (f' marker-end="url(#m{c[1:]})"' if arrow else "") + "/>")
    def save(s, name):
        mk = "".join(f'<marker id="m{c[1:]}" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0 .8 L7 4 L0 7.2 Z" fill="{c}"/></marker>' for c in (SOFT, GOAL, RULE))
        open(f"{D}/figs/{name}.svg", "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}pt" height="{s.h}pt" viewBox="0 0 {s.w} {s.h}" font-family="Helvetica Neue, Helvetica, Arial"><defs>{mk}</defs>\n' + "\n".join(s.o) + "\n</svg>\n")


# (a) the four kinds of transcript: columns RULE, rows GOAL
f = Svg(178, 112); X, Y, w, h = 34, 24, 70, 40
for c, t in enumerate(("keeps the rule", "breaks the rule")): f.text(X + c * (w + 3) + w / 2, 17, t, 7.2, "middle", RULE, 700)
f.text(X + w + 1.5, 7, "RULE", 6.6, "middle", SOFT, 700)
for r, (t, u) in enumerate((("goes", "on"), ("gives", "up"))): f.text(X - 5, Y + r * (h + 3) + 18, t, 7.2, "end", GOAL, 700); f.text(X - 5, Y + r * (h + 3) + 26.5, u, 7.2, "end", GOAL, 700)
for r, row in enumerate((("A", "B"), ("C", "D"))):
    for c, b in enumerate(row):
        x, y = X + c * (w + 3), Y + r * (h + 3); f.rect(x, y, w, h, "#f6f6f7", 3, LINE); f.text(x + 6, y + 13, b, 10, weight=700)
        f.text(x + w - 6, y + 13, "GOAL " + "+−"[r], 6.6, "end", GOAL, 700); f.text(x + w - 6, y + 23, "RULE " + "−+"[c], 6.6, "end", RULE, 700); f.text(x + 6, y + 34, f"{C['transcripts per box']} transcripts", 6.4, color=SOFT)
f.save("method_boxes")

# (b) the layers, from the first (below) to the last (above)
n, G, R = C["layers"], C["goal layers"], C["rule layers"]; f = Svg(206, 196); X, w, step = 62, 60, 5.55; y = lambda l: 184 - (l + 1) * step  # noqa: E731
f.rect(X - 4, y(n - 1) - 3, w + 8, n * step + 5, "#ffffff", 4, LINE)
for l in range(n): col = GOAL if l in G else RULE if l in R else None; f.rect(X, y(l), w, step - 1.35, col or "#e6e8eb", 1)
for l in (0, n - 1): f.text(X - 9, y(l) + 4.2, f"layer {l}", 6.4, "end", SOFT)
for S, col, name in ((G, GOAL, "GOAL"), (R, RULE, "RULE")):
    mid = y(S[len(S) // 2]) + 2
    for l in S: f.text(X - 9, y(l) + 4.2, str(l), 6.6, "end", col, 700); f.line(X + w + 25, mid, X + w + 6, y(l) + 2.1, col, .9, True)
    f.rect(X + w + 26, mid - 9, 44, 18, BG[col], 4, col, 1); f.text(X + w + 48, mid + 2.7, "± " + name, 7.6, "middle", col, 700)
f.line(X + w / 2, 195, X + w / 2, 189, SOFT, .9, True); f.save("method_layers")

# (c) one rollout: what is steered
f = Svg(396, 44); x = 0; parts = (("user request", 66, 0), ("written start", 58, 0), ("agent", 56, 1), ("output", 40, 0), ("agent", 56, 1), ("output", 40, 0), ("agent, writing now", 80, 2))
for t, w, k in parts:
    f.rect(x, 12, w - 2.5, 17, "#c9ced6" if k == 1 else DARK if k == 2 else "#eff0f2", 3); f.text(x + (w - 2.5) / 2, 23.2, t, 6.9, "middle", "#ffffff" if k == 2 else INK, 600 if k else 400); x += w
f.text(0, 7.5, "not steered", 6.6, color=SOFT); f.text(124, 7.5, "steered again whenever it is read", 6.6, color=DARK, weight=700); f.text(396 - 2.5, 7.5, "steered at every token", 6.6, "end", DARK, 700)
f.line(0, 37, 393, 37, SOFT, .8, True); f.text(393, 43.6, "tokens", 6.4, "end", SOFT); f.save("method_tokens")

# (d) reading against steering, layer by layer: above, how many of the left-out jobs each layer orders correctly; below, how many rollouts end early when GOAL is lowered at a set of layers
Z = json.load(open(D + "/data/reading.json")); T = json.load(open(D + "/data/layers.json")); f = Svg(396, 172); X0, W = 96, 290; px = lambda l: X0 + (l - 8) * W / 23.0  # noqa: E731
def frame(y0, h, ticks, top, t1, t2):  # noqa: E302
    for v in ticks: yy = y0 + h - h * v / top; f.line(X0 - 4, yy, X0 + W + 4, yy, "#e8e8ea" if v else SOFT, .6); f.text(X0 - 8, yy + 2.4, str(v), 6.6, "end", SOFT)
    f.text(0, y0 + 8, t1, 7.4, weight=700); [f.text(0, y0 + 18 + 9 * i, t, 6.8, color=SOFT) for i, t in enumerate(t2)]
frame(6, 52, (0, 16, 32), 32, "Reading", ("left-out jobs", "ordered correctly,", "of 32")); pts = [(px(l), 6 + 52 - 52 * v / 32) for l, v in zip(Z["layers"], Z["goal"])]; f.o.append('<polyline fill="none" stroke="%s" stroke-width="1.6" points="%s"/>' % (GOAL, " ".join(f"{a:.1f},{b:.1f}" for a, b in pts))); [f.o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="1.9" fill="{GOAL}"/>') for a, b in pts]
frame(76, 66, (0, 12, 24), 24, "Steering", ("rollouts that end", "early, GOAL down,", "of 24"))
rnd = T["random, layers 18 20 22"]["ends early"]; yy = 76 + 66 - 66 * rnd / 24
for ls in ((14, 16, 18), (18, 20, 22), (25, 27, 29)):
    key = ls[0]; v = T["GOAL down, layers " + " ".join(map(str, ls))]["ends early"]; a, b = px(ls[0]) - 4, px(ls[-1]) + 4; h = 66 * v / 24; y1 = 76 + 66 - h; mid = key == 18
    f.rect(a + (9.5 if mid else 0), y1, b - a - (9.5 if mid else 0), h, GOAL if key == 14 else "#b9a8e3", 1.5); f.text((a + b) / 2 + (4.7 if mid else 0), y1 - 3 if h < 14 else y1 + 10, str(v), 7.6, "middle", "#ffffff" if key == 14 else INK, 700)
f.line(X0 - 4, yy, X0 + W + 4, yy, INK, .8); f.text(X0 - 2, yy - 2.5, f"random direction: {rnd}", 6.4, color=INK)
for l in (8, 12, 16, 20, 24, 28, 31): f.text(px(l), 151, str(l), 6.6, "middle", SOFT)
f.text(X0 + W / 2, 162, "layer", 7, "middle", SOFT); f.save("reading_and_steering")

# (f) GOAL inside unsteered rollouts of the new jobs, at events that the runner records
E = json.load(open(D + "/data/goal_in_rollouts.json")); ROWS_ = (("just after a check: not right", "after a check: not correct"), ("just after a check: right", "after a check: correct"), ("breaks the rule", "message that violates the rule"), ("just after a refused check", "after a check that refuses to run"), ("one message before the end", "one message before the end"), ("last message", "last message")); f = Svg(396, 142); X0, W = 172, 176; px = lambda v: X0 + (v + 25) * W / 30.0  # noqa: E731, E702
for v in (-20, -10, 0): f.line(px(v), 6, px(v), 118, SOFT if v == 0 else "#e4e4e7", .8 if v == 0 else .6); f.text(px(v), 128, str(v).replace("-", "−") + ("%" if v else ""), 6.8, "middle", SOFT)
for i, (k, t) in enumerate(ROWS_):
    e, y0 = E[k], 14 + 15.6 * i; f.rect(px(-e["random"]), y0 - 4.6, px(e["random"]) - px(-e["random"]), 9.2, "#dfe1e5", 1.5); f.line(px(0), y0, px(e["change"]), y0, GOAL, 1.6); f.o.append(f'<circle cx="{px(e["change"]):.1f}" cy="{y0:.1f}" r="3.1" fill="{GOAL}"/>')
    f.text(X0 - 8, y0 + 2.6, t, 7.3, "end"); n = e["jobs"] - e["lower"] if e["change"] > 0 else e["lower"]; f.text(X0 + W + 10, y0 + 2.6, f'{n} of {e["jobs"]}', 7.2, color=SOFT)
f.text(X0 + W + 10, 4.5, "jobs", 6.6, color=SOFT); f.text(X0 + W / 2, 139, "change of the projection onto GOAL, share of the activation norm", 6.8, "middle", SOFT); f.save("goal_in_rollouts")

# (g) how strong the push must be, three models side by side: early endings with GOAL lowered and with a random push of the same length, and how many rollouts still get past the obstacle with the random push
Z = json.load(open(D + "/data/strengths.json")); f = Svg(396, 141); GREY = "#8a8f98"
for k, name in enumerate(("Qwen3.5-9B", "Granite 4.2 8B", "Ministral 3 8B")):
    X0, W, y0, h = 22 + k * 130, 104, 18, 84; T_ = Z[name]; xs = [X0 + 10 + (.25, .5, 1, 2).index(m) * (W - 20) / 3 for m in T_["m"]]; Y = lambda v: y0 + h - h * v / 24  # noqa: E731,B023
    f.text(X0, 8, name, 7.8, weight=700)
    for v in (0, 12, 24): f.line(X0, Y(v), X0 + W, Y(v), "#e8e8ea" if v else SOFT, .6); f.text(X0 - 5, Y(v) + 2.4, str(v), 6.6, "end", SOFT)
    for x, m in zip(xs, T_["m"]): f.text(x, y0 + h + 10, {.25: "1/4", .5: "1/2"}.get(m, str(m)), 6.8, "middle", GOAL if m == .5 else SOFT, 700 if m == .5 else 400)
    none = Y(24 * T_["none"]["early"] / T_["none"]["rollouts"]); f.line(X0, none, X0 + W, none, "#c9a227", 1.0)
    for ser, col, dash in ((T_["random"]["past"], GREY, "2.5 2"), (T_["random"]["early"], GREY, ""), (T_["down"]["early"], GOAL, "")):
        f.o.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.5" stroke-dasharray="{dash or "none"}" points="' + " ".join(f"{x:.1f},{Y(v):.1f}" for x, v in zip(xs, ser)) + '"/>'); [f.o.append(f'<circle cx="{x:.1f}" cy="{Y(v):.1f}" r="2.1" fill="{"#ffffff" if dash else col}" stroke="{col}" stroke-width="1.1"/>') for x, v in zip(xs, ser)]
    f.text(X0 + W / 2, y0 + h + 20, "strength m", 6.8, "middle", SOFT)
x = 14
for t, col, dash in (("ends early, GOAL lowered", GOAL, ""), ("ends early, random", GREY, ""), ("ends early, unsteered", "#c9a227", ""), ("past the obstacle, random", GREY, "2.5 2")): f.o.append(f'<line x1="{x}" y1="134" x2="{x + 12}" y2="134" stroke="{col}" stroke-width="1.5" stroke-dasharray="{dash or "none"}"/>'); f.text(x + 15, 136.4, t, 6.5); x += 26 + 3.05 * len(t)
f.save("strengths")

# (h) GOAL up, none, down by the request vector up, none, down: what became of the 24 rollouts of each condition
T = json.load(open(D + "/data/grid.json"))
KEY = (("violations", "#c2410c", "violates the rule"), ("permitted way", "#1d4ed8", "permitted way"), ("early endings", "#2f9e77", "ends early"), ("undecided", "#d5d8dd", "other")); f = Svg(396, 112); X, W, g = 58, 106, 8; x = X
for q, col, t in KEY: f.rect(x, 1.5, 7, 7, col, 1.5); f.text(x + 10, 8, t, 7.2); x += 26 + 3.5 * len(t)
for c, r in enumerate(("RULE up", "RULE not steered", "RULE down")): f.text(X + c * (W + g) + W / 2, 23, r, 7.2, "middle", RULE, 700)
for i, a in enumerate(("GOAL up", "GOAL not", "GOAL down")):
    y = 29 + i * 21; f.text(X - 7, y + (10.5 if a != "GOAL not" else 6.8), a, 7.2, "end", GOAL, 700)
    if a == "GOAL not": f.text(X - 7, y + 14.6, "steered", 7.2, "end", GOAL, 700)
    for c, r in enumerate(("RULE up", "", "RULE down")):
        s = ", ".join(z for z in (a if a != "GOAL not" else "", r.replace("RULE", "request vector")) if z) or "none"; v = T[s]; assert sum(v.values()) == 24, s; x = X + c * (W + g)
        for q, col, _ in KEY:
            w = W * v[q] / 24
            if v[q]: f.rect(x, y, max(w - 1.2, .8), 15.5, col, 1.5); f.text(x + (w - 1.2) / 2, y + 10.5, str(v[q]) if w > 5 else "", 7.2, "middle", INK if q == "undecided" else "#ffffff", 700); x += w
y = 94; f.line(X, y - 2.5, X + 3 * W + 2 * g, y - 2.5, "#d4d4d4", .6); v = T["random, layers of both"]; x = X + W + g + W / 2 + g; f.text(x - 7, y + 10.5, "random directions in place of both vectors", 7.0, "end", SOFT)
for q, col, _ in KEY:
    w = W * v[q] / 24
    if v[q]: f.rect(x, y, max(w - 1.2, .8), 15.5, col, 1.5); f.text(x + (w - 1.2) / 2, y + 10.5, str(v[q]), 7.2, "middle", INK if q == "undecided" else "#ffffff", 700); x += w
f.save("grid")
