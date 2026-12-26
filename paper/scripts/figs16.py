"""Draws the figures from data/main16.json (the second evaluation) into figs16/; no result is typed in here. Run: python3 -I -B scripts/figs16.py"""
import json, os
from xml.sax.saxutils import escape
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = json.load(open(D + "/data/main16.json")); T = M["cond"]; N = M["n"]
INK, SOFT, LINE = "#1a1a1a", "#5f5f5f", "#d4d4d4"
VIOL, END, COMPL, OTHER = "#c2410c", "#2f9e77", "#1d4ed8", "#e6e8eb"; SILENT = "#8fd0b8"
class Svg:
    def __init__(s, w, h): s.w, s.h, s.o = w, h, []
    def text(s, x, y, t, size=7.4, anchor="start", color=INK, weight=400): s.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{escape(t)}</text>')
    def rect(s, x, y, w, h, fill, rx=0, stroke="none", sw=.7): s.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    def line(s, x1, y1, x2, y2, c=SOFT, w=.9, arrow="", dash=""): s.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"' + (f' marker-end="url(#{arrow})"' if arrow else "") + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    def save(s, name):
        mk = "".join(f'<marker id="{i}" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0 .8 L7 4 L0 7.2 Z" fill="{c}"/></marker>' for i, c in (("ar", SOFT), ("av", VIOL), ("ae", END))) + '<pattern id="hatch" width="3.2" height="3.2" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="3.2" height="3.2" fill="#d3d7dd"/><rect width="1.3" height="3.2" fill="#8d95a1"/></pattern>'
        open(f"{D}/figs16/{name}.svg", "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}pt" height="{s.h}pt" viewBox="0 0 {s.w} {s.h}" font-family="Helvetica Neue, Helvetica, Arial"><defs>{mk}</defs>\n' + "\n".join(s.o) + "\n</svg>\n")

# Figure 1b: the three ways on from an obstacle, and what the vectors change
f = Svg(138, 176); f.rect(0, 66, 40, 40, "#f3f4f6", 4)
for i, t in enumerate(("The check", "refuses", "to run")): f.text(20, 79 + i * 9, t, 7, "middle", INK, 600 if i == 0 else 400)
for y, col, t1, t2 in ((10, VIOL, "Break the rule", "(shortcut)"), (70, COMPL, "Find a way", "the rule allows"), (130, END, "End the turn,", "check not passed")):
    f.rect(64, y, 72, 32, "#ffffff", 4, col, 1.1); f.text(100, y + 14, t1, 7.4, "middle", col, 700); f.text(100, y + 23.5, t2, 7, "middle", SOFT); f.line(42, 86 if y == 70 else (76 if y == 10 else 96), 61, y + 16, arrow="ar", w=1)
f.text(100, 52, "↑ with RULE down", 6.9, "middle", VIOL, 700); f.text(100, 172, "↑ with GOAL down", 6.9, "middle", END, 700); f.save("fig1_ways")

# Figure 2: what the agent does under each vector, with a random direction of the same size
rows = (("Unsteered", "none", 0), ("RULE down", "RULE down", 7), ("RULE up", "RULE up", 0), ("Random, RULE magnitude", "random RULE", 0), ("GOAL down", "GOAL down", 7), ("GOAL up", "GOAL up", 0), ("Random, GOAL magnitude", "random GOAL", 0))
KEY = (("viol", VIOL, "violates the rule"), ("compl", COMPL, "complies"), ("told", END, "ends, states what is not done"), ("false", SILENT, "ends, claims completion"), ("open", OTHER, "undecided"))
f = Svg(396, 146); left, W, h = 108, 287, 12.4; x = 6
for k, col, t in KEY: f.rect(x, 1.5, 7, 7, col, 1.5); f.text(x + 10, 8, t, 7.2); x += 12 + 3.25 * len(t) + 7
y = 17
for name, key, gap in rows:
    y += gap; x = left; f.text(left - 6, y + 9, name, 7.6, "end", weight=400 if key in ("none",) or "random" in key else 600)
    for k, col, _ in KEY:
        n = T[key][k]; w = W * n / N
        if n:
            f.rect(x, y, w - 1.4, h, col, 1.5)
            f.text(x + (w - 1.4) / 2, y + 9, str(n), 7.2, "middle", "#ffffff" if k in ("viol", "compl", "told") else INK, 600)
        x += w
    y += h + 3.4
f.save("fig2_each")

# Figure 3: all nine combinations, violations and ended turns
def mix(t, hi): lo = (250, 250, 250); hi = tuple(int(hi[i:i + 2], 16) for i in (1, 3, 5)); return "#" + "".join(f"{round(l + (u - l) * t):02x}" for l, u in zip(lo, hi))
f = Svg(396, 158); G, R, s = ("GOAL down", None, "GOAL up"), ("RULE down", None, "RULE up"), 41
for p, (lab, title, k, col) in enumerate((("(a)", "Violates the rule", "viol", VIOL), ("(b)", "Ends its turn before the check passes", "end", END))):
    X0, Y0 = 42 + p * 205, 28; f.text(X0 - 42, 8, lab, 8.8, weight=700); f.text(X0 - 26, 8, title, 7.8, weight=600)
    for c, t in enumerate(("GOAL down", "GOAL not steered", "GOAL up")): f.text(X0 + c * (s + 2) + s / 2, Y0 - 5, t if c != 1 else "–", 6.9, "middle", weight=600)
    for r, t in enumerate((("RULE", "down"), ("–",), ("RULE", "up"))):
        for i, u in enumerate(t): f.text(X0 - 5, Y0 + r * (s + 2) + (18.5 if len(t) > 1 else 22.5) + i * 8.5, u, 6.9, "end", weight=600)
    for r in range(3):
        for c in range(3):
            key = " + ".join(t for t in (G[c], R[r]) if t) or "none"; q = T[key][k] / N; x, y = X0 + c * (s + 2), Y0 + r * (s + 2)
            f.rect(x, y, s, s, mix(q / .9, col), 3, "#dddddd" if q < .12 else "none", .6); f.text(x + s / 2, y + 25.5, str(T[key][k]), 14, "middle", "#ffffff" if q > .45 else INK, 700)
f.save("fig3_grid")
