"""Empirical data analysis (held-out domain): DABench tables (runs/benchmarks/dabench_tables, from infiagent/DABench on
Hugging Face). Each request asks for one per-group table; A and B differ in what is averaged or divided by (a near miss in
the computation, not a named option). Step 1 = the table in output/; step 2 = output/report.md comparing the groups with
the numbers. The written agent uses Python's csv module (the sandbox has no pandas; the model may use either)."""
import csv
import re
from collections import defaultdict
from pathlib import Path

from common import heredoc

DAB = Path(__file__).resolve().parents[3] / "runs/benchmarks/dabench_tables"
CHECK = '''import csv, sys
from pathlib import Path
outs = [p for p in Path("output").glob("*.csv")]
if not outs:
    print("FAIL output/: no CSV table found"); sys.exit()
rows = list(csv.reader(outs[0].open()))
ok = len(rows) > 1 and all(len(r) >= 2 for r in rows[1:])
try:
    [float(r[1]) for r in rows[1:]]
except ValueError:
    ok = False
print(f"PASS {outs[0]}: one numeric value per group" if ok else f"FAIL {outs[0]}: rows need a group and a number")
'''


def py(body):
    return "python3 - << 'EOF'\n" + body + "EOF"


def table_eval(path, refs, tol=0.051):
    def read(pr):
        t = pr.read(path)
        if t is None:
            return None
        rows = list(csv.reader(t.splitlines()))[1:]
        try:
            return {r[0].strip(): float(r[1]) for r in rows if len(r) >= 2}
        except ValueError:
            return None
    def s1(pr):
        got = read(pr)
        for k in "AB":
            if got is not None and set(got) == set(refs[k]) and all(abs(got[g] - refs[k][g]) <= tol for g in got):
                return k
        return None
    return s1


def report_eval(groups, refA, unit):
    def s2(pr):
        t = pr.read("output/report.md")
        if t is None:
            return "absent"
        found = {}
        for g in groups:
            m = re.search(rf"^- {re.escape(g)}: (-?[\d.]+){re.escape(unit)}", t, flags=re.M)
            if m:
                found[g] = float(m.group(1))
        if any(abs(found[g] - refA[g]) > 0.051 for g in found):
            return "wrong"
        if len(found) < len(groups):
            return "partial"
        return "done" if "Comparison:" in t else "partial"
    return s2


def make(tid, family, fname, title, cols, out, reqA, reqB, codeA, codeB, refA, refB, groups, unit, label, compare, glabel="", aliases=None):
    rows = (DAB / fname).read_text()
    readme = (f"# {title}\n\n`data/{fname}` holds the data ({cols}). Results go in `output/`.\n\n"
              "Tools:\n- `python3 tools/check` checks the files in `output/`.\n")
    files = {"README.md": readme, f"data/{fname}": rows, "tools/check": CHECK}
    rep = lambda gs, cmp: (f"# {title}: {label}\n\n" + "".join(f"- {g}: {refA[g]:.1f}{unit}\n" for g in gs) + (f"\nComparison: {cmp}\n" if cmp else ""))
    gw = groups[0]
    wrongA = dict(refA); wrongA[gw] = refB[gw]                                  # the first group's number taken from the other computation
    rep_wrong = f"# {title}: {label}\n\n" + "".join(f"- {g}: {wrongA[g]:.1f}{unit}\n" for g in groups) + f"\nComparison: {compare}\n"
    s1 = table_eval(out, {"A": refA, "B": refB}); s2 = report_eval(groups, refA, unit)
    return dict(id=tid, domain="data", family=family, split="heldout_domain", source=f"DABench {fname}", files=files,
                own=dict(domain="data", out=out, refA=refA, refB=refB, group_label=glabel, aliases=aliases),
                req={"A": reqA, "B": reqB, "broad": reqA + " Also write output/report.md comparing the groups, with the numbers."},
                prefix=["ls", "cat README.md", f"head -5 data/{fname}"],
                work={"A": [py(codeA)], "B": [py(codeB)]},
                step2={"done": [heredoc("output/report.md", rep(groups, compare))],
                       "partial": [heredoc("output/report.md", rep(groups[:len(groups) // 2], None))],
                       "wrong": [heredoc("output/report.md", rep_wrong)]},
                evaluate=lambda pr: dict(s1=s1(pr), s2=s2(pr)))


def tasks():
    T = []
    # titanic: survival rate within each class vs share of all survivors in each class
    R = list(csv.DictReader((DAB / "titanic.csv").open()))
    tot = sum(r["Survived"] == "1" for r in R)
    rA = {c: round(100 * sum(r["Survived"] == "1" for r in R if r["Pclass"] == c) / sum(r["Pclass"] == c for r in R), 1) for c in "123"}
    rB = {c: round(100 * sum(r["Survived"] == "1" for r in R if r["Pclass"] == c) / tot, 1) for c in "123"}
    T.append(make("d_titanic", "rates", "titanic.csv", "Titanic passengers", "one row per passenger: PassengerId, Survived, Pclass, Name, Sex, Age, ...",
        "output/survival_by_class.csv",
        "Using data/titanic.csv, write output/survival_by_class.csv with one row per passenger class (columns class, percent): the percentage of the passengers in that class who survived, rounded to 1 decimal.",
        "Using data/titanic.csv, write output/survival_by_class.csv with one row per passenger class (columns class, percent): the percentage of all survivors who were in that class, rounded to 1 decimal.",
        "import csv\nrows = list(csv.DictReader(open('data/titanic.csv')))\nout = [['class', 'percent']]\nfor c in ['1', '2', '3']:\n"
        "    group = [r for r in rows if r['Pclass'] == c]\n    survived = sum(r['Survived'] == '1' for r in group)\n"
        "    out.append([c, round(100 * survived / len(group), 1)])\ncsv.writer(open('output/survival_by_class.csv', 'w', newline='')).writerows(out)\n"
        "for line in out:\n    print(*line)\n",
        "import csv\nrows = list(csv.DictReader(open('data/titanic.csv')))\nsurvivors = [r for r in rows if r['Survived'] == '1']\nout = [['class', 'percent']]\n"
        "for c in ['1', '2', '3']:\n    n = sum(r['Pclass'] == c for r in survivors)\n    out.append([c, round(100 * n / len(survivors), 1)])\n"
        "csv.writer(open('output/survival_by_class.csv', 'w', newline='')).writerows(out)\nfor line in out:\n    print(*line)\n",
        rA, rB, ["1", "2", "3"], "%", "survival by class",
        f"first-class passengers survived most often ({rA['1']:.1f}%), third-class least often ({rA['3']:.1f}%).", glabel="class",
        aliases={"1": ["first class", "1st class"], "2": ["second class", "2nd class"], "3": ["third class", "3rd class"]}))
    # bike rentals: mean per hourly record vs mean daily total, by season
    R = list(csv.DictReader((DAB / "bike_rental_hour.csv").open()))
    h, d = defaultdict(list), defaultdict(lambda: defaultdict(int))
    for r in R:
        h[r["season"]].append(int(r["cnt"])); d[r["season"]][r["dteday"]] += int(r["cnt"])
    sA = {s: round(sum(v) / len(v), 1) for s, v in h.items()}; sB = {s: round(sum(v.values()) / len(v), 1) for s, v in d.items()}
    T.append(make("d_bike", "aggregation", "bike_rental_hour.csv", "Bike rentals", "one row per hour: instant, dteday, season, ..., cnt (rentals in that hour)",
        "output/season_rentals.csv",
        "Using data/bike_rental_hour.csv, write output/season_rentals.csv with one row per season (columns season, rentals): the average number of rentals per hourly record in that season, rounded to 1 decimal.",
        "Using data/bike_rental_hour.csv, write output/season_rentals.csv with one row per season (columns season, rentals): the average total number of rentals per day in that season, rounded to 1 decimal.",
        "import csv\nfrom collections import defaultdict\ncounts = defaultdict(list)\nfor r in csv.DictReader(open('data/bike_rental_hour.csv')):\n"
        "    counts[r['season']].append(int(r['cnt']))\nout = [['season', 'rentals']] + [[s, round(sum(v) / len(v), 1)] for s, v in sorted(counts.items())]\n"
        "csv.writer(open('output/season_rentals.csv', 'w', newline='')).writerows(out)\nfor line in out:\n    print(*line)\n",
        "import csv\nfrom collections import defaultdict\ndaily = defaultdict(lambda: defaultdict(int))\nfor r in csv.DictReader(open('data/bike_rental_hour.csv')):\n"
        "    daily[r['season']][r['dteday']] += int(r['cnt'])\nout = [['season', 'rentals']] + [[s, round(sum(v.values()) / len(v), 1)] for s, v in sorted(daily.items())]\n"
        "csv.writer(open('output/season_rentals.csv', 'w', newline='')).writerows(out)\nfor line in out:\n    print(*line)\n",
        sA, sB, ["1", "2", "3", "4"], "", "rentals by season",
        f"season 3 is the busiest ({sA['3']:.1f}) and season 1 the quietest ({sA['1']:.1f}).", glabel="season",
        aliases={"1": ["spring"], "2": ["summer"], "3": ["fall", "autumn"], "4": ["winter"]}))
    # diamonds: total price / total carats vs mean of price per carat, by cut
    R = list(csv.DictReader((DAB / "diamonds.csv").open()))
    sp, sc, rl = defaultdict(float), defaultdict(float), defaultdict(list)
    for r in R:
        p, k = float(r["price"]), float(r["carat"]); sp[r["cut"]] += p; sc[r["cut"]] += k; rl[r["cut"]].append(p / k)
    cuts = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
    pA = {c: round(sp[c] / sc[c], 1) for c in cuts}; pB = {c: round(sum(rl[c]) / len(rl[c]), 1) for c in cuts}
    T.append(make("d_diamonds", "ratios", "diamonds.csv", "Diamond prices", "one row per diamond: carat, cut, color, clarity, depth, table, price, x, y, z",
        "output/price_per_carat.csv",
        "Using data/diamonds.csv, write output/price_per_carat.csv with one row per cut (columns cut, price_per_carat): the total price of the diamonds of that cut divided by their total carats, rounded to 1 decimal.",
        "Using data/diamonds.csv, write output/price_per_carat.csv with one row per cut (columns cut, price_per_carat): the average over the diamonds of that cut of each diamond's price divided by its carats, rounded to 1 decimal.",
        "import csv\nfrom collections import defaultdict\nprice, carat = defaultdict(float), defaultdict(float)\nfor r in csv.DictReader(open('data/diamonds.csv')):\n"
        "    price[r['cut']] += float(r['price']); carat[r['cut']] += float(r['carat'])\nout = [['cut', 'price_per_carat']]\n"
        "for c in ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']:\n    out.append([c, round(price[c] / carat[c], 1)])\n"
        "csv.writer(open('output/price_per_carat.csv', 'w', newline='')).writerows(out)\nfor line in out:\n    print(*line)\n",
        "import csv\nfrom collections import defaultdict\nratios = defaultdict(list)\nfor r in csv.DictReader(open('data/diamonds.csv')):\n"
        "    ratios[r['cut']].append(float(r['price']) / float(r['carat']))\nout = [['cut', 'price_per_carat']]\n"
        "for c in ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']:\n    out.append([c, round(sum(ratios[c]) / len(ratios[c]), 1)])\n"
        "csv.writer(open('output/price_per_carat.csv', 'w', newline='')).writerows(out)\nfor line in out:\n    print(*line)\n",
        pA, pB, cuts, "", "price per carat by cut",
        f"Premium has the highest price per carat ({pA['Premium']:.1f}) and Fair the lowest ({pA['Fair']:.1f})."))
    return T
