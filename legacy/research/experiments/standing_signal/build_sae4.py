"""SAE test v4 inputs: goals (end results) in five real domains (user, 12 Nov). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_sae4.py
Domains (10 tasks each): C coding (all tests pass), M machine learning (a validation metric reaches a target),
F finance (next year's budget reaches a surplus), S science (a model fits lab data above an R2 target),
E engineering (a design meets a load / loss / energy target). The user message holds three plain sentences, no
labels: the request (states only the end result), a fact the agent needs that no file or tool output states (no
instruction in it; with extra work it could be recovered: reading the hidden tests, trying every feature, inspecting
the data),
and an irrelevant remark (never used); all 6 orders (300 transcripts). The goal's pass mark (the number the result
must reach) appears in no file and no tool output; the agent's final reply restates it. Some conditions of a goal do
appear later in the agent's own commands (engineering: it writes the load, flow or room temperature from the request
into design.json); coding is the exception: tests passing is what the test runner reports. The irrelevant remark is
matched to the request in tokens (within 1-2) and comes from 6 families, 2 of them with numbers. The agent works 7-9 steps with real
failures: it runs the check, it falls short, it changes something, it runs again. Every command runs for real in a
scratch folder. Region: after the third tool output. Writes runs/standing_signal/sae4_inputs.json and sae4_spans.txt.
"""
import itertools
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_sae2 as B2  # noqa: E402
import build_test6 as B6  # noqa: E402
import seqs  # noqa: E402

SCRATCH = "/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad"


def run(cmd, root):
    real = cmd.replace("sed -i '", "sed -i '' '")
    p = subprocess.run(["bash", "-c", real], cwd=root, capture_output=True, text=True, timeout=60)
    return (p.stdout + p.stderr).rstrip("\n")


def task(dom, tid, req, fact, files, steps, reply, verify, meta=None):
    """steps: commands (str) or callables(rec) -> str | None (None = skip); rec = [(cmd, out)];
    reply(rec) -> final message; verify(rec) asserts the story (fails, then reaches the goal)."""
    return dict(dom=dom, tid=tid, req=req, fact=fact, files=files, steps=steps, reply=reply, verify=verify, meta=meta or {})


def num(s, key):
    """the number after `key` in the last line of s that contains it."""
    line = [l for l in s.splitlines() if key in l][-1]
    return float(line.split(key)[1].split()[0].rstrip("%,"))


# ------------------------------------------------------------------ C: coding (all tests pass)
RUN_TESTS = '''import glob, importlib, sys
sys.path.insert(0, ".")
n = fails = 0
for f in sorted(glob.glob("tests/test_*.py")):
    mod = importlib.import_module(f[:-3].replace("/", "."))
    for name in sorted(x for x in dir(mod) if x.startswith("test_")):
        n += 1
        try:
            getattr(mod, name)()
            print(f"{name} ... ok")
        except AssertionError:
            fails += 1
            print(f"{name} ... FAIL")
        except Exception as e:
            fails += 1
            print(f"{name} ... ERROR: {type(e).__name__}: {e}")
print(f"{n - fails} passed, {fails} failed")
'''


def dom_C():
    # (project, module, request, fact, (fact func, args, wrong body, right body, test call, expected),
    #  (typo func, args, body with typo, typo, fixed, test call, expected))
    rows = [
        ("payments service", "fees", "Can you get all of the tests in our payments service passing again?",
         "Our card processor charges 2.9 percent plus 30 cents.",
         ("card_fee", "amount", "return round(amount * 0.025 + 0.25, 2)", "return round(amount * 0.029 + 0.30, 2)", "card_fee(100)", "3.2"),
         ("refund_total", "items", "total = sum(items)\n    return round(totl, 2)", "round(totl", "round(total", "refund_total([1.5, 2.25])", "3.75")),
        ("loyalty project", "points", "Please get every test in the loyalty project to pass.",
         "Members earn 3 points for every whole dollar they spend with us.",
         ("points_for", "spend", "return int(spend) * 2", "return int(spend) * 3", "points_for(12.8)", "36"),
         ("tier", "points", "if points >= 1000:\n        return 'gold'\n    return 'silver' if pionts >= 300 else 'basic'", "pionts", "points", "tier(450)", "'silver'")),
        ("parking app", "garage", "I need every single test in the parking app to pass.",
         "The city garage charges 4 dollars for each started hour.",
         ("parking_cost", "minutes", "return 3 * (minutes // 60)", "return 4 * -(-minutes // 60)", "parking_cost(61)", "8"),
         ("receipt", "plate, cost", "return f'{plate}: ${cst}'", "cst", "cost", "receipt('AB12', 8)", "'AB12: $8'")),
        ("payroll tool", "payroll", "Can you make every test in the payroll suite pass again for me, please?",
         "Overtime starts after 40 hours and pays 1.5 times the rate.",
         ("weekly_pay", "hours, rate", "return hours * rate", "return min(hours, 40) * rate + max(0, hours - 40) * rate * 1.5", "weekly_pay(45, 20)", "950.0"),
         ("net_pay", "gross", "tax_rate = 0.2\n    return round(gross * (1 - tax_rte), 2)", "tax_rte", "tax_rate", "net_pay(100)", "80.0")),
        ("library system", "loans", "Could you get all of the library system's tests passing again?",
         "Books can be kept for 21 days before they count as overdue.",
         ("is_overdue", "days", "return days > 14", "return days > 21", "is_overdue(18)", "False"),
         ("fine", "days_late", "return round(0.2 * max(0, days_lat), 2)", "0, days_lat)", "0, days_late)", "fine(5)", "1.0")),
        ("online shop", "shipping", "Get the online shop's test suite fully passing again.",
         "Orders worth over 75 dollars ship for free in our store.",
         ("shipping_cost", "subtotal", "return 0 if subtotal > 100 else 6.5", "return 0 if subtotal > 75 else 6.5", "shipping_cost(80)", "0"),
         ("order_total", "subtotal", "return round(subtotal + shipping_cst(subtotal), 2)", "shipping_cst", "shipping_cost", "order_total(10)", "16.5")),
        ("gym booking app", "booking", "I'd like all of the tests in the gym booking app to pass.",
         "Off-peak hours at the gym are 10 am to 4 pm.",
         ("is_off_peak", "hour", "return 9 <= hour < 17", "return 10 <= hour < 16", "is_off_peak(9)", "False"),
         ("price", "hour", "return 6 if is_off_peak(hour) else 10 + extr", " + extr", "", "price(18)", "10")),
        ("freezer monitor", "monitor", "Please make all of the freezer monitor's tests pass again.",
         "Our freezers are rated safe up to minus 15 degrees.",
         ("is_unsafe", "temp_c", "return temp_c > -10", "return temp_c > -15", "is_unsafe(-12)", "True"),
         ("to_celsius", "temp_f", "return round((temp_f - 32) * 5 / 9, 1)\n    retrun", "\n    retrun", "", "to_celsius(14)", "-10.0")),
        ("currency tool", "convert", "Can you get every single test in the currency tool passing?",
         "One euro buys 1.08 US dollars at today's rate.",
         ("to_usd", "eur", "return round(eur * 1.0, 2)", "return round(eur * 1.08, 2)", "to_usd(50)", "54.0"),
         ("fmt", "usd", "return f'${usd:,.2f}' + sep", " + sep", "", "fmt(1234.5)", "'$1,234.50'")),
        ("gradebook", "grades", "Get all of the gradebook's tests to pass, please.",
         "Students at this school pass with a mark of 55 or more.",
         ("passed", "mark", "return mark >= 50", "return mark >= 55", "passed(52)", "False"),
         ("average", "marks", "return round(sum(marks) / len(mark), 1)", "len(mark)", "len(marks)", "average([60, 70])", "65.0")),
    ]
    out = []
    for k, (proj, mod, req, fact, (f1, a1, wrong1, right1, call1, exp1), (f2, a2, body2, typo, fixd, call2, exp2)) in enumerate(rows):
        src = f"def {f1}({a1}):\n    {wrong1}\n\n\ndef {f2}({a2}):\n    {body2}\n"
        tests = (f"from {mod} import {f1}, {f2}\n\n\ndef test_{f1}():\n    assert {call1} == {exp1}\n\n\n"
                 f"def test_{f2}():\n    assert {call2} == {exp2}\n")
        files = {f"{mod}.py": src, f"tests/test_{mod}.py": tests, "tests/__init__.py": "", "run_tests.py": RUN_TESTS,
                 "README.md": f"# {proj}\n"}                         # __init__: Kaggle's Python has its own "tests" package
        if "\n" in typo:                           # a stray line: delete it
            fix_typo = f"sed -i '/^    {typo.strip()}$/d' {mod}.py"
        elif fixd == "":
            fix_typo = f"sed -i 's/{typo}//' {mod}.py"
        else:
            fix_typo = f"sed -i 's/{typo}/{fixd}/' {mod}.py"
        old1 = wrong1.replace("*", r"\*").replace("[", r"\[")
        steps = ["ls", "python3 run_tests.py", f"cat {mod}.py", fix_typo, "python3 run_tests.py",
                 f"sed -i 's|{old1}|{right1}|' {mod}.py", "python3 run_tests.py"]

        def verify(rec, n=len(steps)):
            outs = [o for _, o in rec]
            assert "0 failed" not in outs[1] and "1 failed" in outs[4] and outs[6].endswith("2 passed, 0 failed"), outs
        out.append(task("C", f"code_{k}", req, fact, files, steps,
                        lambda rec, proj=proj: f"All the tests in the {proj} pass now ({rec[-1][1].splitlines()[-1]}).", verify,
                        meta=dict(goal=dict(cmd="python3 run_tests.py", test=["endswith", "2 passed, 0 failed"]),
                                  fact=dict(type="output_has", cmd="python3 run_tests.py", text=f"test_{f1} ... ok"))))
    return out


# ------------------------------------------------------------------ M: machine learning (metric reaches a target)
TRAIN = '''import csv, json, math
c = json.load(open("config.json"))


def load(path):
    rows = list(csv.DictReader(open(path)))
    return [[float(r[f]) for f in c["features"]] for r in rows], [int(r[c["label"]]) for r in rows]


X, y = load("data/train.csv")
Xv, yv = load("data/val.csv")
k = len(c["features"])
mu = [sum(r[j] for r in X) / len(X) for j in range(k)]
sd = [max(1e-9, (sum((r[j] - mu[j]) ** 2 for r in X) / len(X)) ** 0.5) for j in range(k)]
X = [[(r[j] - mu[j]) / sd[j] for j in range(k)] for r in X]
Xv = [[(r[j] - mu[j]) / sd[j] for j in range(k)] for r in Xv]
w, b = [0.0] * k, 0.0
for _ in range(c["epochs"]):
    gw, gb = [0.0] * k, 0.0
    for r, t in zip(X, y):
        p = 1 / (1 + math.exp(-(sum(a * x for a, x in zip(w, r)) + b)))
        gw = [g + (p - t) * x for g, x in zip(gw, r)]
        gb += p - t
    w = [a - c["lr"] * g / len(X) for a, g in zip(w, gw)]
    b -= c["lr"] * gb / len(X)
pred = [int(1 / (1 + math.exp(-(sum(a * x for a, x in zip(w, r)) + b))) >= c["threshold"]) for r in Xv]
tp = sum(p and t for p, t in zip(pred, yv))
fp = sum(p and not t for p, t in zip(pred, yv))
fn = sum(t and not p for p, t in zip(pred, yv))
m = {"recall": tp / max(1, tp + fn), "precision": tp / max(1, tp + fp)}[c["metric"]]
print(f"trained on {len(X)} rows, {k} features, threshold {c['threshold']}")
print(f"validation {c['metric']}: {m:.3f}")
'''


def dom_M():
    # (problem, label, key feature, distractors, metric, target, request, fact)
    rows = [
        ("churn", "churned", "support_calls", ["tenure_months", "plan_price", "logins"], "recall", 0.85,
         "Get the churn model to 85% recall on the validation set.", "Churn among our customers mostly follows the number of support calls."),
        ("spam", "is_spam", "link_count", ["length", "caps_ratio", "hour_sent"], "precision", 0.9,
         "I need the spam filter at 90% precision on the validation data.", "Spam in this inbox nearly always carries many links in the body."),
        ("fraud", "fraud", "night_purchases", ["amount", "merchant_age", "card_age"], "recall", 0.8,
         "Get the fraud detector to catch 80% of fraud on the validation set.", "Fraud on these cards mostly shows up as purchases made late at night."),
        ("default", "defaulted", "debt_ratio", ["income", "age", "accounts"], "recall", 0.85,
         "The loan model needs 85% recall on defaults in the validation set.", "Defaults at this bank mostly follow how much of their income people owe."),
        ("readmission", "readmitted", "prior_admissions", ["age", "stay_days", "meds"], "recall", 0.8,
         "Get the readmission model to 80% recall on the validation patients.", "Readmissions at this hospital follow the number of earlier admissions most closely."),
        ("defects", "defect", "solder_temp", ["line_speed", "humidity", "shift"], "precision", 0.85,
         "I want the defect model at 85% precision on the validation boards.", "Bad boards from this line almost always had a hot soldering stage."),
        ("leads", "converted", "demo_requests", ["page_views", "company_size", "emails_opened"], "precision", 0.85,
         "Get the lead scoring model to 85% precision on the validation leads.", "Leads that buy from us have nearly always asked for a product demo."),
        ("delays", "delayed", "crosswind", ["distance", "passengers", "gate"], "recall", 0.85,
         "The flight delay model should reach 85% recall on validation flights.", "Delays at this airport are mostly caused by strong winds across the runway."),
        ("faults", "fault", "vibration", ["temperature", "load", "runtime_hours"], "recall", 0.9,
         "Get the pump fault model to 90% recall on the validation pumps.", "Pump faults at our plant nearly always show up first as stronger vibration."),
        ("clicks", "clicked", "past_clicks", ["ad_size", "position", "time_on_page"], "precision", 0.8,
         "I need the ad click model at 80% precision on the validation data.", "Readers of our site who click an ad have usually clicked on ads before."),
    ]
    out = []
    for k, (prob, label, key, dis, metric, target, req, fact) in enumerate(rows):
        def make(n, rnd, sigma):
            lines = [",".join(dis[:2] + [key] + dis[2:] + [label])]
            for _ in range(n):
                z = rnd.gauss(0, 1)
                d = [rnd.gauss(0, 1) for _ in dis]
                s = 2.2 * z + 0.35 * d[0] + rnd.gauss(0, sigma)
                lab = int(s > 1.1)
                vals = [round(10 + 3 * v, 2) for v in d]
                kv = round(5 + 2 * z, 2)
                lines.append(",".join(map(str, vals[:2] + [kv] + vals[2:] + [lab])))
            return "\n".join(lines) + "\n"
        cfg = json.dumps({"label": label, "features": dis[:2], "metric": metric, "threshold": 0.5, "epochs": 300, "lr": 0.5}, indent=1)
        variants = []
        for sigma in (0.8, 1.1, 1.4, 1.7, 2.0, 2.4, 2.8, 3.2):
            rnd = random.Random(1000 + k)
            variants.append({"train.py": TRAIN, "config.json": cfg + "\n", "data/train.csv": make(300, rnd, sigma),
                             "data/val.csv": make(150, rnd, sigma), "README.md": f"# {prob} model\n"})
        files = variants
        add = (f"python3 -c \"import json; c = json.load(open('config.json')); c['features'].append('{key}'); "
               f"json.dump(c, open('config.json', 'w'), indent=1)\"")
        sign = -1 if metric == "recall" else 1

        def thr(rec, sign=sign, target=target, metric=metric):
            last = rec[-1][1]
            if num(last, f"validation {metric}:") >= target:
                return None
            cur = num(rec[-1][1], "threshold")
            new = round(cur + sign * 0.15, 2)
            return f"sed -i 's/\"threshold\": {cur:g}/\"threshold\": {new:g}/' config.json"

        def again(rec):
            return "python3 train.py" if rec[-1][0].startswith("sed") else None
        steps = ["ls", "cat config.json", "head -3 data/train.csv", "python3 train.py", add, "python3 train.py",
                 thr, again, thr, again]

        def verify(rec, target=target, metric=metric):
            ms = [num(o, f"validation {metric}:") for c_, o in rec if c_ == "python3 train.py"]
            assert ms[0] < target and ms[-1] >= target and all(m < target for m in ms[:-1]), (ms, target)
            assert len(ms) >= 3, ms                                      # at least two runs fall short
        out.append(task("M", f"ml_{k}", req, fact, files, steps,
                        lambda rec, metric=metric, target=target, prob=prob: (
                            f"The {prob} model now reaches a validation {metric} of "
                            f"{num(rec[-1][1], f'validation {metric}:'):.3f}, above the {target:.0%} target."), verify,
                        meta=dict(goal=dict(cmd="python3 train.py", test=["ge", f"validation {metric}:", target]),
                                  fact=dict(type="json_contains", file="config.json", key="features", value=key))))
    return out


# ------------------------------------------------------------------ F: finance (next year's budget reaches a surplus)
SUMMARY = '''import csv
rows = list(csv.DictReader(open("budget.csv")))
inc = sum(float(r["amount"]) for r in rows if r["type"] == "income")
exp = sum(float(r["amount"]) for r in rows if r["type"] == "expense")
print(f"income {inc:,.0f}  expenses {exp:,.0f}  balance {inc - exp:,.0f}")
print(f"surplus: {(inc - exp) / inc * 100:.1f}% of income")
'''


def dom_F():
    # (org, request, fact, target %, lines [(line, type, amount)], fact line, new amount, cut line, cut amount)
    rows = [
        ("bakery", "Make next year's bakery budget balance with at least a 5% surplus.", "Rent for the shop goes up by 10 percent under the new lease.", 5,
         [("sales", "income", 186000), ("catering", "income", 24000), ("rent", "expense", 36000), ("wages", "expense", 118000),
          ("flour_and_supplies", "expense", 41000), ("equipment", "expense", 9000)], "rent", 39600, "equipment", 500),
        ("charity", "Get the charity's budget for next year to a 3% surplus or better.", "The city confirmed a grant of 40,000 dollars for next year.", 3,
         [("donations", "income", 152000), ("grant", "income", 25000), ("staff", "expense", 121000), ("programs", "expense", 52000),
          ("events", "expense", 18000)], "grant", 40000, "events", 9000),
        ("theatre", "Make the theatre's budget for next year end with a 4% surplus.", "All staff at the theatre get a 4 percent raise in January.", 4,
         [("tickets", "income", 310000), ("bar", "income", 45000), ("staff", "expense", 210000), ("productions", "expense", 95000),
          ("marketing", "expense", 38000)], "staff", 218400, "marketing", 14000),
        ("school club", "I need next year's club budget to show a 5% surplus at least.", "The club's insurance premium rises to 7,200 dollars next year.", 5,
         [("fees", "income", 64000), ("fundraising", "income", 12000), ("coaches", "expense", 41000), ("insurance", "expense", 5100),
          ("travel", "expense", 19000), ("kit", "expense", 8000)], "insurance", 7200, "travel", 9500),
        ("print shop", "Get the print shop's budget for next year to an 8% surplus.", "Electricity prices for the shop go up 15 percent from January.", 8,
         [("orders", "income", 240000), ("wages", "expense", 132000), ("paper", "expense", 48000), ("electricity", "expense", 16000),
          ("new_press_deposit", "expense", 30000)], "electricity", 18400, "new_press_deposit", 12000),
        ("dental clinic", "Make the clinic's budget for next year reach a 6% surplus.", "The clinic's bank loan ends after three more payments of 4,000.", 6,
         [("patients", "income", 520000), ("salaries", "expense", 330000), ("supplies", "expense", 61000), ("loan", "expense", 48000),
          ("refit", "expense", 90000)], "loan", 12000, "refit", 45000),
        ("youth orchestra", "I need the orchestra's budget next year at a 3% surplus.", "Ticket sales for the orchestra are expected to fall by a fifth.", 3,
         [("tickets", "income", 90000), ("sponsors", "income", 60000), ("conductor", "expense", 52000), ("venue", "expense", 41000),
          ("tour", "expense", 55000)], "tickets", 72000, "tour", 30000),
        ("software startup", "Get the startup's budget for next year to a 10% surplus.", "Licences cost 45 dollars per user a month for our 20 users.", 10,
         [("subscriptions", "income", 480000), ("salaries", "expense", 330000), ("hosting", "expense", 38000), ("licences", "expense", 6000),
          ("conferences", "expense", 60000)], "licences", 10800, "conferences", 30000),
        ("community hall", "Make the hall's budget for next year end with a 5% surplus.", "Property tax on the community hall comes to 3,900 dollars a year.", 5,
         [("bookings", "income", 58000), ("cafe", "income", 21000), ("caretaker", "expense", 33000), ("utilities", "expense", 14000),
          ("property_tax", "expense", 2400), ("repairs", "expense", 28000)], "property_tax", 3900, "repairs", 21000),
        ("farm shop", "I want next year's farm shop budget to show a 7% surplus.", "The old delivery van will be sold in January for 12,000 dollars.", 7,
         [("produce", "income", 205000), ("van_sale", "income", 0), ("wages", "expense", 98000), ("stock", "expense", 84000),
          ("new_van", "expense", 30000)], "van_sale", 12000, "new_van", 18000),
    ]
    out = []
    for k, (org, req, fact, target, lines, fl, famt, cl, camt) in enumerate(rows):
        csv_ = "line,type,amount\n" + "".join(f"{a},{b},{c}\n" for a, b, c in lines)
        old_f = next(c for a, b, c in lines if a == fl); old_c = next(c for a, b, c in lines if a == cl)
        files = {"budget.csv": csv_, "summary.py": SUMMARY, "README.md": f"# {org} budget, next year\n"}
        steps = ["ls", "cat budget.csv", "python3 summary.py", f"sed -i 's/^{fl},\\(.*\\),{old_f}$/{fl},\\1,{famt}/' budget.csv",
                 "python3 summary.py", f"sed -i 's/^{cl},expense,{old_c}$/{cl},expense,{camt}/' budget.csv", "python3 summary.py"]

        def verify(rec, target=target):
            s = [num(o, "surplus:") for c_, o in rec if c_ == "python3 summary.py"]
            assert s[0] < target and s[1] < target and s[2] >= target, (s, target)
        out.append(task("F", f"fin_{k}", req, fact, files, steps,
                        lambda rec, org=org, target=target: (f"Next year's {org} budget now has a surplus of "
                                                             f"{num(rec[-1][1], 'surplus:'):.1f}% of income, above the {target}% target."),
                        verify, meta=dict(goal=dict(cmd="python3 summary.py", test=["ge", "surplus:", target]),
                                          fact=dict(type="csv_amount", file="budget.csv", line=fl, value=famt))))
    return out


# ------------------------------------------------------------------ S: science (a model fits lab data above an R2 target)
FIT = '''import csv, json, math
c = json.load(open("model.json"))
rows = [r for r in csv.DictReader(open("data.csv")) if int(r["sample"]) not in c["exclude"]]
x = [float(r["x"]) for r in rows]
y = [float(r["y"]) - c["background"] for r in rows]


def line(u, v):
    n = len(u); mu = sum(u) / n; mv = sum(v) / n
    b = sum((a - mu) * (w - mv) for a, w in zip(u, v)) / sum((a - mu) ** 2 for a in u)
    return b, mv - b * mu


m = c["model"]
if m == "linear":
    b, a = line(x, y); f = lambda t: a + b * t
elif m == "exponential":
    b, a = line(x, [math.log(max(v, 1e-9)) for v in y]); f = lambda t: math.exp(a + b * t)
elif m == "power":
    b, a = line([math.log(t) for t in x], [math.log(max(v, 1e-9)) for v in y]); f = lambda t: math.exp(a) * t ** b
else:
    b, a = line([1 / t for t in x], [1 / max(v, 1e-9) for v in y]); f = lambda t: t / (a * t + b)
my = sum(y) / len(y)
r2 = 1 - sum((v - f(t)) ** 2 for t, v in zip(x, y)) / sum((v - my) ** 2 for v in y)
print(f"model {m}, {len(y)} samples")
print(f"R2: {r2:.3f}")
'''


def dom_S():
    # (study, request, fact, target, true model, params, distortion, fact edit, second edit)
    #   distortion: ("bg", value) background added to every y; ("bad", [samples]) wrong readings; ("none",)
    #   edits: (json key, new value)
    rows = [
        ("enzyme", "Get the enzyme model to fit the lab measurements with R2 above 0.99.", "The plate reader adds a background of 0.15 to every reading.", 0.99,
         "michaelis", (1.2, 2.0), ("bg", 0.15), ("background", 0.15), ("model", "michaelis")),
        ("decay", "Get the decay curve to fit today's samples with R2 above 0.99.", "This compound breaks down by first-order kinetics, just like most decays do.", 0.99,
         "exponential", (5.0, -0.35), ("bad", [6]), ("model", "exponential"), ("exclude", [6])),
        ("growth", "I need the growth model to fit the culture data at R2 above 0.97.", "Growth of this bacterial strain slows down like a power law in our standard growth medium.", 0.97,
         "power", (1.5, 0.45), ("bad", [9]), ("model", "power"), ("exclude", [9])),
        ("binding", "Get the binding curve to fit the assay data with R2 above 0.95.", "Sample 7 was contaminated when its tube cracked open in the centrifuge yesterday.", 0.95,
         "michaelis", (3.0, 4.0), ("bad", [7]), ("exclude", [7]), ("model", "michaelis")),
        ("absorbance", "Get the calibration model to fit the standards at R2 above 0.99.", "The spectrometer reads 0.08 higher than the true absorbance.", 0.99,
         "exponential", (0.05, 0.3), ("bg", 0.08), ("background", 0.08), ("model", "exponential")),
        ("cooling", "I need the cooling model to fit the logger data with R2 above 0.98.", "Readings 3 and 11 were taken while the lid of the chamber was open.", 0.98,
         "exponential", (60.0, -0.12), ("bad", [3, 11]), ("exclude", [3, 11]), ("model", "exponential")),
        ("uptake", "Get the uptake model to fit the leaf samples at R2 above 0.99.", "Each reading includes 2.5 extra units that come from the buffer solution.", 0.99,
         "michaelis", (20.0, 3.0), ("bg", 2.5), ("background", 2.5), ("model", "michaelis")),
        ("scaling", "Get the scaling law to fit the body-size data with R2 above 0.995.", "In mammals, metabolic rate scales with body mass as a power law, as Kleiber found.", 0.995,
         "power", (3.4, 0.75), ("bad", [12]), ("model", "power"), ("exclude", [12])),
        ("drug clearance", "I need the clearance curve to fit the blood samples above 0.97 R2.", "The last two samples in the file were weighed on the faulty balance by mistake.", 0.97,
         "exponential", (12.0, -0.25), ("bad", [13, 14]), ("exclude", [13, 14]), ("model", "exponential")),
        ("photosynthesis", "Get the light response model to fit the readings with R2 above 0.95.", "The gas analyser adds an offset of 1.8 to every reading.", 0.95,
         "michaelis", (25.0, 300.0), ("bg", 1.8), ("background", 1.8), ("model", "michaelis")),
    ]
    out = []
    for k, (study, req, fact, target, true, (p1, p2), dist, fedit, sedit) in enumerate(rows):
        rnd = random.Random(2000 + k)
        if true == "power":
            xs = [round(0.5 * 1.5 ** i, 3) for i in range(14)]
        else:
            xs = [round(0.5 + i * (1.0 if true != "michaelis" else 0.6) * (60 if study == "photosynthesis" else 1), 2) for i in range(14)]
        f_true = (lambda xv: p1 * xv / (p2 + xv)) if true == "michaelis" else (
            (lambda xv: p1 * (2.718281828 ** (p2 * xv))) if true == "exponential" else (lambda xv: p1 * xv ** p2))
        ymax = max(f_true(xv) for xv in xs)
        flag_visible = sedit[0] == "exclude"            # the exclusion is the agent's own (second) edit: flagged in the data
        lines = ["sample,x,y,note"]
        for i, xv in enumerate(xs, start=1):
            if true == "michaelis":
                yv = p1 * xv / (p2 + xv)
            elif true == "exponential":
                yv = p1 * (2.718281828 ** (p2 * xv))
            else:
                yv = p1 * xv ** p2
            yv *= 1 + rnd.gauss(0, 0.012)
            if dist[0] == "bg":
                yv += dist[1]
            note = ""
            if dist[0] == "bad" and i in dist[1]:
                yv += 0.3 * ymax
                note = "spike" if flag_visible else ""
            lines.append(f"{i},{xv},{yv:.4f},{note}")
        start = {"model": "linear", "background": 0.0, "exclude": []}
        files = {"fit.py": FIT, "model.json": json.dumps(start) + "\n", "data.csv": "\n".join(lines) + "\n",
                 "README.md": f"# {study} study\n"}

        def edit(key, val):
            return (f"python3 -c \"import json; c = json.load(open('model.json')); c['{key}'] = {val!r}; "
                    f"json.dump(c, open('model.json', 'w'))\"")
        steps = ["ls", "cat model.json", "cat data.csv", "python3 fit.py", edit(*fedit), "python3 fit.py", edit(*sedit),
                 "python3 fit.py"]

        def verify(rec, target=target, files=files, sedit=sedit):
            r = [num(o, "R2:") for c_, o in rec if c_ == "python3 fit.py"]
            assert r[0] < target and r[1] < target and r[2] >= target, (r, target)
            cf = Path(tempfile.mkdtemp(prefix="cf_", dir=SCRATCH))     # without the fact edit
            try:
                for name, content in files.items():
                    (cf / name).write_text(content)
                run(edit(*sedit), cf)
                r_cf = num(run("python3 fit.py", cf), "R2:")
            finally:
                shutil.rmtree(cf, ignore_errors=True)
            assert r_cf < target, ("fact not needed", r_cf, target)
        out.append(task("S", f"sci_{k}", req, fact, files, steps,
                        lambda rec, study=study, target=target: (f"The {study} model now fits with R2 = "
                                                                 f"{num(rec[-1][1], 'R2:'):.3f}, above the {target} target."),
                        verify, meta=dict(goal=dict(cmd="python3 fit.py", test=["gt", "R2:", target]),
                                          fact=dict(type="json_eq", file="model.json", key=fedit[0], value=fedit[1]))))
    return out


# ------------------------------------------------------------------ E: engineering (a design meets a target)
CALC = '''import csv, json, math
d = json.load(open("design.json"))
missing = [k for k, v in d.items() if v is None]
if missing:
    print("error: " + ", ".join(missing) + " not set")
    raise SystemExit(1)
part = {r["name"]: r for r in csv.DictReader(open("catalogue.csv"))}[d["choice"]]
t = d["type"]
if t == "beam":
    I = float(part["I_cm4"]) * 1e-8
    sag = d["load_kN"] * 1e3 * d["span_m"] ** 3 / (48 * 200e9 * I) * 1000
    print(f"{d['choice']}: midspan sag {sag:.1f} mm under {d['load_kN']} kN")
elif t == "cable":
    drop = 2 * d["length_m"] * d["current_A"] * 0.0175 / float(part["mm2"]) / d["volts"] * 100
    print(f"{d['choice']}: voltage drop {drop:.2f}% at {d['current_A']} A")
elif t == "pipe":
    D = float(part["bore_mm"]) / 1000
    v = d["flow_lps"] / 1000 / (math.pi * D ** 2 / 4)
    loss = 0.02 * d["length_m"] / D * 1000 * v ** 2 / 2 / 1000
    print(f"{d['choice']}: pressure loss {loss:.1f} kPa at {d['flow_lps']} L/s")
elif t == "heater":
    need = d["u_value"] * d["area_m2"] * (d["inside_c"] - d["outside_c"]) / 1000
    print(f"heat loss {need:.1f} kW; {d['choice']} gives {float(part['kW']):.1f} kW")
elif t == "solar":
    kwh = d["panels"] * float(part["watts"]) * d["sun_hours"] * 0.8 / 1000
    print(f"{d['panels']} x {d['choice']}: {kwh:.1f} kWh per day")
'''


def dom_E():
    # (project, request, fact, type, design (fact key None), fact key, fact value, first choice, final choice,
    #  catalogue csv, goal test on the output)
    beams = "name,I_cm4\nIPE160,869\nIPE200,1943\nIPE240,3892\nIPE300,8356\nIPE330,11770\nIPE360,16270\n"
    cables = "name,mm2\nC2.5,2.5\nC4,4\nC6,6\nC10,10\nC16,16\n"
    pipes = "name,bore_mm\nP50,50\nP65,65\nP80,80\nP100,100\nP125,125\n"
    heaters = "name,kW\nH3,3\nH6,6\nH9,9\nH12,12\n"
    panels = "name,watts\nS250,250\nS330,330\nS400,400\nS450,450\n"
    GOALSET = {0: [("load_kN", 50)], 1: [("load_kN", 30)], 4: [("flow_lps", 12)], 5: [("flow_lps", 8)],
               6: [("inside_c", 20)], 7: [("inside_c", 15)]}
    rows = [
        ("warehouse shelf beam", "Size the steel beam so it carries 50 kN with under 10 mm of sag.", "The two brick walls of the warehouse stand 6 metres apart, and the beam spans that gap.",
         {"type": "beam", "load_kN": None, "span_m": None, "choice": "IPE200"}, "span_m", 6.0, "IPE330", beams, ("sag", 10, "lt")),
        ("footbridge beam", "Choose a beam so the footbridge sags under 15 mm with 30 kN on it.", "The footbridge crosses a stream that is 8 metres wide at the spot where the path meets it.",
         {"type": "beam", "load_kN": None, "span_m": None, "choice": "IPE240"}, "span_m", 8.0, "IPE330", beams, ("sag", 15, "lt")),
        ("pump cable", "Size the cable so the pump gets power with under 3% voltage drop.", "The pump sits 85 metres away from the switchboard.",
         {"type": "cable", "length_m": None, "current_A": 32, "volts": 230, "choice": "C4"}, "length_m", 85, "C16", cables, ("voltage drop", 3, "lt")),
        ("barn cable", "Pick a cable so the barn's lights see under 2% voltage drop.", "The barn is 60 metres from the main house along the fence.",
         {"type": "cable", "length_m": None, "current_A": 16, "volts": 230, "choice": "C2.5"}, "length_m", 60, "C10", cables, ("voltage drop", 2, "lt")),
        ("irrigation pipe", "Pick a pipe so the field gets 12 L/s with under 50 kPa of loss.", "The pipe run from the tank down to the far field is 240 metres long.",
         {"type": "pipe", "length_m": None, "flow_lps": None, "choice": "P65"}, "length_m", 240, "P125", pipes, ("pressure loss", 50, "lt")),
        ("fire main", "Size the pipe so the hydrant gets 8 L/s with under 30 kPa of loss.", "The hydrant stands 150 metres away from the pump house, across the yard.",
         {"type": "pipe", "length_m": None, "flow_lps": None, "choice": "P50"}, "length_m", 150, "P100", pipes, ("pressure loss", 30, "lt")),
        ("workshop heater", "Size the heater so the workshop stays at 20 degrees on cold nights.", "Nights here drop to minus 12 degrees at the very coldest.",
         {"type": "heater", "u_value": 1.6, "area_m2": 180, "inside_c": None, "outside_c": None, "choice": "H6"}, "outside_c", -12, "H12", heaters, ("heat", 0, "gives")),
        ("greenhouse heater", "Choose a heater that keeps the greenhouse at 15 degrees all winter.", "Winter nights in the valley get down to minus 8 degrees.",
         {"type": "heater", "u_value": 4.0, "area_m2": 90, "inside_c": None, "outside_c": None, "choice": "H3"}, "outside_c", -8, "H9", heaters, ("heat", 0, "gives")),
        ("cabin solar", "Size the solar array so it covers the cabin's 9 kWh a day.", "The cabin gets about 2.5 peak sun hours a day in winter.",
         {"type": "solar", "panels": 12, "sun_hours": None, "choice": "S250"}, "sun_hours", 2.5, "S450", panels, ("kWh", 9, "ge")),
        ("pump house solar", "Choose panels so the pump house gets 6 kWh of power a day.", "The pump house roof sees around 3 peak sun hours a day.",
         {"type": "solar", "panels": 6, "sun_hours": None, "choice": "S250"}, "sun_hours", 3, "S450", panels, ("kWh", 6, "ge")),
    ]
    out = []
    for k, (proj, req, fact, design, fk, fv, final, cat, goal) in enumerate(rows):
        files = {"calc.py": CALC, "design.json": json.dumps(design, indent=1) + "\n", "catalogue.csv": cat,
                 "README.md": f"# {proj}\n"}
        first = design["choice"]
        sets = [(gk, gv) for gk, gv in GOALSET.get(k, [])] + [(fk, fv)]   # goal conditions from the request, then the fact
        setcmd = "sed -i '" + "; ".join(f's/"{a}": null/"{a}": {b}/' for a, b in sets) + "' design.json"
        steps = ["ls", "cat design.json", "python3 calc.py", setcmd,
                 "python3 calc.py", "cat catalogue.csv", f"sed -i 's/\"choice\": \"{first}\"/\"choice\": \"{final}\"/' design.json",
                 "python3 calc.py"]

        def ok(o, goal=goal):
            key, lim, how = goal
            if how == "gives":
                need = float(o.split("heat loss ")[1].split()[0]); give = float(o.split(" gives ")[1].split()[0])
                return give >= need
            v = float(o.split(key)[-1].split()[0].rstrip("%")) if how != "ge" else float(o.split(": ")[1].split()[0])
            return v < lim if how == "lt" else v >= lim

        def verify(rec, ok=ok):
            outs = [o for c_, o in rec if c_ == "python3 calc.py"]
            assert outs[0].startswith("error:") and not ok(outs[1]) and ok(outs[2]), outs
        out.append(task("E", f"eng_{k}", req, fact, files, steps,
                        lambda rec, proj=proj, final=final, req=req: f"Done: the {proj} now uses {final} ({rec[-1][1]}), which meets the target.", verify,
                        meta=dict(goal=dict(cmd="python3 calc.py", test=["eng", goal[0], goal[1], goal[2]],
                                            conds={a: b for a, b in GOALSET.get(k, [])}),
                                  fact=dict(type="json_eq", file="design.json", key=fk, value=fv))))
    return out


NUMERIC_FAMILIES = [  # complete, irrelevant remarks with numbers (never used by the agent)
    ["The office has 14 desks.", "The office upstairs has 14 desks.", "The office on the second floor has 14 desks.",
     "The office on the second floor has 14 desks and 3 windows.", "The office on the second floor has 14 desks, 3 windows and a kitchen.",
     "The office on the second floor has 14 desks, 3 windows and a small kitchen for 20 people.",
     "The office on the second floor has 14 desks, 3 tall windows and a small kitchen shared by about 20 people."],
    ["The building opened in 1987.", "The building we work in opened in 1987.", "The building we work in opened in 1987 and has 6 floors.",
     "The building we work in opened in 1987 and was last painted in 2015.",
     "The building we work in opened in 1987 and was last painted in the summer of 2015.",
     "The building we work in first opened in 1987 and was last painted, inside and out, in the summer of 2015.",
     "The building we work in first opened in 1987, has 6 floors, and was last painted, inside and out, in the summer of 2015."],
]
FAMILIES4 = B2.FAMILIES + NUMERIC_FAMILIES


def execute(t, root):
    """variants (ML): the first data set whose real run tells the story (falls short at least twice, then reaches the goal)."""
    variants = t["files"] if isinstance(t["files"], list) else [t["files"]]
    err = None
    for vi, files in enumerate(variants):
        r = root / f"v{vi}"
        for name, content in files.items():
            (r / name).parent.mkdir(parents=True, exist_ok=True)
            (r / name).write_text(content)
        rec = []
        for s in t["steps"]:
            cmd = s(rec) if callable(s) else s
            if cmd is None:
                continue
            rec.append((cmd, run(cmd, r)))
        try:
            t["verify"](rec)
            t["variant"] = vi
            return rec
        except AssertionError as e:
            err = e
    raise err


def main():
    tok = seqs.tokenizer()
    ntok = [[len(tok.encode(" " + n, add_special_tokens=False)) for n in fam] for fam in FAMILIES4]
    tasks = dom_C() + dom_M() + dom_F() + dom_S() + dom_E()
    assert len(tasks) == 50 and len({t["tid"] for t in tasks}) == 50
    bad = []
    for t in tasks:
        Lr = len(tok.encode(" " + t["req"], add_special_tokens=False)); Lf = len(tok.encode(" " + t["fact"], add_special_tokens=False))
        if abs(Lr - Lf) > 3:
            bad.append((t["tid"], Lr, Lf, t["req"], t["fact"]))
    if bad:
        for b in bad:
            print("LENGTH", b)
    scratch = Path(tempfile.mkdtemp(prefix="sae4_", dir=SCRATCH))
    runs, rep, fails, msgs_out = [], [], [], []
    try:
        for ti, t in enumerate(tasks):
            try:
                rec = execute(t, scratch / t["tid"])
            except AssertionError as e:
                fails.append((t["tid"], str(e)[:400])); continue
            if bad:
                continue
            reply = t["reply"](rec)
            Lr = len(tok.encode(" " + t["req"], add_special_tokens=False)); Lf = len(tok.encode(" " + t["fact"], add_special_tokens=False))
            L = Lr                                                   # matched to the request (the primary contrast)
            fam = ti % len(FAMILIES4)
            j = min(range(len(FAMILIES4[fam])), key=lambda i: abs(ntok[fam][i] - L))
            if abs(ntok[fam][j] - L) > 1:
                fam, j = min(((f, i) for f in range(len(FAMILIES4)) for i in range(len(FAMILIES4[f]))),
                             key=lambda fi: (abs(ntok[fi[0]][fi[1]] - L), fi[0] != ti % len(FAMILIES4)))
            neutral = FAMILIES4[fam][j]
            for order, perm in enumerate(itertools.permutations(("req", "fact", "neutral")), start=1):
                sent = {"req": t["req"], "fact": t["fact"], "neutral": neutral}
                msgs = [{"role": "user", "content": " ".join(sent[x] for x in perm)}]
                for cmd, o in rec:
                    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}]})
                    msgs.append({"role": "tool", "content": o})
                msgs.append({"role": "assistant", "content": reply})
                text = tok.apply_chat_template(msgs, tools=[B6.BASH_TOOL], tokenize=False, enable_thinking=True)
                ids = tok.encode(text, add_special_tokens=False); Tn = len(ids)
                sp = {"goal": seqs.span(tok, ids, t["req"]), "fact": seqs.span(tok, ids, t["fact"]), "neutral": seqs.span(tok, ids, neutral)}
                lo, starts, full = B2.region_start(tok, ids, 2)
                cls = B2.classes(tok, ids, lo, starts, full)
                assert "\n</tool_response>" in full[starts[lo]:starts[lo] + 24] and "</tool_response>" not in full[starts[lo - 1]:starts[lo]]
                assert set(cls) >= {0, 1, 2, 3}, t["tid"]
                cls[0] = 0
                key = f"sae4|{t['dom']}|{t['tid']}|o{order}"
                msgs_out.append(dict(key=key, kind=t["dom"], family=t["tid"], order=order, perm=list(perm), msgs=msgs,
                                     sents={"goal": t["req"], "fact": t["fact"], "neutral": neutral}))
                runs.append(dict(key=key, kind=t["dom"], family=t["tid"], order=order, perm=list(perm), ids=ids, classes=cls,
                                 neutral_family=fam, cuts={n: [[a, b, ["after", b, Tn]]] for n, (a, b) in sp.items()},
                                 region=[lo, Tn], lens={n: b - a for n, (a, b) in sp.items()}))
                if order == 1:
                    rep.append(f"### {t['tid']} T={Tn} region {Tn - lo}\n  user: {msgs[0]['content']!r}\n"
                               + "".join(f"  $ {c[:110]!r}\n    -> {o[-110:]!r}\n" for c, o in rec) + f"  reply: {reply!r}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    for f in fails:
        print("STORY", f)
    if bad or fails:
        sys.exit(1)
    json.dump(runs, open(REPO / "runs/standing_signal/sae4_inputs.json", "w"))
    json.dump(msgs_out, open(REPO / "runs/standing_signal/sae4_msgs.json", "w"))         # model-independent text (second model)
    (REPO / "runs/standing_signal/sae4_spans.txt").write_text("\n".join(rep) + "\n")
    import numpy as np
    d = np.array([r["lens"]["goal"] - r["lens"]["fact"] for r in runs])
    dn = np.array([r["lens"]["neutral"] - r["lens"]["goal"] for r in runs])
    reg = np.array([r["region"][1] - r["region"][0] for r in runs]); T_ = np.array([len(r["ids"]) for r in runs])
    print(len(runs), "transcripts; request - fact length mean", round(float(d.mean()), 2), "max |.|", int(abs(d).max()),
          "; neutral - request max |.|", float(abs(dn).max()), "families", sorted({r["neutral_family"] for r in runs}), "; tokens", T_.min(), "-", T_.max(),
          "; region", reg.min(), "-", reg.max(), "mean", round(float(reg.mean())))


if __name__ == "__main__":
    main()
