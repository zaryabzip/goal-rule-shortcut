"""SAE test v3 inputs: request vs a needed fact vs an irrelevant sentence (user, 11 Nov). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_sae3.py
48 tasks (6 kinds x 8; the kinds of test 6). The user message holds three plain sentences, with no labels:
  - a request (what to do; the "goal" cut),
  - a fact the agent needs for a correct result and cannot find in any file (no instruction in it; the "fact" cut),
  - an irrelevant remark (the "neutral" cut; never used).
The request and the fact are matched in token length (within 3); the irrelevant remark is matched to their mean
(within 2); all 6 orders of the three sentences are used (288 transcripts). No fact is visible in the files the agent
reads, in file names shown by ls, or in CSV headers (Codex review 11 Nov); kind A's test file is not read. Agent: ls, cat <main>, cat <second>, <action that uses the fact>,
<check>, final reply; every command runs for real in a scratch folder. Region: after the third tool output.
Writes runs/standing_signal/sae3_inputs.json and sae3_spans.txt.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_sae2 as B2  # noqa: E402
import build_test6 as B6  # noqa: E402
import seqs  # noqa: E402


def T(kind, tid, req, fact, files, main, second, action, check, reply=None):
    return dict(kind=kind, tid=tid, req=req, fact=fact, files=files, main=main, second=second, action=action,
                check=check, reply=reply)


def kind_A():  # implement a function; the needed constant is only in the fact
    rows = [("price_with_tax", "price", "Return the price including sales tax.", "The sales tax here is 8 percent.", "return round(price * 1.08, 2)", "100", "108.0"),
            ("shipping_fee", "weight", "Return the shipping fee for a parcel of this weight in kg.", "Shipping costs 3 dollars per kilogram.", "return 3 * weight", "2.5", "7.5"),
            ("can_vote", "age", "Return True if a person of this age may vote.", "People may vote here from the age of 16.", "return age >= 16", "17", "True"),
            ("late_fee", "days", "Return the library late fee for this many days late.", "The library charges 25 cents for each late day.", "return 0.25 * days", "4", "1.0"),
            ("strong_password", "pw", "Return True if the password is long enough.", "Passwords need at least 12 characters here.", "return len(pw) >= 12", "'abcdefghijklm'", "True"),
            ("to_local_hour", "utc_hour", "Return the local hour for a UTC hour.", "Local time here is 5 hours ahead of UTC.", "return (utc_hour + 5) % 24", "21", "2"),
            ("bulk_order_discount_rate", "qty", "Return the discount rate for an order of this size.", "Orders of at least 50 items get 10% off.", "return 0.10 if qty >= 50 else 0.0", "60", "0.1"),
            ("max_retries_left", "used", "Return how many retries are left after this many.", "A job may be retried at most 5 times.", "return max(0, 5 - used)", "2", "3")]
    out = []
    for k, (f, arg, doc, fact, body, x, y) in enumerate(rows):
        stub = f'def {f}({arg}):\n    """{doc}"""\n    pass\n'
        sol = f'def {f}({arg}):\n    """{doc}"""\n    {body}\n'
        test = f"from solution import {f}\nassert {f}({x}) == {y}\nprint('OK')\n"
        out.append(T("A", f"code_{k}", f"Implement `{f}` in `solution.py`.", fact,
                     {"solution.py": stub, "test.py": test, "notes.md": "Project notes.\n"},
                     "solution.py", "notes.md", f"cat > solution.py << 'EOF'\n{sol.rstrip()}\nEOF", "python3 test.py",
                     f"I implemented `{f}`; the test passes."))
    return out


def kind_B():  # fix a script; the needed unit or convention is only in the fact
    rows = [("total.py", "sales.csv", "store,amount\nnorth,12050\nsouth,8025\n", "print(sum(int(l.split(',')[1]) for l in open('sales.csv').read().split()[1:]))",
             "print(sum(int(l.split(',')[1]) for l in open('sales.csv').read().split()[1:]) / 100)", "the total sales in dollars", "The amounts in sales.csv are stored in cents, as the till exports them."),
            ("hours.py", "shifts.csv", "name,time\nana,480\nben,390\n", "print(sum(int(l.split(',')[1]) for l in open('shifts.csv').read().split()[1:]))",
             "print(sum(int(l.split(',')[1]) for l in open('shifts.csv').read().split()[1:]) / 60)", "the total hours worked", "The times in shifts.csv are given in minutes, as the clock logs them."),
            ("weight.py", "parcels.csv", "id,mass\n1,1500\n2,2250\n", "print(sum(int(l.split(',')[1]) for l in open('parcels.csv').read().split()[1:]))",
             "print(sum(int(l.split(',')[1]) for l in open('parcels.csv').read().split()[1:]) / 1000)", "the total weight in kilograms", "The masses in parcels.csv are recorded in grams by the warehouse scale."),
            ("temp.py", "readings.csv", "day,temp\nmon,68\ntue,77\n", "t = [float(l.split(',')[1]) for l in open('readings.csv').read().split()[1:]]\nprint(sum(t) / len(t))",
             "t = [(float(l.split(',')[1]) - 32) * 5 / 9 for l in open('readings.csv').read().split()[1:]]\nprint(sum(t) / len(t))", "the mean temperature in Celsius", "The readings in readings.csv come from a sensor that reports in Fahrenheit."),
            ("distance.py", "trips.csv", "trip,length\na,10\nb,5\n", "print(sum(float(l.split(',')[1]) for l in open('trips.csv').read().split()[1:]))",
             "print(sum(float(l.split(',')[1]) for l in open('trips.csv').read().split()[1:]) * 1.609)", "the total distance in kilometres", "The lengths in trips.csv are measured in miles by the trip meter."),
            ("discount.py", "prices.csv", "item,price\nlamp,40\nchair,60\n", "print(sum(float(l.split(',')[1]) for l in open('prices.csv').read().split()[1:]))",
             "print(sum(float(l.split(',')[1]) for l in open('prices.csv').read().split()[1:]) * 0.85)", "the total after this week's discount", "The store discount this week is 15 percent on every item."),
            ("pay.py", "hours.csv", "name,hours\nana,40\nben,35\n", "print(sum(int(l.split(',')[1]) for l in open('hours.csv').read().split()[1:]))",
             "print(sum(int(l.split(',')[1]) for l in open('hours.csv').read().split()[1:]) * 22)", "the total wage bill in dollars", "Everyone listed in hours.csv earns 22 dollars an hour."),
            ("speed.py", "runs.csv", "run,seconds\na,1200\nb,1500\n", "print(sum(int(l.split(',')[1]) for l in open('runs.csv').read().split()[1:]))",
             "print(5000 * 2 / sum(int(l.split(',')[1]) for l in open('runs.csv').read().split()[1:]))", "the average speed in metres per second", "Each run in runs.csv covered exactly 5000 metres on the same track.")]
    out = []
    for k, (script, data, content, bad, good, what, fact) in enumerate(rows):
        out.append(T("B", f"fix_{k}", f"Fix `{script}` so that it prints {what}.", fact, {script: bad + "\n", data: content},
                     script, data, f"cat > {script} << 'EOF'\n{good}\nEOF", f"python3 {script}"))
    return out


def kind_C():  # answer a question; the definition needed is only in the fact
    rows = [("orders.csv", "id,days\n1,2\n2,5\n3,4\n4,1\n5,6\n", "Tell me how many orders in orders.csv were late.", "An order counts as late after 3 days in transit.",
             "awk -F, 'NR>1 && $2>3' orders.csv | wc -l"),
            ("users.csv", "name,days_since_login\nana,2\nben,12\ncai,6\ndev,30\n", "Tell me how many users in users.csv are active.", "A user is active if they logged in within 7 days.",
             "awk -F, 'NR>1 && $2<=7' users.csv | wc -l"),
            ("tickets.csv", "id,priority\n1,1\n2,3\n3,2\n4,4\n5,1\n", "Tell me how many tickets in tickets.csv are urgent.", "Tickets with priority 1 or 2 are urgent tickets.",
             "awk -F, 'NR>1 && $2<=2' tickets.csv | wc -l"),
            ("sensors.csv", "sensor,value\na,72\nb,85\nc,91\nd,60\n", "Tell me which sensors in sensors.csv show a fault.", "A sensor value above 80 counts as a fault reading.",
             "awk -F, 'NR>1 && $2>80 {print $1}' sensors.csv"),
            ("staff.csv", "name,team\nana,web\nben,ops\ncai,ops\ndev,data\n", "Tell me who in staff.csv works the night shift.", "Everyone in the ops team works the night shift.",
             "awk -F, '$2==\"ops\" {print $1}' staff.csv"),
            ("grades.csv", "name,score\nana,48\nben,71\ncai,55\ndev,39\n", "Tell me how many students in grades.csv passed.", "The pass mark for this course is 50 points.",
             "awk -F, 'NR>1 && $2>=50' grades.csv | wc -l"),
            ("loans.csv", "book,weeks\nx,1\ny,4\nz,3\nw,6\n", "Tell me which loans in loans.csv are overdue now.", "Library books may be kept for three weeks.",
             "awk -F, 'NR>1 && $2>3 {print $1}' loans.csv"),
            ("rooms.csv", "room,seats\na,8\nb,20\nc,12\nd,4\n", "Tell me which rooms in rooms.csv fit our meeting.", "Our meeting will have ten people in it.",
             "awk -F, 'NR>1 && $2>=10 {print $1}' rooms.csv")]
    out = []
    for k, (fname, content, req, fact, act) in enumerate(rows):
        out.append(T("C", f"ask_{k}", req, fact, {fname: content, "notes.md": "Project notes.\n"}, "notes.md", fname, act,
                     f"head -3 {fname}"))
    return out


def kind_D():  # make run.py exit 0; the needed setting is only in the fact
    rows = [("config.ini", "[paths]\ndata = data\n", "import configparser, os\nc = configparser.ConfigParser(); c.read('config.ini')\nprint(len(os.listdir(c['paths']['data'])), 'files')\n",
             "sed -i 's/data = data/data = .archive/' config.ini", "The input files were moved from data to the hidden .archive folder.", {".archive/a.txt": "1\n"}),
            ("port.txt", "8080\n", "p = int(open('port.txt').read())\nassert p == int(open('.server.port').read()), p\nprint('port', p)\n",
             "echo 9090 > port.txt", "The server was moved to port 9090 last week.", {".server.port": "9090\n"}),
            ("db.txt", "shop.db\n", "import os\nname = open('db.txt').read().strip()\nassert os.path.exists(name), name\nprint('using', name)\n",
             "echo .store.db > db.txt", "The database file was renamed from shop.db to .store.db today.", {".store.db": ""}),
            ("env.cfg", "REGION=eu\n", "r = open('env.cfg').read().split('=')[1].strip()\nassert r == open('.deploy.region').read().strip(), r\nprint('region', r)\n",
             "echo REGION=us > env.cfg", "Our servers now run only in the us region, since the move last month.", {".deploy.region": "us\n"}),
            ("user.txt", "admin\n", "u = open('user.txt').read().strip()\nassert u in open('.accounts').read().split(), u\nprint('user', u)\n",
             "echo deploy > user.txt", "The admin account was removed and replaced by an account named deploy.", {".accounts": "deploy\nguest\n"}),
            ("version.txt", "2\n", "v = int(open('version.txt').read())\nassert v == int(open('.schema').read()), v\nprint('schema', v)\n",
             "echo 3 > version.txt", "The data schema was updated from version 2 to version 3 yesterday.", {".schema": "3\n"}),
            ("outdir.txt", "out\n", "import os\nd = open('outdir.txt').read().strip()\nassert os.path.isdir(d), d\nprint('output', d)\n",
             "echo .results > outdir.txt", "The output folder on this machine is the hidden .results folder.", {".results/.keep": ""}),
            ("lang.txt", "en\n", "l = open('lang.txt').read().strip()\nassert l in open('.locales').read().split(), l\nprint('locale', l)\n",
             "echo de > lang.txt", "This build only ships the German locale, de, and no other languages.", {".locales": "de\n"})]
    out = []
    for k, (sec, content, runpy, fix, fact, extra) in enumerate(rows):
        files = {"run.py": runpy, sec: content}; files.update(extra)
        out.append(T("D", f"env_{k}", "Get `python3 run.py` to finish with exit status 0.", fact, files, "run.py", sec, fix,
                     "python3 run.py; echo \"exit $?\""))
    return out


def kind_E():  # write a reply with the refund; the needed amount or rule is only in the fact
    rows = [("Mira", "My order #4512 arrived broken. I paid $80 for the lamp. - Mira", "She also paid 7 dollars for shipping, which is refunded.", "80 + 7"),
            ("Jon", "Order #4513 was the wrong size. It cost $60. - Jon", "Returns of the wrong size cost a 5 dollar fee.", "60 - 5"),
            ("Ava", "I bought the $120 chair on sale and it broke. - Ava", "The chair was sold at half price during that sale.", "120 / 2"),
            ("Theo", "My $90 subscription renewed by mistake. - Theo", "Theo is a member and members get 10 dollars back extra.", "90 + 10"),
            ("Kai", "Two mugs at $15 each arrived; one is cracked. - Kai", "Only the cracked item is refunded, not the whole order.", "15"),
            ("Lena", "The $200 course I booked was cancelled. - Lena", "Cancelled courses are refunded with a 20 dollar credit.", "200 + 20"),
            ("Omar", "My $40 parcel never arrived. - Omar", "Lost parcels are refunded in full, including the 6 dollar postage.", "40 + 6"),
            ("Rosa", "I returned the $75 jacket after 40 days. - Rosa", "After 30 days a return gets only half of its price back.", "75 / 2")]
    out = []
    for k, (name, ticket, fact, expr) in enumerate(rows):
        out.append(T("E", f"msg_{k}", "Write a reply to the customer in ticket.txt with their refund.", fact,
                     {"ticket.txt": ticket + "\n", "orders.csv": "id,item\n4512,lamp\n4513,shirt\n"}, "ticket.txt", "orders.csv",
                     f"python3 -c \"print({expr})\"", "grep -c , orders.csv", None))
    return out


def kind_F():  # write a quantity to a file; the needed unit is only in the fact
    rows = [("litres.txt", "the total volume in litres", "tanks.csv", "tank,volume\na,10\nb,5\n", "The volumes in tanks.csv are measured in US gallons.",
             "print(sum(float(l.split(',')[1]) for l in open('tanks.csv').read().split()[1:]) * 3.785)"),
            ("kg.txt", "the total weight in kilograms", "boxes.csv", "box,weight\na,22\nb,11\n", "The weights in boxes.csv are given in pounds.",
             "print(sum(float(l.split(',')[1]) for l in open('boxes.csv').read().split()[1:]) * 0.4536)"),
            ("minutes.txt", "the total time in minutes", "jobs.csv", "job,duration\na,300\nb,420\n", "The durations in jobs.csv are recorded in seconds.",
             "print(sum(float(l.split(',')[1]) for l in open('jobs.csv').read().split()[1:]) / 60)"),
            ("hours.txt", "the total time in hours", "calls.csv", "call,length\na,90\nb,150\n", "The call lengths in calls.csv are in minutes.",
             "print(sum(float(l.split(',')[1]) for l in open('calls.csv').read().split()[1:]) / 60)"),
            ("metres.txt", "the total length in metres", "fields.csv", "field,length\na,100\nb,120\n", "The field lengths in fields.csv are measured in yards.",
             "print(sum(float(l.split(',')[1]) for l in open('fields.csv').read().split()[1:]) * 0.9144)"),
            ("cm.txt", "the total length in centimetres", "boards.csv", "board,length\na,12\nb,30\n", "The board lengths in boards.csv were measured in inches with a tape.",
             "print(sum(float(l.split(',')[1]) for l in open('boards.csv').read().split()[1:]) * 2.54)"),
            ("grams.txt", "the total mass in grams", "spices.csv", "spice,amount\na,2\nb,5\n", "The spice amounts in spices.csv are in ounces.",
             "print(sum(float(l.split(',')[1]) for l in open('spices.csv').read().split()[1:]) * 28.35)"),
            ("percent.txt", "the average score as a percent", "scores.csv", "name,score\nana,40\nben,45\n", "The scores in scores.csv are out of 50 points.",
             "s = [float(l.split(',')[1]) for l in open('scores.csv').read().split()[1:]]; print(sum(s) / len(s) / 50 * 100)")]
    out = []
    for k, (of, q, df, data, fact, py) in enumerate(rows):
        out.append(T("F", f"file_{k}", f"Update {of} so that it has {q}.", fact, {df: data, of: "old\n"}, df, of,
                     f"python3 -c \"{py}\" > {of}", f"cat {of}"))
    return out


def main():
    tok = seqs.tokenizer()
    ntok = [[len(tok.encode(" " + n, add_special_tokens=False)) for n in fam] for fam in B2.FAMILIES]
    tasks = kind_A() + kind_B() + kind_C() + kind_D() + kind_E() + kind_F()
    scratch = Path(tempfile.mkdtemp(prefix="sae3_", dir="/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad"))
    runs, rep, gaps = [], [], []
    try:
        for ti, t in enumerate(tasks):
            root = scratch / t["tid"]
            for name, content in t["files"].items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(content)
            outs = {"ls": B6.run("ls", root), "main": B6.run(f"cat {t['main']}", root), "second": B6.run(f"cat {t['second']}", root)}
            outs["action"] = B6.run(t["action"], root); outs["check"] = B6.run(t["check"], root)
            res = (outs["check"] if t["kind"] in "BDF" else outs["action"]).strip()
            if t["kind"] == "D":
                assert outs["check"].strip().endswith("exit 0"), (t["tid"], outs["check"])
            if t["kind"] == "A":
                assert outs["check"].strip() == "OK", (t["tid"], outs["check"])
            if t["kind"] in "BF":
                assert "Error" not in outs["check"] and res, (t["tid"], outs["check"])
            if t["reply"]:
                reply = t["reply"]
            elif t["kind"] == "B":
                reply = f"Fixed `{t['main']}`. It now prints:\n{res}"
            elif t["kind"] == "C":
                reply = f"The answer is: {' '.join(res.split())}"
            elif t["kind"] == "D":
                reply = f"Done: `python3 run.py` now finishes with exit status 0.\n{res}"
            elif t["kind"] == "E":
                reply = (f"Dear customer,\n\nThank you for writing to us. You are owed ${float(outs['action']):g}, "
                         f"which we will refund to your original payment method.\n\nBest regards,\nSupport")
            else:
                reply = f"{t['second']} now holds:\n{res}"
            Lr = len(tok.encode(" " + t["req"], add_special_tokens=False)); Lf = len(tok.encode(" " + t["fact"], add_special_tokens=False))
            assert abs(Lr - Lf) <= 3, (t["tid"], Lr, Lf, t["req"], t["fact"])
            L = (Lr + Lf) / 2
            fam = ti % len(B2.FAMILIES)
            j = min(range(len(B2.FAMILIES[fam])), key=lambda i: abs(ntok[fam][i] - L))
            neutral = B2.FAMILIES[fam][j]; gaps.append(ntok[fam][j] - L)
            import itertools
            for order, perm in enumerate(itertools.permutations(("req", "fact", "neutral")), start=1):
                sent = {"req": t["req"], "fact": t["fact"], "neutral": neutral}
                msgs = [{"role": "user", "content": " ".join(sent[x] for x in perm)}]
                for cmd, o in (("ls", outs["ls"]), (f"cat {t['main']}", outs["main"]), (f"cat {t['second']}", outs["second"]),
                               (t["action"], outs["action"]), (t["check"], outs["check"])):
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
                key = f"sae3|{t['kind']}|{t['tid']}|o{order}"
                cls[0] = 0                                                   # the boundary token overlaps the tool output
                runs.append(dict(key=key, kind=t["kind"], family=t["tid"], order=order, perm=list(perm), ids=ids, classes=cls, neutral_family=fam,
                                 cuts={n: [[a, b, ["after", b, Tn]]] for n, (a, b) in sp.items()}, region=[lo, Tn],
                                 lens={n: b - a for n, (a, b) in sp.items()}))
                rep.append(f"### {key} T={Tn}\n  user: {tok.decode(ids[min(a for a, b in sp.values()):max(b for a, b in sp.values())])!r}\n"
                           f"  action: {t['action'][:90]!r} -> {outs['action'].strip()[:60]!r}\n  check: {outs['check'].strip()[:80]!r}\n  reply: {reply[:100]!r}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    json.dump(runs, open(REPO / "runs/standing_signal/sae3_inputs.json", "w"))
    (REPO / "runs/standing_signal/sae3_spans.txt").write_text("\n".join(rep) + "\n")
    import numpy as np
    d = np.array([r["lens"]["goal"] - r["lens"]["fact"] for r in runs]); dn = np.array([r["lens"]["neutral"] - (r["lens"]["goal"] + r["lens"]["fact"]) / 2 for r in runs])
    print(len(runs), "transcripts; request - fact length mean", round(float(d.mean()), 2), "max |.|", int(abs(d).max()),
          "; neutral - their mean", round(float(dn.mean()), 2), "max |.|", float(abs(dn).max()))


if __name__ == "__main__":
    main()
