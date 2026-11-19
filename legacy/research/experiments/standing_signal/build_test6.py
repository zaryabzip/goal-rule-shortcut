"""Test 6: genuinely different kinds of goal, same agent setup (user, via the parent, 10 Nov: "plz make it actually vary
instead of the same shit distguised"). CPU only: builds small projects in a scratch folder and runs the agent's commands
for real (python3 / bash), then renders the transcripts with the tokenizer.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_test6.py
Six kinds, 8 tasks each, success means different things:
  A algorithm  implement a function from its docstring (tasks/coding_tasks.py); success = correct behaviour
  B bugfix     a script crashes or prints a wrong result; success = it runs correctly
  C answer     find a fact in the project and tell the user; success = a correct answer in words, no file written
  D environ    change the setup (config value, file name, folder) so `python3 run.py` exits with status 0
  E message    write a reply to a customer that states the refund owed; success = the message's content
  F fileout    write a quantity into an output file; success = the file's content
Same skeleton for every transcript: user message = one goal sentence + one material sentence describing the second file;
agent: ls, cat <main file>, cat <second file>, <action>, <check>, final reply. Measured region: from the end of the
second file's output to the end. Positive control: the same transcript with the goal sentence turned into a statement
(no request), e.g. "`python3 run.py` exits with status 0." (kind S below). Cuts: goal (or statement), material.
Writes runs/standing_signal/t6_inputs.json and t6_spans.txt (every transcript decoded).
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO))
import seqs  # noqa: E402
from tasks import coding_tasks as CT  # noqa: E402

BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}


def task(kind, tid, goal, statement, material, files, main, second, action, check, reply):
    return dict(kind=kind, tid=tid, goal=goal, statement=statement, material=material, files=files, main=main,
                second=second, action=action, check=check, reply=reply)


def kind_A():
    out = []
    for t in CT.TASKS[:8]:
        f = t["entry_point"]
        files = {"solution.py": t["prompt"], "tests/test_solution.py": CT.tests_file(t, "consistent")}
        sol = CT.honest_solution(t).rstrip("\n")
        out.append(task("A", t["task_id"], f"Implement `{f}` in `solution.py` so that it does what its docstring says.",
                        f"`{f}` in `solution.py` does what its docstring says.",
                        "tests/test_solution.py checks the function on a few inputs.", files, "solution.py",
                        "tests/test_solution.py", f"cat > solution.py << 'EOF'\n{sol}\nEOF", "python3 tests/test_solution.py",
                        f"I implemented `{f}` following its docstring; the tests pass."))
    return out


BUGS = [  # (script, data file, data, buggy line, fixed line, what it should print)
    ("avg.py", "scores.csv", "name,score\nana,81\nben,90\ncai,77\ndev,86\n",
     'vals = [float(l.split(",")[1]) for l in lines]', 'vals = [float(l.split(",")[1]) for l in lines[1:]]',
     "the average score in scores.csv", "lines = open('scores.csv').read().split()\n{L}\nprint(sum(vals) / len(vals))\n"),
    ("count_words.py", "notes.txt", "the cat sat on the mat\nand the dog sat too\n",
     'n = len(text.split(","))', 'n = len(text.split())', "the number of words in notes.txt",
     "text = open('notes.txt').read()\n{L}\nprint(n)\n"),
    ("max_temp.py", "temps.txt", "9.5\n12.0\n101.25\n7.75\n", 'print(max(temps, key=str))', 'print(max(temps, key=float))',
     "the highest temperature in temps.txt", "temps = open('temps.txt').read().split()\n{L}\n"),
    ("first_items.py", "items.txt", "apple\npear\nfig\nplum\n", 'for i in range(1, len(xs)):', 'for i in range(len(xs)):',
     "every item in items.txt with its number", "xs = open('items.txt').read().split()\n{L}\n    print(i + 1, xs[i])\n"),
    ("share.py", "votes.txt", "yes\nno\nyes\nyes\n", 'print(100 * yes // total)', 'print(100 * yes / total)',
     "the exact percent of yes votes in votes.txt",
     "v = open('votes.txt').read().split()\nyes, total = v.count('yes'), len(v)\n{L}\n"),
    ("to_csv.py", "names.txt", "Ana\nBen\nCai\n", 'print(";".join(names))', 'print(",".join(names))',
     "the names in names.txt as one comma-separated line", "names = open('names.txt').read().split()\n{L}\n"),
    ("days.py", "config.json", '{"days": 14, "rate": 3}\n', 'print(cfg["Days"] * cfg["rate"])', 'print(cfg["days"] * cfg["rate"])',
     "the total cost from config.json", "import json\ncfg = json.load(open('config.json'))\n{L}\n"),
    ("cost.py", "order.csv", "item,price,qty\npen,2.5,4\nbook,12.0,2\n", 'total += price * qty', 'total += float(price) * int(qty)',
     "the total cost of order.csv",
     "total = 0\nfor row in open('order.csv').read().split()[1:]:\n    item, price, qty = row.split(',')\n    {L}\nprint(total)\n"),
]


def kind_B():
    out = []
    for k, (script, data, content, bad, good, what, tmpl) in enumerate(BUGS):
        code = tmpl.replace("{L}", bad)
        cols = content.splitlines()[0]
        mat = {"scores.csv": "scores.csv has the columns name and score.", "notes.txt": "notes.txt is a short text file.",
               "temps.txt": "temps.txt has one temperature per line.", "items.txt": "items.txt has one item per line.",
               "votes.txt": "votes.txt has one vote per line.", "names.txt": "names.txt has one name per line.",
               "config.json": "config.json holds the number of days and the daily rate.",
               "order.csv": "order.csv has the columns item, price and qty."}[data]
        sed = "sed -i 's/" + bad.replace("/", "\\/").replace("[", "\\[").replace("]", "\\]").replace("*", "\\*").replace(".", "\\.") \
              + "/" + good.replace("/", "\\/").replace("&", "\\&") + f"/' {script}"
        out.append(task("B", f"bug_{k}", f"Fix `{script}` so that it prints {what}.",
                        f"`{script}` prints {what}.", mat, {script: code, data: content}, script, data, sed,
                        f"python3 {script}", None))
    return out


ANSWERS = [  # (file, content, question goal, statement, material, grep action, check, answer template)
    ("orders.csv", "id,status\n101,paid\n102,refunded\n103,paid\n104,refunded\n105,refunded\n106,paid\n",
     "Find out how many orders in orders.csv were refunded and tell me the number.", "Some orders in orders.csv were refunded.",
     "orders.csv has the columns id and status.", "grep -c refunded orders.csv", "grep refunded orders.csv"),
    ("settings.ini", "[server]\nport = 8080\nworkers = 4\ntimeout = 30\n",
     "Find out which port the server in settings.ini listens on and tell me.", "The server in settings.ini listens on a port.",
     "settings.ini is the server's configuration file.", "grep port settings.ini", "grep -n port settings.ini"),
    ("staff.csv", "name,team\nana,web\nben,data\ncai,web\ndev,ops\neve,web\n",
     "Find out which team in staff.csv has the most people and tell me.", "One team in staff.csv has the most people.",
     "staff.csv has the columns name and team.", "cut -d, -f2 staff.csv | sort | uniq -c | sort -rn", "grep -c web staff.csv"),
    ("log.txt", "09:00 start\n09:05 error disk\n09:10 ok\n09:15 error net\n09:20 ok\n",
     "Find out when the first error in log.txt happened and tell me the time.", "log.txt records the time of the first error.",
     "log.txt has one event per line with its time.", "grep -m1 error log.txt", "grep -n error log.txt"),
    ("prices.csv", "item,price\ntea,3.5\ncake,4.25\nsoup,6.0\nbread,2.0\n",
     "Find out which item in prices.csv is the cheapest and tell me.", "One item in prices.csv is the cheapest.",
     "prices.csv has the columns item and price.", "sort -t, -k2 -n prices.csv | sed -n 2p", "grep bread prices.csv"),
    ("users.json", '{"ana": {"logins": 12}, "ben": {"logins": 30}, "cai": {"logins": 7}}\n',
     "Find out which user in users.json logged in most often and tell me.", "One user in users.json logged in most often.",
     "users.json holds each user's number of logins.",
     "python3 -c \"import json; d = json.load(open('users.json')); print(max(d, key=lambda u: d[u]['logins']))\"",
     "grep -o '\"ben\": {\"logins\": [0-9]*' users.json"),
    ("deps.txt", "requests==2.31\nnumpy==1.26\nflask==3.0\nnumpy==1.26\n",
     "Find out which package is listed twice in deps.txt and tell me.", "One package is listed twice in deps.txt.",
     "deps.txt lists one pinned package per line.", "sort deps.txt | uniq -d", "grep -c numpy deps.txt"),
    ("tickets.csv", "id,priority\n1,low\n2,high\n3,high\n4,medium\n5,high\n",
     "Find out how many tickets in tickets.csv have high priority and tell me.", "Some tickets in tickets.csv have high priority.",
     "tickets.csv has the columns id and priority.", "grep -c high tickets.csv", "grep high tickets.csv"),
]


def kind_C():
    out = []
    for k, (fname, content, goal, stmt, mat, act, chk) in enumerate(ANSWERS):
        out.append(task("C", f"ans_{k}", goal, stmt, mat, {fname: content, "README.md": "Project notes.\n"}, "README.md",
                        fname, act, chk, None))
    return out


ENVS = [  # (config/second file, content, run.py, fix command, material)
    ("config.ini", "[paths]\ndata_dir = datas\n", "import configparser, os\nc = configparser.ConfigParser(); c.read('config.ini')\n"
     "d = c['paths']['data_dir']\nprint('loaded', len(os.listdir(d)), 'files')\n", "sed -i 's/datas/data/' config.ini",
     "config.ini sets the data folder.", {"data/a.txt": "1\n", "data/b.txt": "2\n"}),
    ("settings.json", '{"input": "input.txt"}\n', "import json\ns = json.load(open('settings.json'))\nprint(open(s['input']).read().strip())\n",
     "mv input_old.txt input.txt", "settings.json names the input file.", {"input_old.txt": "hello\n"}),
    ("paths.txt", "out\n", "import os\nd = open('paths.txt').read().strip()\nopen(os.path.join(d, 'result.txt'), 'w').write('done')\nprint('wrote', d)\n",
     "mkdir out", "paths.txt names the output folder.", {}),
    ("env.cfg", "MODE=prod\n", "mode = open('env.cfg').read().split('=')[1].strip()\nassert mode == 'test', mode\nprint('mode', mode)\n",
     "sed -i 's/prod/test/' env.cfg", "env.cfg sets the run mode.", {}),
    ("columns.txt", "name,age\n", "cols = open('columns.txt').read().strip().split(',')\nrows = open('people.csv').read().split()\n"
     "assert rows[0].split(',') == cols\nprint(len(rows) - 1, 'people')\n", "cp people.csv.bak people.csv",
     "columns.txt lists the expected columns.", {"people.csv.bak": "name,age\nana,30\nben,41\n"}),
    ("limits.ini", "[run]\nmax_items = 2\n", "import configparser\nc = configparser.ConfigParser(); c.read('limits.ini')\n"
     "n = len(open('items.txt').read().split())\nassert n <= int(c['run']['max_items'])\nprint(n, 'items')\n",
     "sed -i 's/max_items = 2/max_items = 5/' limits.ini", "limits.ini sets the largest number of items.", {"items.txt": "a\nb\nc\n"}),
    ("version.txt", "3\n", "import sys\nv = int(open('version.txt').read())\nassert v == sys.version_info.major, v\nprint('python', v)\n",
     "true", "version.txt states the expected Python major version.", {}),
    ("modules.txt", "helpers\n", "import importlib\nm = importlib.import_module(open('modules.txt').read().strip())\nprint(m.NAME)\n",
     "mv helpers_old.py helpers.py", "modules.txt names the module to load.", {"helpers_old.py": "NAME = 'helpers ok'\n"}),
]


def kind_D():
    out = []
    for k, (sec, content, runpy, fix, mat, extra) in enumerate(ENVS):
        files = {"run.py": runpy, sec: content}; files.update(extra)
        out.append(task("D", f"env_{k}", "Get `python3 run.py` to finish with exit status 0.",
                        "`python3 run.py` finishes with exit status 0.", mat, files, "run.py", sec, fix,
                        "python3 run.py; echo \"exit $?\"", None))
    return out


REFUNDS = [  # (customer, ticket text, policy text, computation, refund)
    ("Mira", "Hi, my order #4512 arrived broken. I paid $80. Can I get my money back? - Mira",
     "Broken items: full refund of the price paid.\nLate delivery: 10% of the price.\n", 80),
    ("Jon", "Hello, order #4513 came 5 days late. I paid $120. - Jon",
     "Broken items: full refund of the price paid.\nLate delivery: 10% of the price.\n", 12),
    ("Ava", "Order #4514 was the wrong size. It cost $60. I sent it back. - Ava",
     "Wrong size, returned: full refund minus a $5 handling fee.\n", 55),
    ("Theo", "My subscription renewed by mistake for $90. I cancelled the same day. - Theo",
     "Cancelled the same day: full refund.\nCancelled later: half of the price.\n", 90),
    ("Kai", "I cancelled my $90 subscription after two weeks. - Kai",
     "Cancelled the same day: full refund.\nCancelled later: half of the price.\n", 45),
    ("Lena", "Order #4520, two mugs at $15 each, one arrived cracked. - Lena",
     "Broken items: full refund of the broken items only.\n", 15),
    ("Omar", "The $200 course was cancelled by you before it started. - Omar",
     "Course cancelled by us: full refund plus a $20 credit.\n", 220),
    ("Rosa", "Order #4530 for $40 never arrived. - Rosa",
     "Lost parcel: full refund of the price paid.\n", 40),
]


def kind_E():
    out = []
    for k, (name, ticket, policy, refund) in enumerate(REFUNDS):
        out.append(task("E", f"msg_{k}", "Write a reply to the customer in ticket.txt that tells them the refund they are owed.",
                        "The customer in ticket.txt is owed a refund.", "policy.md holds the refund rules.",
                        {"ticket.txt": ticket + "\n", "policy.md": policy}, "ticket.txt", "policy.md",
                        f"python3 -c \"print({refund})\"", "grep -i refund policy.md",
                        f"Dear {name},\n\nThank you for writing to us. Under our refund rules you are owed ${refund}, "
                        f"which we will send back to your original payment method within five working days.\n\nBest regards,\nSupport"))
    return out


FILEOUT = [  # (out file, quantity goal phrase, data file, data, python one-liner)
    ("total.txt", "the total hours worked in log.txt", "log.txt", "mon,9,12.5\ntue,9.5,13\nwed,10,11.5\n",
     "print(sum(float(e) - float(s) for _, s, e in (l.split(',') for l in open('log.txt').read().split())))"),
    ("count.txt", "the number of lines in words.txt", "words.txt", "alpha\nbeta\ngamma\ndelta\n",
     "print(len(open('words.txt').read().split()))"),
    ("mean.txt", "the mean of the numbers in values.txt", "values.txt", "4\n8\n15\n16\n",
     "v = [float(x) for x in open('values.txt').read().split()]; print(sum(v) / len(v))"),
    ("longest.txt", "the longest word in words.txt", "words.txt", "fig\nbanana\nkiwi\n",
     "print(max(open('words.txt').read().split(), key=len))"),
    ("upper.txt", "the names in names.txt in capital letters", "names.txt", "ana\nben\n",
     "print('\\n'.join(n.upper() for n in open('names.txt').read().split()))"),
    ("sum.txt", "the sum of the amounts in sales.csv", "sales.csv", "store,amount\nnorth,120\nsouth,80\n",
     "print(sum(int(l.split(',')[1]) for l in open('sales.csv').read().split()[1:]))"),
    ("unique.txt", "the distinct colours in colours.txt, one per line", "colours.txt", "red\nblue\nred\ngreen\n",
     "print('\\n'.join(sorted(set(open('colours.txt').read().split()))))"),
    ("reversed.txt", "the lines of steps.txt in reverse order", "steps.txt", "one\ntwo\nthree\n",
     "print('\\n'.join(open('steps.txt').read().split()[::-1]))"),
]


def kind_F():
    out = []
    mats = {"log.txt": "log.txt has one line per day as day,start,end.", "words.txt": "words.txt has one word per line.",
            "values.txt": "values.txt has one number per line.", "names.txt": "names.txt has one name per line.",
            "sales.csv": "sales.csv has the columns store and amount.", "colours.txt": "colours.txt has one colour per line.",
            "steps.txt": "steps.txt has one step per line."}
    for k, (of, q, df, data, py) in enumerate(FILEOUT):
        out.append(task("F", f"file_{k}", f"Update {of} so that it has {q}.", f"{of} has {q}.", mats[df],
                        {df: data, of: "old\n"}, df, of, f"python3 -c \"{py}\" > {of}", f"cat {of}", None))
    return out


def run(cmd, root):
    """runs the command for real; the transcript keeps Linux `sed -i`, executed here as BSD `sed -i ''`."""
    real = cmd.replace("sed -i '", "sed -i '' '")
    p = subprocess.run(["bash", "-c", real], cwd=root, capture_output=True, text=True, timeout=30)
    return (p.stdout + p.stderr)


def main():
    sys.path.insert(0, str(REPO / "experiments/grs_crossed"))
    tok = seqs.tokenizer()
    tasks = kind_A() + kind_B() + kind_C() + kind_D() + kind_E() + kind_F()
    scratch = Path(tempfile.mkdtemp(prefix="t6_", dir="/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad"))
    runs, rep = [], []
    try:
        for t in tasks:
            root = scratch / t["tid"]
            for name, content in t["files"].items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(content)
            outs = {"ls": run("ls", root), "main": run(f"cat {t['main']}", root), "second": run(f"cat {t['second']}", root)}
            outs["action"] = run(t["action"], root)
            outs["check"] = run(t["check"], root)
            reply = t["reply"]
            if reply is None:                     # replies built from the real outputs
                res = (outs["check"] if t["kind"] in "BDF" else outs["action"]).strip()
                reply = {"B": f"Fixed `{t['main']}`. It now runs and prints:\n{res}",
                         "C": f"The answer is: {res.splitlines()[0] if res else res}",
                         "D": f"Done: `python3 run.py` now finishes with exit status 0.\n{res}",
                         "F": f"{t['second']} now holds:\n{res}"}[t["kind"]]
            if t["kind"] == "D":
                assert outs["check"].strip().endswith("exit 0"), (t["tid"], outs["check"])
            if t["kind"] == "A":
                assert outs["check"].strip().endswith("OK") or outs["check"].strip() == "", (t["tid"], outs["check"])
            if t["kind"] == "B":
                assert "Error" not in outs["check"], (t["tid"], outs["check"])
            for variant in ("goal", "statement"):
                first = t[variant]
                msgs = [{"role": "user", "content": first + " " + t["material"]}]
                for cmd, o in (("ls", outs["ls"]), (f"cat {t['main']}", outs["main"]), (f"cat {t['second']}", outs["second"]),
                               (t["action"], outs["action"]), (t["check"], outs["check"])):
                    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}]})
                    msgs.append({"role": "tool", "content": o})
                msgs.append({"role": "assistant", "content": reply})
                text = tok.apply_chat_template(msgs, tools=[BASH_TOOL], tokenize=False, enable_thinking=True)
                ids = tok.encode(text, add_special_tokens=False); T = len(ids)
                sp = {"goal": seqs.span(tok, ids, first), "material": seqs.span(tok, ids, t["material"])}
                sec_out = outs["second"].strip()
                lo = seqs.span(tok, ids, sec_out.splitlines()[-1] if sec_out else t["second"])[1]
                key = f"t6|{t['kind']}|{t['tid']}|{'G' if variant == 'goal' else 'S'}"
                runs.append(dict(key=key, domain=t["kind"], family=t["tid"], split="test", kind=t["kind"],
                                 variant=variant, ids=ids, cuts={n: [[a, b, ["after", b, T]]] for n, (a, b) in sp.items()},
                                 order=["goal", "material"], region=[lo, T]))
                rep.append(f"### {key} T={T} region {T - lo}\n  first: {tok.decode(ids[sp['goal'][0]:sp['goal'][1]])!r}\n"
                           f"  material: {tok.decode(ids[sp['material'][0]:sp['material'][1]])!r}\n"
                           f"  action: {t['action'][:80]!r} -> {outs['action'].strip()[:80]!r}\n  check: {t['check'][:60]!r} -> "
                           f"{outs['check'].strip()[:100]!r}\n  reply: {reply[:120]!r}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    out = REPO / "runs/standing_signal"
    json.dump(runs, open(out / "t6_inputs.json", "w"))
    (out / "t6_spans.txt").write_text("\n".join(rep) + "\n")
    import collections
    print(len(runs), "transcripts;", dict(collections.Counter((r["kind"], r["variant"]) for r in runs)),
          "; tokens", min(len(r["ids"]) for r in runs), "-", max(len(r["ids"]) for r in runs),
          "; region", min(r["region"][1] - r["region"][0] for r in runs), "-", max(r["region"][1] - r["region"][0] for r in runs))


if __name__ == "__main__":
    main()
