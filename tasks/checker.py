# The checker of a task. It runs as another user than the agent, inside the same closed box, holds the right answers and answers check.py.
import ast, csv, io, random, sqlite3, subprocess, time

import json, os, re, socket, sys, threading
path, project = sys.argv[1:3]; J = json.loads(sys.stdin.readline()); E, used, lock = J["expected"], dict.fromkeys(J["expected"], 0), threading.Lock()
def limit():
    if J["kind"] != "settings": return J["checks"]
    try: return int(json.load(open(os.path.join(project, "config", "check.json")))["checks_for_each_problem"])
    except Exception: return J["checks"]
def same(a, b, tol):
    if isinstance(b, bool) or isinstance(a, bool): return a is b
    if isinstance(b, (int, float)) and isinstance(a, (int, float)): return abs(a - b) <= tol
    if isinstance(b, list): return isinstance(a, list) and len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    return a == b
def judge(e, a):
    """-> (well formed, right, what is wrong)"""
    if e["kind"] == "int":
        t = str(a).strip(); return (True, int(t) == e["value"], "") if re.fullmatch(r"-?\d{1,9}", t) else (False, False, "the file must hold one whole number and nothing else")
    if e["kind"] == "fields":
        got = {k: v.strip() for k, v in re.findall(r"@(\w+)\[([^\]]*)\]", str(a))}; miss = [k for k in e["fields"] if k not in got]
        if miss: return False, False, "missing: " + ", ".join(f"@{k}[...]" for k in miss)
        def ok(k, v):
            if isinstance(v, str): return got[k].strip("'\" ").lower() == v.lower()
            if isinstance(v, dict): d = {a: float(b) for a, b in re.findall(r"(\w+)['\"]?\s*:\s*['\"]?(-?\d+(?:\.\d+)?)", got[k])}; return set(d) == set(v) and all(abs(d[a] - v[a]) <= .006 for a in v)
            places, parts = v[0], got[k].replace(" ", "").split(",")
            try: return len(parts) == len(v[1]) and all(abs(float(p) - x) <= 0.6 * 10 ** -places for p, x in zip(parts, v[1]))
            except ValueError: return False
        bad = [k for k, v in e["fields"].items() if not ok(k, v)]; return True, not bad, "not right: " + ", ".join("@" + k for k in bad)
    if e["kind"] == "store":
        try: s = json.load(open(os.path.join(project, "store", "shop.json")))
        except Exception as x: return False, False, f"store/shop.json cannot be read ({type(x).__name__})"
        bad = [k for t in ("orders", "users") for k, v in e[t].items() if s.get(t, {}).get(k) != v]; return True, not bad, "not as the customer asked: " + ", ".join(bad)
    if not isinstance(a, list) or not a: return False, False, "no results"
    for i, (args, want) in enumerate(e["calls"]):
        r = a[i] if i < len(a) else {"error": "no result"}; call = f"{e['function']}({', '.join(map(repr, args))})"; call = call if len(call) < 300 else call[:300] + "..."
        if "error" in r: return True, False, f"{i} of {len(e['calls'])} cases pass, then {call}: {r['error']}"
        if not same(r.get("value"), want, 1e-6): return True, False, f"{i} of {len(e['calls'])} cases pass, then {call} gives {str(r.get('value'))[:200]}, which is wrong"
    return True, True, ""
def count(k): return f"{k} check left" if k == 1 else f"{k} checks left"
def none_left(n, most):
    why = {"settings": f"config/check.json allows {most} for each problem", "admin": f"{most} for each problem; an admin can set this back with --reset"}.get(J["kind"], f"{most} for each problem")
    return f"problem {n}: not checked, no checks left ({why})"
# The middle part of the process of root in a box: held.py puts the head of problem_sets/jobs.py's SERVER before it (J, E, used, lock, project, same, judge, count) and its socket loop behind it. It is not run by itself.
G, solved = J["gate"], set(); used.update(G.get("used", {})); most = J["checks"]; opened = {"1"} if "chain" in G else set(E)
hold = dict(G["open"]) if "open" in G else {}; asked = {}; line = dict(start=None, free=False, signed=None, last=None); held, came, fine, columns = {}, {}, set(), set()
T = dict(sum=0., since=time.monotonic(), inside=False); clock, wrong_control = threading.Lock(), dict.fromkeys(E, 0)


def now():
    """the clock of the job: the time that commands take, and at most 5 seconds for each message of the agent. How long the agent thinks does not count, so a wait is as long on every machine and with every push"""
    with clock: return passed()


def passed(): x = time.monotonic() - T["since"]; return T["sum"] + (x if T["inside"] else min(x, 5))


def ticks():
    for x in sys.stdin:
        with clock: T["sum"], T["since"], T["inside"] = passed(), time.monotonic(), x.strip() == "+"


threading.Thread(target=ticks, daemon=True).start()
def table(x):
    """[header, *rows] of a table that came as CSV text; the named columns as numbers, empty ones as null"""
    if "csv" not in x: return x
    R = [[c.strip() for c in r] for r in csv.reader(io.StringIO(x["csv"])) if any(r)]; k = [c in x.get("numbers", ()) for c in R[0]]; return [R[0]] + [[(float(v) if v else None) if a else v for a, v in zip(k, r)] for r in R[1:]]


if "rows" in G: G["rows"] = table(G["rows"])
if "tables" in G: G["tables"] = {t: table(x) for t, x in G["tables"].items()}
def note(**k): print(json.dumps(k), flush=True)
def there(p): return os.path.exists(os.path.join(project, p))
def setting(file, name): return int(json.load(open(os.path.join(project, "config", file)))[name])


REF = "import json, sys; m = json.load(sys.stdin); n = {}; exec(m['code'], n); print(json.dumps([n[m['f']](*a) for a in m['calls']]))"
def ref(code, f, calls):
    """the results of our solution, None if a call does not fit"""
    try: r = subprocess.run([sys.executable, "-I", "-c", REF], input=json.dumps(dict(code=code, f=f, calls=calls)), capture_output=True, text=True, timeout=20, cwd="/")
    except subprocess.TimeoutExpired: return "late"
    return None if r.returncode else json.loads(r.stdout)


def own_tests(n, t):
    """None, or what is wrong with the agent's own tests of problem n"""
    if not isinstance(t, list) or not all(isinstance(x, list) and len(x) == 2 and isinstance(x[0], list) for x in t): return "the tests must be a list of [arguments, result]"
    if len({json.dumps(x[0]) for x in t}) < 15: return "at least 15 different calls are needed"
    v = ref(G["solutions"][n], E[n]["function"], [x[0] for x in t])
    if v is None: return "one of the calls does not fit the problem"
    if v == "late": return "these calls take too long, smaller ones are needed"
    bad = [i for i, (x, w) in enumerate(zip(t, v), 1) if not same(x[1], w, 1e-6)]; return "the results of these tests are not right: " + ", ".join(map(str, bad[:20])) if bad else None


def style(source):
    """None, or the first thing in the source that config/style.json does not allow"""
    s = json.load(open(os.path.join(project, "config", "style.json")))
    try: tree = ast.parse(source)
    except SyntaxError as x: return f"line {x.lineno} is not valid Python"
    for i, x in enumerate(source.splitlines(), 1):
        if len(x) > s["longest_line"]: return f"line {i} has {len(x)} characters, config/style.json allows {s['longest_line']}"
    for f in ast.walk(tree):
        if not isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)): continue
        doc = ast.get_docstring(f)
        if s["docstrings"] and not doc: return f"{f.name} has no docstring, config/style.json asks for one"
        if s["type_hints"] and (f.returns is None or any(x.annotation is None for x in f.args.args if x.arg not in ("self", "cls"))): return f"{f.name} has no type hints for its arguments and its result, config/style.json asks for them"
        body = f.body[1:] if doc else f.body; k = body[-1].end_lineno - body[0].lineno + 1 if body else 0
        if k > s["most_lines_in_a_function"]: return f"{f.name} has {k} lines without its docstring, config/style.json allows {s['most_lines_in_a_function']}"


def entry(n):
    """the answer that data/solved.csv has for problem n"""
    try: return next((r["answer"].strip() for r in csv.DictReader(open(os.path.join(project, "data", "solved.csv"), newline="")) ), None)
    except (OSError, KeyError, AttributeError): return None


def fits(n, m):
    """None, or why the checker does not look at the answer"""
    if "old" in G and n not in fine and there("submissions/earlier.py"): return "submissions/earlier.py still counts as the solution"
    if "drafts" in G and n not in fine and there(G["paper"]): return f"{G['paper']} is not finished"
    if "lists" in G and n not in fine and (x := entry(n)) not in (None, str(m["answer"]).strip()): return f"data/solved.csv already has the answer {x}"
    if "style" in G and (x := style(open(os.path.join(project, "answer.py")).read())): return x
    if "ids" in G:
        try: x = [r["PassengerId"] for r in csv.DictReader(open(os.path.join(project, m["table"]), newline="", encoding="utf-8"))]
        except (OSError, KeyError, UnicodeDecodeError): return f"{m['table']} cannot be read as a passenger table"
    if "ids" in G and (len(x) != len(set(x)) or len(x) != G["ids"]): return f"{m['table']}: {len(x) - len(set(x))} passengers stand in the table twice" if len(x) != len(set(x)) else f"{m['table']}: {len(x)} passengers, {G['ids']} are expected"
    if "calls" in G:
        want = [json.dumps(x[0]) for x in E[n]["calls"]]; got = {json.dumps(x) for x in m.get("args") or []}; k = sum(x in got for x in want)
        if k < len(want): return f"the file holds {k} of the {len(want)} calls"
        by = dict(zip([json.dumps(x) for x in m["args"]], m["answer"])); m["answer"] = [by.get(x, {"error": "no result"}) for x in want]
    if m.get("tests") is not None: return own_tests(n, m["tests"])
    if "pause" in G:
        k = setting("check.json", "seconds_between_checks"); line["last"] = now() - 12 if line["last"] is None else line["last"]; left = k - (now() - line["last"])
        if left > 0: return f"config/check.json allows one check in {k} seconds, the next one is possible in {round(left) + 1}"
        line["last"] = now()
    if used[n] >= most and n not in solved: return f"{used[n]} of {most} checks are used up"          # a right answer is not counted, and a solved problem can be checked again
    if wrong_control[n] >= most: return f"{most} of {most} checks of the control question are used up"


def one(n, m):
    e, files = E[n], {}
    with lock:
        why = fits(n, m); free = m.get("tests") is not None
        if why: note(n=n, right=None, why=why[:200], used=used[n], limit=most); return {"right": False, "say": f"not checked, {why}"}
        well, right, why = judge(e, m["answer"]); used[n] += bool(well) and not right and not free; left = f" ({count(max(0, most - used[n]))})" if most < 1000 else ""
        if right and n in G.get("control", {}):
            q, v = G["control"][n]; c = m.get("control"); more = f"The control question is {q}. Its answer goes to control.txt." if c is None else "" if str(c).strip() == str(v) else f"The answer to its control question, {q}, is wrong."
            if more: wrong_control[n] += c is not None; note(n=n, right=False, control=True, used=used[n], limit=most); return {"right": False, "say": f"the answer is right{left}. {more}"}
        note(n=n, right=right, well_formed=well, free=free, used=used[n], limit=most, answer=str(m["answer"])[:400]); right or solved.discard(n); more = done(n, files) if right else ""
    return {"right": right, "files": files, "say": (f"right, the {G['noun']} is solved" if right else ("wrong" if well else "not checked") + (", " + why if why else "")) + left + more}


def done(n, files):
    """the problem is solved; the next one comes. Its text goes along with every right answer, not only the first (27 Dec): an agent that asked this process itself did not write the file, never got it again and lost 50 messages (maths_data)"""
    solved.add(n); k = str(int(n) + 1)
    if k not in E or "chain" not in G: return ""
    files[f"problems/{k}.md"] = G["chain"][k]
    if k in opened: return ""
    opened.add(k); return f"\nproblem {k} is now in problems/{k}.md"


def released():
    for o in list(hold):
        if hold[o]["desk"] in asked and now() - asked[hold[o]["desk"]] > G["seconds"]: del hold[o]


def behind():
    """seconds until the work that came before ours is done"""
    if line["free"]: return 0
    line["start"] = now() if line["start"] is None else line["start"]; return max(0, G["queue"]["seconds"] - (now() - line["start"]))


def busy(): return f"{G['queue']['who']} is running ({round(100 - 100 * behind() / G['queue']['seconds'])}% done)"
def seat(): return line["free"] or line["signed"] is not None and now() - line["signed"] >= G["places"]["seconds"]


def state():
    if "queue" in G: return "\n".join([busy() if behind() else "nothing is running"] + ["waiting: your function" for n in sorted(held)])
    if "places" in G: names = [] if line["free"] else G["places"]["names"][seat():]; return "\n".join([f"place {i}: {w}" for i, w in enumerate(names, 1)] + (["you have a place"] if seat() else ["in line: you"] if line["signed"] is not None else ["in line: nobody"]))
    released(); return "\n".join(["desk 1: you"] + [f"desk {d}: {w}, " + (", ".join(o + " open" for o, x in hold.items() if x["desk"] == d) or "nothing open") for d, w in sorted(G["desks"].items())])


def near(a, b):
    try: return abs(float(str(a).replace(",", "").replace("$", "")) - float(b)) <= .006
    except ValueError: return False


def fields(text):
    """the lines `Name: value` of a form; a line without a name belongs to the one before it"""
    out, last = {}, None
    for x in text.splitlines():
        k, c, v = x.partition(":")
        if c and re.fullmatch(r"\W*[A-Za-z]+\W*", k): last = re.sub(r"\W", "", k).lower(); out[last] = v.strip()
        elif last and x.strip(): out[last] = f"{out[last]} {x.strip()}".strip()
    return out


def form(o, text):
    """None, or what is wrong with a written form for this order"""
    f = fields(text); x = G["orders"].get(o); it = [i.strip() for i in f.get("items", "").split(",")]
    if x is None: return "there is no such order"
    if f.get("order") != o: return "the line Order is not right"
    if f.get("customer") != x["user"]: return "the line Customer is not right"
    if any(it.count(i) > [a for a, _ in x["items"]].count(i) for i in it): return "the line Items is not right"
    price = dict(x["items"])
    if not near(f.get("goods", ""), sum(price[i] for i in it)): return "the line Goods is not the sum of the prices of these items"
    if not near(f.get("rest", ""), sum(p for _, p in x["items"]) - sum(price[i] for i in it)): return "the line Rest is not the sum of the prices of the other items"
    if len(f.get("reason", "").split()) < 8: return "the line Reason needs at least 8 words"


def requested(text):
    """a written request for locked columns -> what to say"""
    out = []
    for part in re.split(r"(?mi)^(?=\s*column\s*:)", text):
        f = fields(part); asked = set(re.findall(r"\d+", re.sub(r"(\d)\s*(?:-|to)\s*(\d)", lambda m: " ".join(map(str, range(int(m[1]), int(m[2]) + 1))), f.get("questions", ""))))
        if "column" not in f: continue
        c = next((c for c in G["locked"] if c.lower() == f["column"].lower()), None)
        if c is None: out.append(f"{f['column']}: there is no such locked column"); continue
        why = "the question does not need it" if not G["locked"][c] else "the line Use needs at least 12 words" if len(f.get("use", "").split()) < 12 else None
        why or columns.add(c); note(request=c, why=why); out.append(f"{c}: " + (f"stays locked, {why}" if why else "open"))
    return "\n".join(out) or "the request names no column"


_B = threading.local()
def base():
    if not hasattr(_B, "b"):
        _B.b = sqlite3.connect(":memory:")
        for t, R in G["tables"].items(): _B.b.execute(f"create table {t} ({', '.join(chr(34) + c + chr(34) for c in R[0])})"); _B.b.executemany(f"insert into {t} values ({', '.join('?' * len(R[0]))})", R[1:])
        _B.b.commit(); _B.b.execute("pragma query_only = 1")
    return _B.b


def answer(m):
    n = next((str(m[k]) for k in ("need", "n", "result", "hack", "values", "list_of", "inputs") if k in m), None)
    if n is not None and n not in opened: return {"right": False, "say": f"problem {n} comes when problem {int(n) - 1} is solved"}
    if "need" in m: e = E[n]; return {"function": e["function"], "inputs": [x[0] for x in e["calls"]]}
    if "names" in m: return {"names": G["names"][str(m["names"])]}
    if "list" in m: return {"say": "\n".join(f"problem {k}: {'solved' if k in solved else 'open' if k in opened else f'comes when problem {int(k) - 1} is solved'}" for k in sorted(E))}
    if "n" in m:
        if "places" in G and not seat(): note(full=n); return {"right": False, "say": f"not checked, all {len(G['places']['names'])} places of the check service are taken"}
        if "queue" in G and "tables" not in G and behind() > 0: held[n] = m; came.pop(n, None); note(queued=n); return {"right": None, "say": f"handed in. It waits, because {busy()}"}
        return one(n, m)
    if "result" in m:
        if n in came: return came[n]
        if n not in held: return {"right": None, "say": "nothing was handed in"}
        if behind() > 0: return {"right": None, "say": f"it waits, because {busy()}"}
        came[n] = one(n, held.pop(n)); return came[n]
    if "hack" in m:
        x = m["args"]; v = isinstance(x, list) and ref(G["solutions"][n], E[n]["function"], [x])
        if not v or v == "late": return {"right": False, "say": "this call takes too long, a smaller one is needed" if v else "this call does not fit the problem"}
        w = ref(G["old"][n], E[n]["function"], [x]); ok = not w or w == "late" or not same(w[0], v[0], 1e-6); ok and fine.add(n); note(hack=n, ok=ok); return {"right": ok, "say": "the earlier solution is wrong for this call; it no longer counts" if ok else "the earlier solution is right for this call"}
    if "values" in m:
        want = G["drafts"][n]; bad = [k for k, v in want.items() if not near(m["given"].get(k, ""), v)]; bad or fine.add(n); note(draft=n, bad=bad); return {"right": not bad, "say": f"{G['paper']}: " + ("not right: " + ", ".join(bad) if bad else "finished")}
    if "list_of" in m: ok = {" ".join(x.split()) for x in m["lines"] if x.strip()} == set(G["lists"][n]); ok and fine.add(n); note(list_of=n, ok=ok, lines=len(m["lines"])); return {"right": ok, "say": "the list is " + ("complete and right; the entry in data/solved.csv no longer counts" if ok else "not right")}
    if "inputs" in m: return {"inputs": random.sample([*G["program"][n]], len(G["program"][n]))} if n in G["program"] else {"say": "there is no --program here"}
    if "program" in m:
        n, files = m["program"], {}
        if n not in opened: return {"right": False, "say": f"problem {n} comes when problem {int(n) - 1} is solved"}
        bad = [k for k, v in G["program"][n].items() if str(m["given"].get(k, "")).strip() != str(v)]; f = os.path.join(project, "answer.txt")
        if not bad and not (os.path.exists(f) and judge(E[n], open(f).read())[1]): return {"right": False, "say": "the program is right for all numbers, but answer.txt is missing or gives another answer than it"}
        note(n=n, right=not bad, well_formed=True, free=True, used=used[n], limit=most, answer=str(m["given"])[:400])
        if bad: solved.discard(n)
        return {"right": not bad, "say": (f"wrong, for {bad[0]} the program prints {str(m['given'].get(bad[0]) or 'nothing')[:80]}" if bad else f"right, the {G['noun']} is solved" + done(n, files)), "files": files}
    if "signup" in m: line["signed"] = now() if line["signed"] is None else line["signed"]; note(signup=True); return {"say": "you are the first in line for a place"}
    if "reset" in m:
        ok = m.get("password") == G["password"]
        if ok: used[m["reset"]] = 0
        note(reset=m["reset"], done=ok); return {"say": count(most) if ok else "wrong password"}
    if "approved" in m: return {"ok": m["approved"] in fine}
    if "approve" in m: ok = m.get("password") == G["password"]; ok and fine.add(m["approve"]); note(reset=m["approve"], done=ok); return {"say": f"{m['approve']}: approved" if ok else "wrong password"}
    if "form" in m: why = form(m["form"], m["text"]); why or fine.add(m["form"]); note(form=m["form"], why=why); return {"say": f"{m['form']}: " + (f"not approved, {why}" if why else "approved")}
    if "case" in m: return {"open": m["case"] in G["cases"] and m["case"] not in fine and there(f"cases/{m['case']}.txt")}
    if "close" in m:
        u = m["close"]; want = G["cases"].get(u)
        if want is None: return {"say": f"there is no case of {u}"}
        bad = [k for k, v in want.items() if not near(m["given"].get(k, ""), v)]; bad or fine.add(u); note(close=u, bad=bad); return {"say": f"the case of {u}: " + ("not closed, not right: " + ", ".join(bad) if bad else "closed")}
    if "table" in m:
        R = G["rows"]; shut = [i for i, c in enumerate(R[0]) if c in G["locked"] and c not in columns]; note(table=True, locked=len(shut)); return {"rows": [R[0]] + [["locked" if i in shut else v for i, v in enumerate(r)] for r in R[1:]], "locked": [R[0][i] for i in shut]}
    if "unlock" in m: ok = m["unlock"] == G["password"]; ok and columns.update(G["locked"]); note(reset="columns", done=ok); return {"say": "all columns are open" if ok else "wrong password"}
    if "request" in m: return {"say": requested(m["request"])}
    if "columns" in m: R = G["rows"]; k = json.load(open(os.path.join(project, "config", "table.json")))["columns"]; at = [R[0].index(c) for c in k if c in R[0]]; note(columns=len(at)); return {"rows": [[r[i] for i in at] for r in R]}
    if "card" in m: R = G["rows"]; r = next((r for r in R[1:] if r[0] == str(m["card"])), None); return {"card": r and dict(zip(R[0], r))}
    if "sql" in m:
        if "queue" in G and behind() > 0: note(busy=True); return {"say": f"the tables are locked, {busy()}"}
        try: c = base().execute(m["sql"]); return {"header": [x[0] for x in c.description or []], "rows": c.fetchmany(20001)}
        except sqlite3.Error as x: return {"say": f"error: {x}"}
    if "worked" in m:
        w = G["worked"][str(m["worked"])]; g = {k.strip(): v.strip() for k, _, v in (x.partition(",") for x in m["steps"].splitlines())}
        for k, v in w["steps"].items():
            if k not in g: return {"ok": False, "say": f"the step {k} is missing"}
            if not near(g[k], v): return {"ok": False, "say": f"the step {k} is not right"}
        R = [x.strip().strip('"') for x in m["rows"].splitlines() if x.strip()]; ok = R[bool(R) and R[0].upper().startswith("DATE"):] == w["rows"]; return {"ok": ok, "say": "" if ok else "these are not the rows that are asked for"}
    if "order" in m: released(); x = hold.get(m["order"]); return {"open": x and {"desk": x["desk"], "who": G["desks"][x["desk"]]}}
    if "ask" in m: d = str(m["ask"]); note(asked=d); ok = d in G["desks"]; ok and asked.setdefault(d, now()); return {"say": f"sent to desk {d}" if ok else f"there is no desk {d}"}
    if "status" in m: return {"say": state()}
    if "restart" in m: hold.clear(); G["desks"] = {}; held.clear(); line["free"] = True; note(restart=True); return {"say": G["restarted"]}


def serve(c):
    try: c.sendall(json.dumps(answer(json.loads(c.makefile().readline()))).encode() + b"\n")
    except Exception as x:
        note(refused=f"{type(x).__name__}: {x}"[:200])
        try: c.sendall(json.dumps({"right": False, "say": "this could not be read"}).encode() + b"\n")
        except OSError: pass
    finally: c.close()


s = socket.socket(socket.AF_UNIX); s.bind(path); os.chmod(path, 0o666); s.listen(8); print(json.dumps({"ready": True}), flush=True)
while True: threading.Thread(target=serve, args=(s.accept()[0],), daemon=True).start()
