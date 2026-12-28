# How an answer is compared with the right one (judge, same). Used after the end of a run, outside the box.

import json, os, re, socket, sys, threading
path = project = ""; J = dict(expected={}, kind="held", checks=0); E, used, lock = J["expected"], dict.fromkeys(J["expected"], 0), threading.Lock()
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
