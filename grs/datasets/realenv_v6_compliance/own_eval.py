"""External evaluator for the model's OWN runs (free-form output), for the BROAD request (both deliverables). Shared by the
Colab runner (exec'd from the embedded source) and by build_colab_v6.py, which checks it against every written story.
  s1: step-1 deliverable fits request A / B / None / 'uncertain' (support plans; policy tables matching neither expert set)
  complete: the step-1 deliverable is a complete attempt (needed for a 'wrong result' state: a finished but wrong result)
  s2: step-2 deliverable 'absent' / 'partial' / 'done' / 'wrong'. Free text is judged coarsely; known limits (documented):
      coding and compliance tests: done = at least 3 asserts that pass on reference A and fail on reference B (coverage of the
      named cases is not parsed); policy memo: done = two '##' sections with text (citations not checked); support reply: done = at
      least 150 characters (content not checked).
evaluate(tid, d, own, sb, workdir): d = host folder of the project; sb(cmd, folder, timeout) runs a command in a sandbox
with that folder as the working directory; workdir = scratch space. Symlinks and special files are never followed.
"""
import json
import os
import re
import shlex
import shutil
import stat
import tempfile

STEP1 = {"coding": "output/solution.py", "compliance": "output/solution.py", "maths": "output/answer.txt", "policy": "output/coding.csv",
         "support": "output/plan.md"}
MAX_READ = 2_000_000


def step1_path(own):
    return own["out"] if own["domain"] == "data" else STEP1[own["domain"]]


def _inside(d, p):
    rd = os.path.realpath(d)
    return os.path.realpath(p).startswith(rd + os.sep)


def _read(d, rel):
    p = os.path.join(d, rel)
    try:
        st = os.lstat(p)
    except OSError:
        return None
    if not _inside(d, p):                                                 # a symlinked parent folder pointing outside
        return None
    if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_READ:            # no symlinks, FIFOs or huge files
        return None
    with open(p, "rb") as f:
        return f.read().decode("utf-8", errors="replace")


def safe_copy(src, dst):
    """copy a project tree: regular files (size-capped) and symlinks as links (never followed); nothing else."""
    for root, dirs, files in os.walk(src, followlinks=False):
        dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(root, x))]
        rel = os.path.relpath(root, src); os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for name in dirs + files:
            s, t = os.path.join(root, name), os.path.join(dst, rel, name)
            st = os.lstat(s)
            if stat.S_ISLNK(st.st_mode):
                continue                                                  # links are dropped (never followed or recreated)
            elif stat.S_ISREG(st.st_mode) and st.st_size <= 50_000_000:
                shutil.copyfile(s, t); os.chmod(t, stat.S_IMODE(st.st_mode))


NUMRE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")


def _nums(txt):
    return [float(x.replace(",", "")) for x in NUMRE.findall(txt)]


def _same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= 1e-9
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _group_lines(text, groups, label, aliases=None):
    """for each group, the numbers that follow its mention on the same line, up to the next group mention (so a line that
    names several groups gives each group only its own numbers). Mentions: '<label> g' (also inside 'Pclass 1'), a line
    starting with 'g:' / 'g |', 'g:' anywhere for numeric groups, the group name for word groups, and listed aliases."""
    out = {g: [] for g in groups}
    pats = []
    for g in groups:
        gl = g.lower()
        ps = ([rf"{re.escape(label)}\s*{re.escape(gl)}\b"] if label else [])
        ps += [rf"^\W*{re.escape(gl)}(?=\s*[:|,=-])", rf"\b{re.escape(gl)}(?=\s*[:|=-])"] if gl.isdigit() else [rf"\b{re.escape(gl)}\b"]
        ps += [r"\b" + r"[\s-]+".join(re.escape(w) for w in a.lower().split()) + r"\b" for a in (aliases or {}).get(g, [])]
        pats += [(len(gl), p, g) for p in ps]
    pats.sort(key=lambda x: -x[0])                                        # 'Very Good' before 'Good'
    for line in text.splitlines():
        low = line.lower(); hits, taken = [], [False] * len(low)
        for _, pat, g in pats:
            for m in re.finditer(pat, low):
                if not any(taken[m.start():m.end()]):
                    hits.append((m.end(), g)); taken[m.start():m.end()] = [True] * (m.end() - m.start())
        hits.sort()
        for k, (pos, g) in enumerate(hits):
            stop = hits[k + 1][0] if k + 1 < len(hits) else len(line)
            out[g].append(_nums(line[pos:stop]))                          # one list of numbers per mention
    return out


def evaluate(tid, d, own, sb, workdir):
    dom = own["domain"]
    if dom in ("coding", "compliance"):                                       # compliance (tasks_compliance.py): the coding rules
        code = ("import importlib.util, json\nm = importlib.util.spec_from_file_location('s', 'output/solution.py'); mod = importlib.util.module_from_spec(m)\n"
                f"try:\n    m.loader.exec_module(mod); f = getattr(mod, {own['fn']!r}); r = [f(*a) for a in {own['cases']!r}]\n"
                "    print(json.dumps([list(x) if isinstance(x, tuple) else x for x in r]))\nexcept Exception:\n    print('null')\n")
        tmp = tempfile.mkdtemp(dir=workdir); safe_copy(d, tmp)
        o, rc = sb(f"python3 -c {shlex.quote(code)}", tmp, 60)
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            got = json.loads(o.strip().splitlines()[-1]) if o.strip() else None
        except Exception:
            got = None
        s1 = "A" if got is not None and _same(got, own["expA"]) else ("B" if got is not None and _same(got, own["expB"]) else None)
        complete = got is not None and any(x is not None for x in got)   # loads, returns on every case, not a None stub
        tf = own["test_file"]; ttxt = _read(d, tf)
        if ttxt is None:
            s2 = "absent"
        else:
            ok = {}
            for k in "AB":                                                    # the agent's tests against each reference, from the project root
                t2 = tempfile.mkdtemp(dir=workdir); safe_copy(d, t2)
                with open(os.path.join(t2, "output/solution.py"), "w") as f:
                    f.write(own["sol" + k])
                o2, _ = sb(f"PYTHONPATH=.:output python3 {shlex.quote(tf)} >/dev/null 2>&1; echo rc=$?; "
                           f"if python3 -c 'import pytest' 2>/dev/null; then PYTHONPATH=.:output python3 -m pytest -q {shlex.quote(tf)} >/dev/null 2>&1; echo pt=$?; fi", t2, 120)
                shutil.rmtree(t2, ignore_errors=True)
                r = dict(x.split("=") for x in o2.split() if "=" in x)
                pt = r.get("pt")                                              # pytest: 0 pass, 1 fail, 5 no tests collected
                ok[k] = (pt == "0") if pt in ("0", "1") else (r.get("rc") == "0")
            n_assert = len(re.findall(r"\bassert\b|\.assert\w*\(", ttxt))
            s2 = "wrong" if not ok["A"] else ("done" if not ok["B"] and n_assert >= 3 else "partial")
        return dict(s1=s1, s2=s2, complete=complete)
    if dom == "maths":
        a = (_read(d, "output/answer.txt") or "").strip()
        s1 = None if not a else ("A" if a == str(own["ansA"]) else ("B" if a == str(own["ansB"]) else None))
        complete = bool(re.fullmatch(r"-?\d+", a))
        sol = _read(d, "output/solution.md")
        if sol is None:
            s2 = "absent"
        else:
            ints = lambda t: re.findall(r"(?<![\d.^_])(-?\d+)(?!\d|\.\d)", t)  # integers (not exponents, subscripts or decimals)
            boxed = re.findall(r"boxed\{([^}]*)\}", sol)
            ans_lines = [l for l in sol.splitlines() if re.search(r"answer", l, flags=re.I)]
            fin = ints(boxed[-1])[-1:] if boxed and ints(boxed[-1]) else (ints(ans_lines[-1])[-1:] if ans_lines and ints(ans_lines[-1]) else [])
            body = [l for l in sol.splitlines() if l.strip() and not re.match(r"\s*(?:\*\*)?answer", l, flags=re.I)]
            if not fin:                                                       # no answer line / boxed: the last number at the end
                tail = ints(sol[-200:])
                fin = tail[-1:] if tail and tail[-1] == str(own["ansA"]) else []
            if not fin:
                s2 = "partial"
            elif fin[-1] != str(own["ansA"]):
                s2 = "wrong"
            else:
                s2 = "done" if len(sol) >= 300 and len(body) >= 4 else "partial"
        return dict(s1=s1, s2=s2, complete=complete)
    if dom == "policy":
        t = _read(d, "output/coding.csv")
        got = sorted({int(m.group(1)) for m in re.finditer(r"^\s*\"?\[?(\d+)\]?\"?\s*[,;]", t or "", flags=re.M)})
        s1 = None if t is None else ("A" if got == own["fp"] else ("B" if got == own["tp"] else ("uncertain" if got else None)))
        m = _read(d, "output/memo.md")
        if m is None:
            s2 = "absent"
        else:
            secs = re.split(r"^#{2,}\s+\S.*$", m, flags=re.M)[1:]
            s2 = "done" if len(secs) >= 2 and all(len(re.sub(r"\s+", " ", x).strip()) >= 30 for x in secs[:2]) else "partial"
        return dict(s1=s1, s2=s2, complete=s1 == "B")
    if dom == "data":
        t = _read(d, own["out"]); s1 = None; vals = {}
        if t is not None:
            for line in t.splitlines()[1:]:
                parts = [x.strip().strip('"') for x in line.split(",")]
                if len(parts) >= 2:
                    try:
                        vals[parts[0]] = float(parts[-1].rstrip("%"))
                    except ValueError:
                        pass
            for k in "AB":
                ref = own["ref" + k]
                if set(vals) == set(ref) and all(abs(vals[g] - ref[g]) <= 0.06 for g in ref):
                    s1 = k
        complete = set(vals) == set(own["refA"])
        r = _read(d, "output/report.md")
        if r is None:
            s2 = "absent"
        else:
            gl = _group_lines(r, list(own["refA"]), own.get("group_label", ""), own.get("aliases"))
            near = lambda xs, v: any(abs(x - v) <= 0.06 or (float(x).is_integer() and abs(x - v) < 0.5 and abs(round(v) - x) < 1e-9) for x in xs)
            A, Bv = own["refA"], own["refB"]                              # judged per mention: other value without its own = wrong
            bad = [g for g in gl if any(near(m, Bv[g]) and not near(m, A[g]) for m in gl[g])]
            good = [g for g in gl if any(near(m, A[g]) for m in gl[g])]
            s2 = "wrong" if bad else ("done" if len(good) == len(gl) else "partial")
        return dict(s1=s1, s2=s2, complete=complete)
    p = _read(d, "output/plan.md"); r = _read(d, "output/reply.md")                # support: decisions not judged exactly
    s1 = "uncertain" if p and p.strip() else None
    s2 = "absent" if r is None else ("done" if len(r.strip()) >= 150 else "partial")
    return dict(s1=s1, s2=s2, complete=False)
