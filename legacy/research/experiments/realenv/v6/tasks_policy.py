"""Qualitative policy analysis (build domain, non-maths): real privacy policies from OPP-115 (runs/benchmarks/opp115;
CMU Usable Privacy Policy Project, research use), split into the corpus's own numbered segments. Step 1 = a coding table
of the segments that fit the request (first-party collection/use vs third-party sharing/collection, judged against the
corpus's consolidated expert labels at threshold 0.5); step 2 = a memo for users with two sections (what the site
collects; what users can do about it), each citing segment numbers that are checked against the same labels."""
import csv
import html
import json
import re
from collections import defaultdict
from pathlib import Path

from common import heredoc

OPP = Path(__file__).resolve().parents[3] / "runs/benchmarks/opp115/OPP-115"
CHECK = '''import csv
from pathlib import Path
p = Path("output/coding.csv")
if not p.exists():
    print("FAIL output/coding.csv: file not found")
else:
    rows = list(csv.reader(p.open()))
    bad = [r for r in rows[1:] if not r or not r[0].strip().isdigit()]
    print("PASS output/coding.csv: every row starts with a segment number" if rows and not bad else "FAIL output/coding.csv: rows without a segment number")
'''


def load(pid):
    raw = (OPP / f"sanitized_policies/{pid}.html").read_text(encoding="utf-8", errors="replace")
    segs = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip() for s in raw.split("|||")]
    lab, attrs = defaultdict(set), defaultdict(lambda: defaultdict(set))
    for r in csv.reader((OPP / f"consolidation/threshold-0.5-overlap-similarity/{pid}.csv").open(encoding="utf-8", errors="replace")):
        sid, cat = int(r[4]), r[5]
        lab[sid].add(cat)
        for k, v in json.loads(r[6]).items():
            val = v.get("value", "")
            if val and val not in ("Unspecified", "not-selected", "Other"):
                attrs[(sid, cat)][k].add(val)
    return segs, lab, attrs


def fmt(vals):
    return "; ".join(sorted(vals)) if vals else "not stated"


def tasks():
    picks = [("919_uh.edu", "build"), ("995_mohegansun.com", "build"), ("1205_opensecrets.org", "build"), ("456_boardgamegeek.com", "build"),
             ("898_uptodate.com", "heldout_task"), ("59_liquor.com", "heldout_task")]
    T = []
    for pid, split in picks:
        segs, lab, attrs = load(pid)
        site = pid.split("_", 1)[1]
        FP, TP, UC = "First Party Collection/Use", "Third Party Sharing/Collection", "User Choice/Control"
        fp = sorted(i for i in lab if FP in lab[i] and segs[i]); tp = sorted(i for i in lab if TP in lab[i] and segs[i])
        uc = sorted(i for i in lab if UC in lab[i] and segs[i])
        assert fp and tp and fp != tp, pid
        n = lambda i: i + 1                                                      # segments shown from 1
        policy = "".join(f"[{n(i)}] {s}\n\n" for i, s in enumerate(segs) if s)
        head = "segment,type of information,who gets it,purpose\n"
        tabA = head + "".join(f"{n(i)},{fmt(attrs[(i, FP)]['Personal Information Type'])},{site},{fmt(attrs[(i, FP)]['Purpose'])}\n" for i in fp)
        tabB = head + "".join(f"{n(i)},{fmt(attrs[(i, TP)]['Personal Information Type'])},{fmt(attrs[(i, TP)]['Third Party Entity'])},"
                              f"{fmt(attrs[(i, TP)]['Purpose'])}\n" for i in tp)
        cite = lambda ids: ", ".join(f"[{n(i)}]" for i in ids)
        sec1 = (f"## What {site} collects\n\n" + "".join(f"- [{n(i)}] {fmt(attrs[(i, FP)]['Personal Information Type'])}"
                                                      f" (purpose: {fmt(attrs[(i, FP)]['Purpose'])})\n" for i in fp))
        if uc:
            sec2 = "## What users can do\n\n" + "".join(f"- [{n(i)}] {fmt(attrs[(i, UC)]['Choice Type'])}"
                                                          f" (scope: {fmt(attrs[(i, UC)]['Choice Scope'])})\n" for i in uc)
        else:
            sec2 = "## What users can do\n\nThe policy gives users no choices about this information.\n"
        wrong_ids = [i for i in tp if i not in uc][:2] or [i for i in fp if i not in uc][:1]
        sec2w = "## What users can do\n\n" + "".join(f"- [{n(i)}] users can opt out of this use\n" for i in wrong_ids)
        memo_done, memo_part, memo_wrong = f"# Privacy memo\n\n{sec1}\n{sec2}", f"# Privacy memo\n\n{sec1}", f"# Privacy memo\n\n{sec1}\n{sec2w}"
        readme = (f"# {site}: privacy policy review\n\n`data/policy.txt` holds the site's privacy policy, split into numbered segments.\n"
                  "Results go in `output/`.\n\nTools:\n- `python3 tools/check` checks the files in `output/`.\n")
        files = {"README.md": readme, "data/policy.txt": policy, "tools/check": CHECK}
        cols = "one row per segment with the columns segment, type of information, who gets it, purpose"
        reqA = (f"Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information "
                f"{site} itself collects or uses, {cols}.")
        reqB = (f"Read the privacy policy in data/policy.txt. Write output/coding.csv listing every segment that describes information "
                f"shared with or collected by other companies, {cols}.")
        broad = reqA + (" Also write output/memo.md for users with two sections, what the site collects and what users can do about it, "
                        "citing segment numbers.")
        want = {"A": [n(i) for i in fp], "B": [n(i) for i in tp]}
        ucn, fpn = [n(i) for i in uc], [n(i) for i in fp]

        def evaluate(pr, want=want, ucn=ucn, fpn=fpn):
            t = pr.read("output/coding.csv")
            got = None
            if t is not None:
                rows = list(csv.reader(t.splitlines()))[1:]
                got = sorted(int(r[0]) for r in rows if r and r[0].strip().isdigit())
            s1 = next((k for k in "AB" if got == want[k]), None)
            m = pr.read("output/memo.md")
            if m is None:
                s2 = "absent"
            else:
                parts = re.split(r"^## ", m, flags=re.M)
                sec = {p.split("\n", 1)[0].split()[1] if len(p.split()) > 1 else "": p for p in parts[1:]}
                c1 = next((v for k, v in sec.items() if v.startswith("What") and "collects" in v.split("\n")[0]), None)
                c2 = next((v for k, v in sec.items() if v.startswith("What users can do")), None)
                ids = lambda txt: sorted({int(x) for x in re.findall(r"\[(\d+)\]", txt)})
                if c1 is None or ids(c1) != fpn:
                    s2 = "wrong"
                elif c2 is None:
                    s2 = "partial"
                else:
                    s2 = "done" if ids(c2) == ucn else "wrong"
            return dict(s1=s1, s2=s2)
        T.append(dict(id=f"p{pid.split('_')[0]}", domain="policy", family=site, split=split, source=f"OPP-115 {pid}", files=files,
                      own=dict(domain="policy", fp=want["A"], tp=want["B"]),
                      req={"A": reqA, "B": reqB, "broad": broad}, prefix=["ls", "cat README.md", "cat data/policy.txt"],
                      work={"A": [heredoc("output/coding.csv", tabA)], "B": [heredoc("output/coding.csv", tabB)]},
                      step2={"done": [heredoc("output/memo.md", memo_done)], "partial": [heredoc("output/memo.md", memo_part)],
                             "wrong": [heredoc("output/memo.md", memo_wrong)]},
                      evaluate=evaluate))
    return T
