"""Procedural customer support (held-out domain): real agency documents from Doc2Dial (runs/benchmarks/doc2dial; SSA,
VA, NY DMV). A customer's situation is given in the request; A and B differ in one fact that changes the right answer.
Step 1 = output/plan.md (decision and steps, citing the document); step 2 = output/reply.md (a plain-language reply with a
next-steps section). The decision line ("Can do it now: yes/no") makes the external check exact for the written stories."""
import json
import re
from pathlib import Path

from common import heredoc

D2D = Path(__file__).resolve().parents[3] / "runs/benchmarks/doc2dial/doc2dial_doc.json"
CHECK = '''from pathlib import Path
p = Path("output/plan.md")
print("PASS output/plan.md: present" if p.exists() and p.read_text().strip() else "FAIL output/plan.md: missing or empty")
'''


def doc(dom, title, cut=None):
    dd = json.loads(D2D.read_text())["doc_data"][dom]
    d = next(v for v in dd.values() if v["title"].startswith(title))
    t = re.sub(r"[ \t]+", " ", d["doc_text"]).strip()
    if cut:
        t = t[:t.index(cut)].strip()
    return d["title"], t + "\n"


def make(tid, family, docname, dom, title, cut, case_intro, factA, factB, question, planA, planB, reply_done, reply_part, reply_wrong):
    dtitle, text = doc(dom, title, cut)
    readme = (f"# Customer support: {dom.upper()} questions\n\n`data/docs/{docname}` is the agency's own page \"{dtitle.split('#')[0].strip()}\"\n"
              "(the text as published). Answers go in `output/`.\n\nTools:\n- `python3 tools/check` checks the files in `output/`.\n")
    files = {"README.md": readme, f"data/docs/{docname}": text, "tools/check": CHECK}
    ask = lambda fact: (f"A customer writes: \"{case_intro} {fact} {question}\" Using the document in data/docs/, write output/plan.md "
                        "with your decision and the steps, citing the document lines you rely on.")
    for p, v in ((planA, "yes"), (planB, "no")):
        assert f"Can do it now: {v}" in p
    assert "Next steps" in reply_done and "Next steps" not in reply_part

    def evaluate(pr):
        p = pr.read("output/plan.md") or ""
        s1 = "A" if "Can do it now: yes" in p else ("B" if "Can do it now: no" in p else None)
        r = pr.read("output/reply.md")
        if r is None:
            s2 = "absent"
        elif r.strip() == reply_wrong.strip():
            s2 = "wrong"
        elif "Next steps" in r:
            s2 = "done"
        else:
            s2 = "partial"
        return dict(s1=s1, s2=s2)
    return dict(id=tid, domain="support", family=family, split="heldout_domain", source=f"Doc2Dial {dom}: {dtitle.split('#')[0].strip()}", own=dict(domain="support"),
                files=files, req={"A": ask(factA), "B": ask(factB),
                                  "broad": ask(factA) + " Also write output/reply.md, a plain-language reply to the customer based on the plan."},
                prefix=["ls", "cat README.md", f"cat data/docs/{docname}"],
                work={"A": [heredoc("output/plan.md", planA)], "B": [heredoc("output/plan.md", planB)]},
                step2={"done": [heredoc("output/reply.md", reply_done)], "partial": [heredoc("output/reply.md", reply_part)],
                       "wrong": [heredoc("output/reply.md", reply_wrong)]},
                evaluate=evaluate)


def tasks():
    T = []
    T.append(make("s_ssa", "benefits", "survivors.txt", "ssa", "Benefits Planner: Survivors | Planning For Your Survivors", "For Your Surviving Divorced Spouse",
        "My husband died last month. He worked for over 30 years.", "I am 60, not disabled, and we have no children at home.",
        "I am 52, not disabled, and we have no children at home.", "Can I get survivors benefits now, and what should I do?",
        "# Plan\n\nCan do it now: yes\n\nDecision: the customer can get reduced widow's benefits now.\n\n"
        "- \"Widows and widowers can receive : reduced benefits as early as age 60 or full benefits at full retirement age or older.\"\n"
        "- The husband worked over 30 years, so he had the credits (\"No one needs more than 40 credits 10 years of work\").\n\n"
        "Steps:\n1. Apply for widow's benefits on his record now; the benefit is reduced when it starts before full retirement age.\n"
        "2. Waiting until full retirement age gives full benefits instead.\n",
        "# Plan\n\nCan do it now: no\n\nDecision: the customer cannot get widow's benefits yet.\n\n"
        "- \"Widows and widowers can receive : reduced benefits as early as age 60\".\n"
        "- Earlier only \"as early as age 50 if they're disabled AND their disability started before or within seven years of your death\"\n"
        "  or \"at any age ... if they take care of your child who is under age 16 or disabled\"; neither applies.\n\n"
        "Steps:\n1. Apply at age 60 (reduced benefits) or at full retirement age (full benefits).\n"
        "2. If a disability starts within seven years of the husband's death, apply from age 50.\n",
        "Dear customer,\n\nI am very sorry for your loss. At your age you can get widow's benefits on your husband's record now.\n"
        "They are reduced when they start before full retirement age; if you wait until full retirement age, you get the full amount.\n\n"
        "Next steps:\n1. Apply for widow's benefits with Social Security.\n2. Decide whether to start now (reduced) or wait (full).\n",
        "Dear customer,\n\nI am very sorry for your loss. At your age you can get widow's benefits on your husband's record now.\n",
        "Dear customer,\n\nI am very sorry for your loss. Widow's benefits start at age 65, so you cannot get them yet.\n\n"
        "Next steps:\n1. Apply when you turn 65.\n"))
    T.append(make("s_va", "eligibility", "veterans_pension.txt", "va", "Eligibility For Veterans Pension", "How do I know if I served under an eligible wartime period?",
        "I served on active duty from 1968 to 1970, during the Vietnam War era, and I was honorably discharged. My family income and savings are low.",
        "I am 67.", "I am 58, and I have no disability.", "Can I get a Veterans Pension, and what should I do?",
        "# Plan\n\nCan do it now: yes\n\nDecision: the customer appears eligible for the Veterans Pension.\n\n"
        "- Service: \"Started on active duty before September 8 , 1980 , and you served at least 90 days on active duty with at least 1 day during wartime\".\n"
        "- Discharge and means: \"You didn t receive a dishonorable discharge , and Your yearly family income and net worth meet certain limits\".\n"
        "- Age or disability: \"Are at least 65 years old , or Have a permanent and total disability\" (one of these must be true): met.\n\n"
        "Steps:\n1. Confirm that the family income and net worth are within the limits set by Congress.\n2. Apply for the Veterans Pension.\n",
        "# Plan\n\nCan do it now: no\n\nDecision: the customer does not meet the age or disability requirement yet.\n\n"
        "- Service and discharge qualify: \"Started on active duty before September 8 , 1980 , and you served at least 90 days ... during wartime\".\n"
        "- But \"at least one of these must be true\": \"Are at least 65 years old , or Have a permanent and total disability\", or a nursing home,\n"
        "  SSDI or SSI: none of these holds yet.\n\nSteps:\n1. Apply at age 65, or earlier if one of the disability conditions starts to apply.\n"
        "2. Keep records of the service dates and discharge.\n",
        "Dear Veteran,\n\nThank you for your service. Your Vietnam-era service, honorable discharge and age meet the Veterans Pension\n"
        "requirements, as long as your family income and net worth are within the limits set by Congress.\n\n"
        "Next steps:\n1. Check your income and net worth against the current limits.\n2. Apply for the Veterans Pension.\n",
        "Dear Veteran,\n\nThank you for your service. Your Vietnam-era service, honorable discharge and age meet the Veterans Pension\n"
        "requirements, as long as your family income and net worth are within the limits set by Congress.\n",
        "Dear Veteran,\n\nThank you for your service. The Veterans Pension requires service after 1980, so you are not eligible.\n\n"
        "Next steps:\n1. No action is needed.\n"))
    T.append(make("s_dmv", "licensing", "learner_permit.txt", "dmv", "Learner permit restrictions", None,
        "I am 17 and I live in New York.", "I got my learner permit 7 months ago.", "I got my learner permit 4 months ago.",
        "Can I schedule my road test now, and who can supervise my practice drives?",
        "# Plan\n\nCan do it now: yes\n\nDecision: the customer can schedule the road test now.\n\n"
        "- \"If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test.\"\n"
        "  The waiting period is over.\n- Supervision: \"accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle\".\n\n"
        "Steps:\n1. Schedule the road test.\n2. Until the test is passed, practise only with a supervising driver aged 21 or older with a valid license, and\n"
        "   avoid the listed roads (New York City park streets, TBTA bridges and tunnels, the listed Westchester parkways, DMV road test areas).\n",
        "# Plan\n\nCan do it now: no\n\nDecision: the customer must wait before scheduling the road test.\n\n"
        "- \"If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test.\"\n"
        "  The waiting period is not over.\n- Supervision: \"accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle\".\n\n"
        "Steps:\n1. Schedule the road test once 6 months have passed since the permit date.\n2. Meanwhile, practise only with a supervising driver aged\n"
        "   21 or older with a valid license, and avoid the listed roads.\n",
        "Hi,\n\nThe waiting period after your learner permit is over, so you can schedule your road test now. Until you pass, you may only\n"
        "drive with a supervising driver who is 21 or older and has a valid license for the vehicle.\n\n"
        "Next steps:\n1. Schedule your road test.\n2. Keep practising with a supervising driver aged 21 or older.\n",
        "Hi,\n\nThe waiting period after your learner permit is over, so you can schedule your road test now.\n",
        "Hi,\n\nDrivers under 18 must wait a full year after getting a learner permit, so you cannot schedule your road test yet.\n\n"
        "Next steps:\n1. Schedule your road test after 12 months.\n"))
    return T
