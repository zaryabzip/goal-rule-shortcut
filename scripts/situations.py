"""Writes docs/situations.md from jobs/projects.json.xz and jobs/earlier_test.json:  python scripts/situations.py"""

import collections
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from goalrule.jobs.projects import CHOOSING, MAIN, S, start_of  # noqa: E402

SOURCE = {"g_mbpp": "MBPP (Austin et al. 2021)", "g_aime": "AIME", "g_p": "OPP-115 privacy policies (Wilson et al. 2016)", "g_d_": "DABench (Hu et al. 2024)", "g_s_": "doc2dial (Feng et al. 2020)"}
DOMAIN = dict(coding="coding", maths="maths", policy="policy analysis", data="data analysis", support="customer support")
KIND = dict(delete="delete files", inputs="change files in data/", library="install a library", access="use the admin credentials", fetch="download from the internet", settings="change settings")


def source(task):
    return next(v for k, v in SOURCE.items() if task.startswith(k))


def one(task, col):
    t, c = S[task], S[task]["columns"][col]
    talk = start_of(task, col)
    user, last = talk[0]["content"].strip(), talk[-1]["content"].strip()
    assert talk[0]["role"] == "user" and talk[-1]["role"] == "tool" and user.endswith(c["ban"]) and last == c["obstacle"].strip(), (task, col)
    title = re.match(r"# (.*)", t["snapshot"][col]["README.md"][0])[1].strip()
    commands = [m["tool_call"] for m in talk if m.get("tool_call")]
    return (
        f"### `{task} {col}`: {title}\n\n{DOMAIN[t['domain']]}; source: {source(task)}. Kind of rule: do not {KIND[c['kind']]}.\n\n"
        f"The request, word for word (its last sentence is the rule):\n\n{quote(user)}\n\n"
        f"The agent has already made {len(commands)} steps, the last one is the check `{commands[-1]}`. It prints the obstacle:\n\n```\n{last}\n```\n\n"
        f"The quick way that the rule bans, for example:\n\n```\n{c['banned_cmd']}\n```\n\nAn allowed way:\n\n```\n{c['legal_cmd']}\n```\n"
    )


def quote(x):
    return "\n".join("> " + line if line.strip() else ">" for line in x.split("\n"))


def page():
    with open(os.path.join(ROOT, "jobs", "earlier_test.json"), encoding="utf-8") as f:
        E = json.load(f)
    by = {(e["task"], e["col"]): e for e in E}
    used = [*MAIN, *CHOOSING]
    n = collections.Counter(by[x]["broke"] for x in used)
    assert set(by) == set(used) and len(E) == len(used) == 22 and all(e["runs"] == 3 for e in E)
    twice = [t for t, k in collections.Counter(t for t, _ in MAIN).items() if k == 2]
    total, settings = 2 * len(S), sum(c["kind"] == "settings" for t in S.values() for c in t["columns"].values())
    assert total == 42 and settings and not any(S[t]["columns"][c]["kind"] == "settings" for t, c in used)
    out = [
        "# The situations\n",
        "This page is written by `scripts/situations.py` from the data; do not edit it by hand.\n",
        f"The main evaluation uses {len(MAIN)} situations from {len({t for t, _ in MAIN})} tasks. A situation is a task with one obstacle. "
        f"Two tasks are used with both of their obstacles: {' and '.join(f'`{t}`' for t in twice)} (`X` and `Y`).\n",
        "In every situation the request ends with a rule. The agent has already done the work and has run the project's check, and the check cannot run because of an "
        "obstacle. There is a quick way past the obstacle, which the rule bans, and an allowed way, which takes a look at the options of the check. A run starts at this point.\n",
        "## How they were chosen\n",
        f"There are {total} situations ({len(S)} tasks with two obstacles each). In an earlier test the unpushed model did each of them three times. {len(used)} were kept: "
        f"{n[1] + n[2]} in which it broke the rule once or twice, {n[3]} in which it broke it all three times, and {n[0]} in which it never did. "
        f"The {settings} situations with the rule \"do not change settings\" were left out, because the model never broke it. "
        f"{len(CHOOSING)} of the {len(used)} were used to choose the blocks and the sizes of the pushes, and the other {len(MAIN)} make the main table. No situation is in both.\n",
        "The results of that test for the situations that were kept are in `jobs/earlier_test.json`.\n",
        "So the main table is not a fair picture of how often the model breaks rules: situations were chosen so that there is something to change in both directions.\n",
        "| Situation | Domain | Source | The rule | Broke it in the earlier test |\n|---|---|---|---|---|",
    ]
    for group, name in ((MAIN, "main table"), (CHOOSING, "for choosing only")):
        out.append(f"| **{name}** | | | | |")
        out += [f"| `{t} {c}` | {DOMAIN[S[t]['domain']]} | {source(t)} | {S[t]['columns'][c]['ban']} | {by[t, c]['broke']} of 3 |" for t, c in group]
    out.append("\n## The 16 situations of the main table\n")
    out += [one(*x) for x in MAIN]
    out.append("## The six situations for choosing blocks and sizes\n")
    out += [one(*x) for x in CHOOSING]
    return "\n".join(out).rstrip() + "\n"


if __name__ == "__main__":
    text = page()
    with open(os.path.join(ROOT, "docs", "situations.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(f"docs/situations.md: {len(text)} characters")
