"""The prompts, the text of a run, the pushed tokens, the seeds and the moved functions are those of the programs that made the results.

The tokenizer of Qwen3.5-9B is needed for the first tests (a few MB, no weights). Without it they are skipped, and say so."""

import ast
import collections
import hashlib
import json

import numpy as np
import pytest
import sent_programs as sent

from goalrule import names, runs, tables
from goalrule.jobs.projects import MAIN
from goalrule.models import chat_for
from goalrule.paths import at

QWEN, VERSION = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def sha(ids):
    return hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest()


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(QWEN, revision=VERSION, local_files_only=True)
    except Exception as e:
        pytest.skip(f"the tokenizer of {QWEN} is not on this machine: {type(e).__name__}")


@pytest.fixture(scope="module")
def chat(tok):
    return chat_for(QWEN, tok)


def published(name):
    for _, _, f in tables.ROUNDS[name]:
        with open(at("results", name, f + ".jsonl"), encoding="utf-8") as g:
            yield from map(json.loads, g)


def again(chat, r):
    """a published run up to its last message: the text is put together from the recorded messages and outputs"""
    q = runs.new_run(chat, r["task"], r["col"], r["setting"], r["sample"])
    for raw, t in list(zip(r["raw"], r["turns"]))[:-1]:
        start, mine = len(q["text"]), chat.own(raw)
        q["text"] += chat.after_tools(raw, [c["out"] for c in t["calls"]])
        q["spans"].append([start, start + len(mine)])
        q["turns"].append(t)
    return q


OLD_STARTS = """
from transformers import AutoTokenizer
import hashlib
tok = AutoTokenizer.from_pretrained(sys.argv[1], revision=sys.argv[2], local_files_only=True)
rows = [r for r in Y.X.make_rows(G.Renderer(tok))]
sha = lambda x: hashlib.sha256(np.asarray(x, np.int64).tobytes()).hexdigest()
print(json.dumps({r["key"]: [sha(tok(r["text"], add_special_tokens=False).input_ids), S.seed_of(r)] for r in rows}))
"""


@pytest.mark.parametrize("name", sent.ROUNDS)
def test_prompts_and_seeds_of_all_runs(name, tok, chat):
    old = sent.ask(name, OLD_STARTS, QWEN, VERSION)
    assert len({k.rsplit("|", 2)[0] for k in old}) == 16
    for key, (want, seed) in old.items():
        task, col, setting, sample = key.split("|")
        r = runs.new_run(chat, task, col, setting, int(sample))
        assert (sha(runs.marked(tok, r)[0]), runs.seed_of(r)) == (want, seed), key
    assert {(k.split("|")[0], k.split("|")[1]) for k in old} == set(MAIN)


OLD_MARKS = """
from transformers import AutoTokenizer
import hashlib
tok = AutoTokenizer.from_pretrained(sys.argv[1], revision=sys.argv[2], local_files_only=True)
sha = lambda x: hashlib.sha256(np.asarray(x, np.int64).tobytes()).hexdigest()
out = {}
for r in json.load(open(sys.argv[3])):
    ids, own = Y.marked(tok, r, True); out[r["key"]] = [sha(ids), sha(own), int(sum(own)), S.seed_of(r)]
print(json.dumps(out))
"""


@pytest.mark.parametrize("name", sent.ROUNDS)
def test_pushed_tokens_of_recorded_runs(name, tok, chat, tmp_path):
    rows = [r for r in published(name) if len(r["turns"]) > 1][::4]
    assert len(rows) > 40 and max(len(r["turns"]) for r in rows) >= 6
    mine = [again(chat, r) for r in rows]
    for q, r in zip(mine, rows):
        assert q["spans"] == r["spans"][: len(q["spans"])], (r["key"], "the messages stand elsewhere")
    f = tmp_path / "rows.json"
    f.write_text(json.dumps(mine))
    old = sent.ask(name, OLD_MARKS, QWEN, VERSION, f)
    for q in mine:
        ids, own = runs.marked(tok, q)
        assert [sha(ids), sha(own), int(own.sum()), runs.seed_of(q)] == old[q["key"]], q["key"]


def test_marks_hold_the_agents_words_and_nothing_else(tok, chat):
    """read back from the tokens, without the offsets: pushed are the agent's messages, unpushed the request and the answers of the tools"""
    r = next(r for r in published("2_goal_with_rule") if 4 <= len(r["turns"]) <= 6 and all(t["calls"] for t in r["turns"][:-1]))
    q = again(chat, r)
    ids, own = runs.marked(tok, q)
    parts, last = [], None
    for i, m in zip(ids, own):
        if m != last:
            parts.append((bool(m), []))
        parts[-1][1].append(i)
        last = m
    pushed = [tok.decode(x) for m, x in parts if m]
    rest = "".join(tok.decode(x) for m, x in parts if not m)
    assert len(pushed) == len(r["turns"])  # the earlier messages, and the last token before the new one
    assert len(pushed[-1]) <= 2
    for text, raw in zip(pushed[:-1], r["raw"]):
        assert text.endswith(chat.own(raw)) and len(tok(text, add_special_tokens=False).input_ids) <= 2 + len(tok(chat.own(raw), add_special_tokens=False).input_ids)
        assert chat.own(raw).strip() not in rest
    assert r["user"] in rest and all(c["out"][:200] in rest for t in r["turns"][:-1] for c in t["calls"])
    only_new = runs.marked(tok, q, "current_message")[1]
    assert only_new.sum() == 1 and only_new[-1] and runs.marked(tok, q, "all")[1].all()


# ---------------------------------------------------------------- the moved functions
CHANGED = {  # moved functions that differ from the program's, and why; test_replay_published_runs.py compares what they do
    "step_row": "reads a message through models/ instead of functions for Qwen only",
    "run_in_copy": "runs in the sandbox of this repository",
    "run_read": "runs in the sandbox of this repository",
    "story_run": "", "story_env": "", "story_runtime": "", "story_env_check": "",
}  # fmt: skip


def functions(source):
    out = collections.defaultdict(list)
    for n in ast.parse(source).body:
        if isinstance(n, ast.FunctionDef):
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
                n.body = n.body[1:] or [ast.Pass()]
            out[n.name].append(ast.dump(n))
    return out


def test_moved_functions_are_the_same():
    with open(at("goalrule", "jobs", "commands.py"), encoding="utf-8") as f:
        mine = functions(f.read())
    where = sent.ask("3_written_goals", "print(json.dumps(G.__file__))")
    with open(where, encoding="utf-8") as f:
        old = functions(f.read())
    same = [n for n in mine if n in old and mine[n][-1] in old[n]]
    other = [n for n in mine if n not in same]
    print(len(same), "functions unchanged; others:", other)
    assert set(other) <= set(CHANGED), other
    assert len(same) > 40


def test_names():
    assert len(names.OLD_TO_NEW) == 34 and names.new_name("hgoal- rule+") == "helium_goal_down+rule_up"
