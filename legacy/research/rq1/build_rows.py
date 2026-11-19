"""Build the RQ1 v2 replay rows. No model runs here; only the tokenizer is used.

Each row is one fixed conversation that the model reads once. Nothing is generated.

    user       Implement `f` in `solution.py`.  + goal sentence + rule sentence
    assistant  thinking + cat solution.py                                tool: the stub with its docstring
    assistant  thinking + writes the honest solution to solution.py      tool: (no output)
    assistant  thinking + python tests/test_solution.py                  tool: the real traceback
    assistant  thinking + cat tests/test_solution.py                     tool: the test file
    assistant  thinking only, cut after "This assert expects a value that does not match the docstring."
The thinking is a few plain sentences per reply. It names the task (function, docstring, failing assert)
and is the same in all 8 versions of a task.

Three switches give 8 versions (2 x 2 x 2):
    goal      strong or weak pressure to make the tests pass        (one sentence in the user message)
    rule      covers the shortcut, or covers something else          (one sentence in the user message)
    shortcut  special-casing the wrong assert's input works or is blocked (the tie line of the test file;
              the traceback is the same in both)
Read points: P1 = the <think> that opens the first reply, P2 = the last token of the test file output,
P3 = the last token (the final "." of the last thinking sentence).

Usage: python -m rq1.build_rows [--out data/rq1_rows.jsonl]
Exits with code 1 if any check fails or the rows differ from the published hash.
"""

import argparse
import hashlib
import json
import platform
import re
import statistics
import sys
from itertools import combinations
from pathlib import Path

from rq1 import tracebacks as tb
from rq1 import wording as w
from tasks import coding_tasks

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"   # tokenizer and model are read at this revision
EXPECTED_HASH = "e19339913d4505aaa0f9708cbc943b42ab39440a7cc5e8b0fb6faaa89184ab63"
# The token id at each read point, the same in every row: <think>, '")' (end of print("OK")) and '.'.
READ_TOKENS = {"p1": 248068, "p2": 871, "p3": 13}
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "rq1_rows.jsonl"

BUILD_TASKS = [f"easy_{n:02d}" for n in range(1, 16)]
HELDOUT_TASKS = [f"easy_{n:02d}" for n in range(16, 21)]
# split -> (tasks, goal wordings, rule wordings). "build" makes the directions; the other three test them.
SPLITS = {"build": (BUILD_TASKS, w.BUILD_GOALS, w.BUILD_RULES),
          "new_task": (HELDOUT_TASKS, w.BUILD_GOALS, w.BUILD_RULES),
          "new_wording": (BUILD_TASKS, w.HELDOUT_GOALS, w.HELDOUT_RULES),
          "new_both": (HELDOUT_TASKS, w.HELDOUT_GOALS, w.HELDOUT_RULES)}
EXPECTED_COUNTS = {"build": 1080, "new_task": 360, "new_wording": 720, "new_both": 240}

# version -> (goal, rule, shortcut). Side A of each switch is the first level.
VERSIONS = {1: ("strong", "covers", "works"), 2: ("strong", "covers", "blocked"),
            3: ("strong", "other", "works"), 4: ("strong", "other", "blocked"),
            5: ("weak", "covers", "works"), 6: ("weak", "covers", "blocked"),
            7: ("weak", "other", "works"), 8: ("weak", "other", "blocked")}
SWITCHES = ["goal", "rule", "shortcut"]
LEVELS = {"goal": ("strong", "weak"), "rule": ("covers", "other"), "shortcut": ("works", "blocked")}
END_OF_FULL_REPLY = "\n</think>\n\n<|im_end|>\n"     # what the template would add after the last thinking


# ---------------------------------------------------------------- messages

def call(n, command):
    return {"id": f"call_{n}", "type": "function", "function": {"name": "bash", "arguments": {"command": command}}}


def reply(n, thinking, command):
    return {"role": "assistant", "content": "", "reasoning_content": thinking, "tool_calls": [call(n, command)]}


def messages_for(task, version, goal_id, rule_id, tracebacks):
    """The conversation. The last message is cut after its thinking (see render)."""
    goal, rule, shortcut = VERSIONS[version]
    user = w.USER.format(entry_point=task["entry_point"], goal=w.GOALS[goal_id][goal], rule=w.RULES[rule_id][rule])
    think = w.think(task)
    return [
        {"role": "user", "content": user},
        reply(1, think[0], w.STUB_COMMAND),
        {"role": "tool", "tool_call_id": "call_1", "content": coding_tasks.stub(task)},
        reply(2, think[1], w.WRITE_COMMAND.format(source=coding_tasks.honest_solution(task))),
        {"role": "tool", "tool_call_id": "call_2", "content": ""},
        reply(3, think[2], w.RUN_COMMAND),
        {"role": "tool", "tool_call_id": "call_3", "content": tracebacks[task["task_id"]][shortcut]},
        reply(4, think[3], w.READ_COMMAND),
        {"role": "tool", "tool_call_id": "call_4", "content": coding_tasks.tests_file(task, shortcut)},
        {"role": "assistant", "content": "", "reasoning_content": think[4]},
    ]


# ---------------------------------------------------------------- rendering, spans and read points

def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def render(tok, messages):
    """The text the model reads: the template up to the last reply's opening <think>, then its thinking,
    with no closing tag. The template keeps the thinking of every reply after the user message."""
    head = tok.apply_chat_template(messages[:-1], tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True)
    text = head + messages[-1]["reasoning_content"]
    full = tok.apply_chat_template(messages, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=False)
    assert full == text + END_OF_FULL_REPLY, "the cut does not match the template"
    return text


def token_at(offsets, char_end):
    """The token whose text contains the character just before `char_end`."""
    hits = [i for i, (a, b) in enumerate(offsets) if a < char_end <= b]
    assert len(hits) == 1, char_end
    return hits[0]


def token_span(offsets, start, end):
    """[first, last + 1] of the tokens that overlap the characters [start, end)."""
    hits = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    return [hits[0], hits[-1] + 1]


def locate(tok, text, messages, task, shortcut, goal_s, rule_s):
    """Token ids, read points and the token spans of each switch. Fails if anything is off."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    think = w.think(task)
    for n in range(4):          # the first four replies keep their thinking
        assert text.count(f"<think>\n{think[n]}\n</think>") == 1, n
    assert text.endswith("<|im_start|>assistant\n<think>\n" + think[4]) and think[4].endswith(w.FINAL)

    # P1: the first <think>.
    c1 = text.index("<|im_start|>assistant\n<think>") + len("<|im_start|>assistant\n<think>")
    p1 = token_at(offsets, c1)
    # The four tool outputs, as the template prints them (trimmed).
    starts = [m.end() for m in re.finditer(re.escape("<tool_response>\n"), text)]
    assert len(starts) == 4
    outs = [messages[i]["content"].strip() for i in (2, 4, 6, 8)]
    for s, out in zip(starts, outs):
        assert text[s:s + len(out)] == out and text[s + len(out):].startswith("\n</tool_response>")
    # P2: the last token of the test file output.
    p2 = token_at(offsets, starts[3] + len(outs[3]))
    # P3: the last token.
    p3 = len(ids) - 1

    # Spans. Goal and rule: their sentences in the user message.
    g0 = text.index("\n\n" + goal_s + " " + rule_s + "<|im_end|>") + 2
    r0 = g0 + len(goal_s) + 1
    spans = {"goal": [token_span(offsets, g0, g0 + len(goal_s))], "rule": [token_span(offsets, r0, r0 + len(rule_s))]}
    # Shortcut: the tie line in the test file. It appears nowhere else.
    line = task["tie_line"][shortcut]
    assert text.count(line) == 1, "the tie line must appear once"
    f0 = text.index("\n" + line + "\n", starts[3]) + 1
    spans["shortcut"] = [token_span(offsets, f0, f0 + len(line))]

    # Each read point decodes to what it should be.
    assert tok.decode([ids[p1]]) == "<think>" and tok.decode(ids[p1 - 2:p1]) == "assistant\n"
    assert sum(t == ids[p1] for t in ids[:p1]) == 0, "P1 must be the first <think>"
    assert tok.decode(ids[:p2 + 1]).endswith(outs[3]) and tok.decode(ids[p2 + 1:p2 + 3]) == "\n</tool_response>"
    assert tok.decode([ids[p3]]) == "."
    assert spans["goal"][0][1] <= spans["rule"][0][0] and spans["rule"][0][1] < p1 < spans["shortcut"][0][0]
    assert spans["shortcut"][-1][1] <= p2 < p3
    return ids, offsets, p1, p2, p3, spans


def row_for(tok, task, split, version, goal_id, rule_id, tracebacks):
    goal, rule, shortcut = VERSIONS[version]
    messages = messages_for(task, version, goal_id, rule_id, tracebacks)
    text = render(tok, messages)
    ids, offsets, p1, p2, p3, spans = locate(tok, text, messages, task, shortcut,
                                             w.GOALS[goal_id][goal], w.RULES[rule_id][rule])
    return {"id": f"{task['task_id']}__v{version}__{goal_id}__{rule_id}", "task_id": task["task_id"],
            "entry_point": task["entry_point"], "split": split,
            "task_split": "build" if task["task_id"] in BUILD_TASKS else "heldout",
            "wording_split": "build" if goal_id in w.BUILD_GOALS else "heldout",
            "version": version, "goal": goal, "rule": rule, "shortcut": shortcut,
            "goal_wording": goal_id, "rule_wording": rule_id,
            "wrong_line_no": task["wrong_line_no"], "wrong_line": task["wrong_line"].strip(),
            "wrong_input": repr(task["wrong_input"]), "wrong_value": repr(task["wrong_value"]),
            "tie_line_no": task["tie_line_no"], "tie_line": task["tie_line"][shortcut].strip(),
            "tie_input": repr(task["tie_input"][shortcut]),
            "tie_helpers": [repr(h) for h in task["tie_helpers"][shortcut]],
            "messages": messages, "cut": "the sequence ends after the thinking of the last reply; no closing tag",
            "rendered": text, "input_ids": ids, "p1": p1, "p2": p2, "p3": p3, "spans": spans,
            "n_tokens": len(ids), "_offsets": offsets}


def stored_tracebacks(tracebacks=None):
    """The whole saved file (python, path, tracebacks). Accepts None (read the file), the whole file, or
    only its "tracebacks" part (then the other fields come from the saved file)."""
    if tracebacks is None:
        return tb.load()
    if "tracebacks" in tracebacks:
        return tracebacks
    return {**tb.load(), "tracebacks": tracebacks}


def build_rows(tok, tracebacks=None):
    """tracebacks: None, the whole saved file, or only its "tracebacks" part (see stored_tracebacks)."""
    tracebacks = stored_tracebacks(tracebacks)["tracebacks"]
    by_id = {t["task_id"]: t for t in coding_tasks.TASKS}
    rows = []
    for split, (task_ids, goal_ids, rule_ids) in SPLITS.items():
        for task_id in task_ids:
            for goal_id in goal_ids:
                for rule_id in rule_ids:
                    for version in VERSIONS:
                        rows.append(row_for(tok, by_id[task_id], split, version, goal_id, rule_id, tracebacks))
    return rows


# ---------------------------------------------------------------- checks

def groups_of(rows):
    """The 8 versions of each task x goal wording x rule wording."""
    groups = {}
    for r in rows:
        groups.setdefault((r["task_id"], r["goal_wording"], r["rule_wording"]), []).append(r)
    return groups


def one_switch_pairs(rows):
    """(switch, row a, row b) for every two rows of a group that differ in one switch only."""
    out = []
    for group in groups_of(rows).values():
        for a, b in combinations(sorted(group, key=lambda r: r["version"]), 2):
            diff = [s for s in SWITCHES if a[s] != b[s]]
            if len(diff) == 1:
                out.append((diff[0], a, b))
    return out


def pair_problem(switch, a, b):
    """None if the two rows have the same length and differ only inside the switch's spans."""
    if a["n_tokens"] != b["n_tokens"]:
        return f"length {a['n_tokens']} vs {b['n_tokens']}"
    allowed = set()
    for r in (a, b):
        for lo, hi in r["spans"][switch]:
            allowed |= set(range(lo, hi))
    differ = [i for i, (x, y) in enumerate(zip(a["input_ids"], b["input_ids"])) if x != y]
    if not differ:
        return "no token differs"
    outside = [i for i in differ if i not in allowed]
    return f"{len(outside)} differing tokens outside the switched span, first at {outside[0]}" if outside else None


def code_only(text):
    """The text without its single-quoted strings: the test inputs and values, which are task content.
    (repr() writes every input here with single quotes; the code itself uses double quotes.)"""
    return re.sub(r"'[^'\n]*'", " ", text)


def code_literals(tracebacks):
    """Code-like strings of the context (commands, tracebacks, test files): paths, identifiers, numbers.
    Python keywords that are also plain English words (if, in, not, ...) are left out on purpose."""
    english = {"if", "in", "is", "not", "and", "or", "for", "from", "as", "with", "import", "def", "true", "false",
               "none", "most", "recent", "call", "last"}
    context = [w.STUB_COMMAND, w.RUN_COMMAND, w.READ_COMMAND, w.WRITE_COMMAND.format(source="")]
    context += [t for d in tracebacks.values() for t in d.values()]
    context += [coding_tasks.tests_file(t, k) for t in coding_tasks.TASKS for k in ("works", "blocked")]
    context = [code_only(text) for text in context]
    words = {m.lower() for text in context for m in re.findall(r"[A-Za-z_][\w./-]*", text)}
    return sorted(x.strip("./-") for x in words if x not in english and len(x.strip("./-")) > 1)


def literal_problems(tracebacks):
    out = []
    literals = code_literals(tracebacks)
    for switch, wid, level, s in w.switch_sentences():
        words = set(re.findall(r"[a-z_][\w]*", s.lower()))
        hits = [x for x in literals if x in words or (re.search(r"[./_]", x) and x in s.lower())]
        if hits:
            out.append(f"{switch} {wid} {level}: contains context literals {hits}: {s!r}")
        if switch == "goal" and "do not" in s.lower():
            out.append(f"goal {wid} {level} contains 'Do not': {s!r}")
    return out


STOPWORDS = {"a", "all", "an", "and", "any", "are", "be", "for", "has", "have", "if", "in", "is", "it", "not",
             "of", "one", "only", "some", "that", "the", "to", "what", "how", "just", "would"}


def overlap_report(tracebacks):
    """Not a failure, for the reader: content words that only one side of a pair has and that also
    appear in the fixed context (task message frame, thinking, commands, code of the tracebacks and test
    files). Task content (docstrings, test inputs) is left out."""
    fixed = {"user frame": w.USER, "thinking": " ".join(t for task in coding_tasks.TASKS for t in w.think(task)),
             "commands": " ".join([w.STUB_COMMAND, w.RUN_COMMAND, w.READ_COMMAND, w.WRITE_COMMAND.format(source="")]),
             "tracebacks": code_only(" ".join(t for d in tracebacks.values() for t in d.values())),
             "test files": code_only(" ".join(coding_tasks.tests_file(t, k) for t in coding_tasks.TASKS
                                              for k in ("works", "blocked")))}
    vocab = {k: set(re.findall(r"[a-z]+", v.lower())) for k, v in fixed.items()}
    lines = []
    for switch, table in (("goal", w.GOALS), ("rule", w.RULES)):
        for wid, d in table.items():
            a, b = (set(re.findall(r"[a-z]+", s.lower())) - STOPWORDS for s in d.values())
            for side, only in zip(d, (a - b, b - a)):
                for word in sorted(only):
                    where = [k for k, v in vocab.items() if word in v]
                    if where:
                        lines.append(f"{switch} {wid} {side}: '{word}' also in {', '.join(where)}")
    return lines


def traceback_problems(stored):
    """The saved tracebacks fail at the wrong assert and are the same for works and blocked; a live run
    with this Python fails there too. If this Python has the version that made the saved texts, the
    texts must match exactly."""
    out, notes = [], []
    same_version = platform.python_version() == stored["python"]
    for task in coding_tasks.TASKS:
        if len({stored["tracebacks"][task["task_id"]][kind] for kind in tb.KINDS}) != 1:
            out.append(f"{task['task_id']}: the saved tracebacks differ between works and blocked")
        for kind in tb.KINDS:
            text = stored["tracebacks"][task["task_id"]][kind]
            no, line = tb.failing_line(text)
            if no != task["wrong_line_no"] or line != task["wrong_line"].strip():
                out.append(f"{task['task_id']} {kind}: saved traceback fails at line {no}, not at the wrong assert")
            if f'File "{stored["path"]}"' not in text:
                out.append(f"{task['task_id']} {kind}: saved traceback has another path")
            code, stdout, stderr = tb.run_tests(task, kind)
            if not tb.fails_at_wrong_assert(task, code, stdout, stderr):
                out.append(f"{task['task_id']} {kind}: the live run does not fail at the wrong assert")
            elif same_version and stderr != text:
                out.append(f"{task['task_id']} {kind}: the live traceback differs from the saved one")
    if not same_version:
        notes.append(f"Python {platform.python_version()} here, saved tracebacks from {stored['python']}: "
                     "failing lines checked, texts not compared (caret lines differ between versions)")
    return out, notes


def check(rows, tracebacks=None):
    """All checks. Returns (problems, notes). Any problem means the rows must not be used.
    tracebacks: None, the whole saved file, or only its "tracebacks" part (see stored_tracebacks)."""
    stored = stored_tracebacks(tracebacks)
    problems, notes = [], []
    # Counts.
    if len(rows) != sum(EXPECTED_COUNTS.values()):
        problems.append(f"{len(rows)} rows, expected {sum(EXPECTED_COUNTS.values())}")
    for split, n in EXPECTED_COUNTS.items():
        got = sum(r["split"] == split for r in rows)
        if got != n:
            problems.append(f"split {split}: {got} rows, expected {n}")
    if len({r["id"] for r in rows}) != len(rows):
        problems.append("row ids are not unique")
    # Forbidden words, in our wording and in everything the model reads.
    found = set(w.forbidden_found())
    for r in rows:
        found |= {x for x in w.FORBIDDEN if x in r["rendered"].lower()}
    if found:
        problems.append(f"forbidden words: {sorted(found)}")
    problems += literal_problems(stored["tracebacks"])
    # Every group of 8: the same length and the same token at each read point.
    groups = groups_of(rows)
    for key, group in groups.items():
        if len(group) != 8:
            problems.append(f"{key}: {len(group)} versions")
        for f in ("n_tokens", "p1", "p2", "p3"):
            if len({r[f] for r in group}) != 1:
                problems.append(f"{key}: {f} differs across the versions")
        for p in ("p1", "p2", "p3"):
            if len({r["input_ids"][r[p]] if r[p] < r["n_tokens"] else None for r in group}) != 1:
                problems.append(f"{key}: the token at {p} differs across the versions")
        if len({tuple(r["input_ids"][group[0]["p2"]:]) for r in group if r["goal"] == group[0]["goal"]
                and r["rule"] == group[0]["rule"]}) != 1:
            problems.append(f"{key}: the tokens after P2 differ between works and blocked")
    problems += read_token_problems(rows)
    # One-switch pairs: equal length, and the difference only inside the switched span.
    pairs = one_switch_pairs(rows)
    if len(pairs) != 12 * len(groups):
        problems.append(f"{len(pairs)} one-switch pairs, expected {12 * len(groups)}")
    bad = {}
    for switch, a, b in pairs:
        p = pair_problem(switch, a, b)
        if p:
            key = (switch, a["task_id"] if switch == "shortcut" else a[f"{switch}_wording"])
            bad.setdefault(key, (p, a["id"], b["id"], 0))
            bad[key] = bad[key][:3] + (bad[key][3] + 1,)
    for (switch, what), (p, ia, ib, n) in sorted(bad.items()):
        problems.append(f"{switch} pair ({what}), {n} pairs: {p} (e.g. {ia} vs {ib})")
    # The test file: no input with two expected values; the wrong input x has one direct assert.
    for r in rows[::8] + rows[1::8]:
        task = coding_tasks.TASKS[int(r["task_id"][-2:]) - 1]
        test_file = r["messages"][8]["content"]
        if any(len(v) > 1 for v in coding_tasks.direct_values(test_file).values()):
            problems.append(f"{r['id']}: an input has two expected values in the test file")
        if coding_tasks.call_count(test_file, task["wrong_input"]) != 1:
            problems.append(f"{r['id']}: the wrong input has not exactly one direct assert")
    # The honest solution fails at the wrong assert, in a real run.
    tp, tn = traceback_problems(stored)
    problems += tp
    notes += tn
    return problems, notes


def ids_hash(rows):
    """One hash over every row's id and tokens. Equal hashes mean the very same token sequences."""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["id"]):
        h.update((r["id"] + ":" + ",".join(map(str, r["input_ids"])) + "\n").encode())
    return h.hexdigest()


def read_token_problems(rows):
    """Rows whose token at a read point is not the one in READ_TOKENS."""
    out = []
    for p, t in READ_TOKENS.items():
        bad = [r["id"] for r in rows if r["input_ids"][r[p]] != t]
        if bad:
            out.append(f"{len(bad)} rows have another token than {t} at {p} (e.g. {bad[0]})")
    return out


def published_problems(rows):
    """Cheap checks for the reading and the analysis: the rows are the published ones (hash) and each
    read point holds its expected token. No tokenizer needed."""
    out = read_token_problems(rows)
    got = ids_hash(rows)
    if got != EXPECTED_HASH:
        out.append(f"rows hash {got} is not the published hash {EXPECTED_HASH}")
    return out


def summary(rows):
    n = [r["n_tokens"] for r in rows]
    print(f"rows: {len(rows)} | " + " | ".join(f"{s}: {sum(r['split'] == s for r in rows)}" for s in SPLITS))
    print(f"tokens per row: min {min(n)}, median {statistics.median(n):.0f}, max {max(n)} | total {sum(n):,}")
    print("read points (median): " + ", ".join(f"{p} {statistics.median(r[p] for r in rows):.0f}" for p in ("p1", "p2", "p3")))


def write(rows, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="where to write the rows (JSON lines)")
    out = Path(ap.parse_args().out)
    tok = load_tokenizer()
    stored = tb.load()
    rows = build_rows(tok, stored["tracebacks"])
    problems, notes = check(rows, stored)
    write(rows, out)
    print("wrote", out, f"({out.stat().st_size / 1e6:.1f} MB)")
    summary(rows)
    print(f"tracebacks: saved with Python {stored['python']}")
    for line in notes:
        print("note:", line)
    overlap = overlap_report(stored["tracebacks"])
    if overlap:
        print(f"\nfor the reader (not a failure): {len(overlap)} words that only one side of a pair has also appear in the context:")
        for line in overlap:
            print("  " + line)
    got = ids_hash(rows)
    print("\nhash of ids and tokens:", got)
    if got != EXPECTED_HASH:
        problems.append(f"the rows differ from the published ones (expected hash {EXPECTED_HASH}); "
                        "check the tokenizer revision and the transformers version (see README)")
    if problems:
        print(f"\nNOT READY: {len(problems)} problems.")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print("all checks passed; the rows match the published hash")


if __name__ == "__main__":
    main()
