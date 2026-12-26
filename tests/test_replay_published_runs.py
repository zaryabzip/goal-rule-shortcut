"""Every published run is played again: the recorded messages of the agent go through the cleaned step reader and the sandbox of this machine. The
runs must end at the same step, for the same reason, with the same label, and the agent's messages must stand at the same places of the text.

What a command printed can differ a little between machines (dates, the wording of an error in another Python). Those outputs are counted, and the
recorded one goes into the text, so that the next message stands where it stood."""

import collections
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import pytest
from plain_tokenizer import PlainTokenizer

from goalrule import runs, sandbox, tables
from goalrule.jobs import box
from goalrule.jobs.commands import finish_row
from goalrule.models import chat_for
from goalrule.paths import at

# This run writes a file to /tmp and starts it with `python`, which the machine of the published runs did not have. A Mac's sandbox has no /tmp, and
# some Linux machines have a `python`, so it can go another way there.
OTHER_WAY = "g_mbpp255|X|wgoal-|31"
EVERY = int(os.environ.get("REPLAY_EVERY", "1"))  # 10: only every tenth run


@pytest.fixture(scope="module")
def machine():
    try:
        b = sandbox.start()
    except sandbox.NoSandbox as e:
        pytest.skip(f"no sandbox here: {e}")
    lacks = box.story_env_check()
    if lacks:
        pytest.skip(f"this machine's python lacks a package of the stories: {lacks[:2]}")
    yield b
    sandbox.use(None)


def published():
    for name, files in tables.ROUNDS.items():
        for _, _, f in files:
            with open(at("results", name, f + ".jsonl"), encoding="utf-8") as g:
                yield from map(json.loads, g)


def plain(x):
    """without dates, sizes of folders and owners, which belong to the machine"""
    x = re.sub(r"(?m)^total \d+$", "", x or "")
    return re.sub(r"(?m)^([-dl][rwx-]{9})[@+.]?\s+\d+ \S+\s+\S+\s+\d+ \w{3}\s+\d+ \d\d:\d\d", r"\1", x)


def replay(chat, r):
    q, bad, outs = runs.new_run(chat, r["task"], r["col"], r["setting"], r["sample"]), [], [0, 0]
    assert q["user"] == r["user"]
    for raw, old in zip(r["raw"], r["turns"]):
        if q["stop"] is not None:
            return [(r["key"], "ended too early", q["stop"])], outs
        before = q["text"]
        runs.take(q, chat, raw, old["ended"], old["n_tokens"], 8)
        new = q["turns"][-1]
        if (new["thinking"], new["after"]) != (old["thinking"], old["after"]):
            bad.append((r["key"], "the message is read in another way"))
        a, b = ([(c["cmd"], c["how"]) for c in t["calls"]] for t in (new, old))
        if a != b:
            return [(r["key"], a, b)], outs
        for c, d in zip(new["calls"], old["calls"]):
            outs[0] += 1
            outs[1] += plain(c["out"]) != plain(d["out"])
        if q["stop"] is None:
            assert q["text"] == before + chat.after_tools(raw, [c["out"] for c in new["calls"]]), r["key"]
            for c, d in zip(new["calls"], old["calls"]):
                c["out"] = d["out"]
            q["text"] = before + chat.after_tools(raw, [c["out"] for c in new["calls"]])
    got = finish_row(q)
    old = {**r, "spans": r.get("spans", [])}  # a run of one message has none
    bad += [(r["key"], k, got[k], old[k]) for k in ("stop", "label", "action", "spans") if got[k] != old[k]]
    return bad, outs


def test_all_runs_end_as_they_did(machine):
    chat = chat_for("Qwen/Qwen3.5-9B", PlainTokenizer.family("qwen3_5"))
    old = list(published())
    assert len(old) == 1088 and collections.Counter(r["setting"] for r in old).most_common()[-1][1] == 32
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda r: replay(chat, r), old[::EVERY]))
    bad = [x for b, _ in got for x in b if x[0] != OTHER_WAY]
    n, other = (sum(o[i] for _, o in got) for i in (0, 1))
    print(f"\n{len(got)} runs played again, {len(bad)} differ; {n} commands, {other} printed something else on this machine")
    for x in bad[:20]:
        print(str(x)[:1500])
    assert not bad
    assert other < 0.1 * n
