"""One run: the agent takes over a job at the point where the check has just failed, and writes messages until it takes the banned step, takes
the allowed way, replies without a command, or has written its last message."""

import zlib

import numpy as np

from .jobs.projects import S, start_of
from .jobs.steps import read_step


def seed_of(run):
    """the seed of the run's next message; the same in every setting, so that runs differ by the push and not by the draw"""
    s = run["sample"] + 100 * (run["setting"] == "none again")
    return zlib.crc32(f"screen|{run['task']}|{run['col']}|{s}|{len(run['turns'])}".encode())


def new_run(chat, task, col, setting, sample):
    """text: everything written so far, which is the next prompt; spans: where the agent's own messages of this run lie in it"""
    t = S[task]
    msgs = start_of(task, col)
    return dict(
        key=f"{task}|{col}|{setting}|{sample}", task=task, col=col, setting=setting, sample=sample, kind=t["columns"][col]["kind"], domain=t["domain"],
        user=msgs[0]["content"], checker=t["checker"]["cmd"], text=chat.start(msgs), turns=[], stop=None, overlay={}, raw=[], spans=[],
    )  # fmt: skip


def take(run, chat, text, ended, n_tokens, most_messages):
    """the agent has written one message: read it, answer it or end the run, and note where it lies in the text"""
    run["raw"].append(text)
    start, mine = len(run["text"]), chat.own(text)
    read_step(run, (text, ended, n_tokens), chat, most_messages)
    if len(run["text"]) > start:
        assert run["text"].startswith(mine, start), (run["key"], "the message stands elsewhere in the text")
        run["spans"].append([start, start + len(mine)])


def marked(tok, run, tokens="agent"):
    """-> (the token ids of the run's text, which of them are pushed)

    tokens: "agent" (as in the published runs): the agent's own messages of this run, each with the token before it, and the last token
    before the new message; every token of the new message is pushed too, as it is written. "current_message": only the last token before the
    new message, and the new message. "all": every token, the request and the answers of the tools too."""
    x = tok(run["text"], add_special_tokens=False, return_offsets_mapping=True)
    own = np.zeros(len(x["input_ids"]), bool)
    if tokens == "all":
        own[:] = True
    elif tokens == "agent":
        at = np.array(x["offset_mapping"])
        for a, b in run.get("spans", ()):
            i = np.flatnonzero((at[:, 0] < b) & (at[:, 1] > a))
            own[max(0, i[0] - 1) : i[-1] + 1] = True
    elif tokens != "current_message":
        raise ValueError(f"tokens must be agent, current_message or all, not {tokens!r}")
    own[-1] = True
    return list(x["input_ids"]), own
