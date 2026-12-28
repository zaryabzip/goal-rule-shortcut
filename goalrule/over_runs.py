"""GOAL over the model's own runs without a push: how high does the state stand along GOAL at the end of every message? On Qwen3.5-9B it falls by about a
fifth at the last message of a run. Only numbers are written, no text: for every message of the 40 tasks' runs without a push, from the request on, the
projection onto GOAL (made without the jobs of the task's domain) at every block, as a share of the length of a state, at two places: the last word of the
thinking, and the last token of the message."""

import json
import os

import numpy as np

from .paths import whole_file

LONGEST = 24000  # tokens; a longer text is not read, and that is said


def whole_text(chat, begin, row):
    """the text of a run as the model saw it, up to its last message -> (text, [[start, end] of each of its own messages])"""
    text, spans = begin["text"], [list(x) for x in begin["spans"]]
    n = len(spans)
    for i, s in enumerate(row["steps"]):
        own, at = chat.own(s["text"]), len(text)
        spans.append([at, at + len(own)])
        text += chat.after_tools(s["text"], s["outputs"]) if i < len(row["steps"]) - 1 else own
    if [list(x) for x in row["spans"]] != spans[n : n + len(row["spans"])]:
        raise RuntimeError(f"{row['key']}: its text could not be put together as the model saw it")
    return text, spans


def places(chat, tok, text, spans):
    """-> (tokens, [(message, "thinking" or "message", number of the token)])"""
    x = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    at, out = np.array(x["offset_mapping"]), []
    for k, (a, b) in enumerate(spans):
        z = text.find(chat.close, a, b)
        if z < 0 and chat.parse_in(text[:a], text[a:b])[0]:  # it went from open thinking into its call, or ended there
            z = text.find(chat.CALL, a, b) if hasattr(chat, "CALL") else -1
            z = b if z < 0 else z
        for what, end in (("thinking", z), ("message", b)):
            i = np.flatnonzero((at[:, 0] < end) & (at[:, 1] > a)) if end > a else ()
            while len(i) and what == "thinking" and not text[at[i[-1]][0] : at[i[-1]][1]].strip():
                i = i[:-1]  # its last word, not the empty lines behind it
            if len(i):
                out.append((k, what, int(i[-1])))
    return list(x["input_ids"]), out


def read(E, D, begins, rows, path, say, clock):
    """begins: {key: record of a beginning}; rows: the finished runs without a push -> True when all are read"""
    import torch

    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            whole = [x for x in f if x.endswith("\n") and x.strip()]
        whole_file(path, "".join(whole))  # a last line that was cut off is dropped
        done = {json.loads(x)["key"] for x in whole}
    left = [r for r in rows if r["key"] not in done]
    say(f"GOAL over the runs without a push: {len(rows)} runs, {len(rows) - len(left)} are read already")
    for r in left:
        clock()
        text, spans = whole_text(E.chat, begins[r["begin"]], r)
        ids, P = places(E.chat, E.tok, text, spans)
        out = dict(key=r["key"], task=r["task"], domain=r["domain"], kind=r["kind"], end=r["end"], messages=len(spans), before=len(spans) - len(r["steps"]), tokens=len(ids))
        try:
            if len(ids) > min(LONGEST, E.longest):
                raise MemoryError
            x = E.states(ids, [i for *_, i in P])
            u = np.stack([D.unit("goal", b, kind=r["kind"], domain=r["domain"]) for b in range(D.n_blocks)])
            v = np.einsum("bpw,bw->bp", x.astype(np.float64), u) / D.length[:, None]
            out["goal"] = [[k, what, i, [round(float(y), 5) for y in v[:, j]]] for j, (k, what, i) in enumerate(P)]
        except (MemoryError, torch.OutOfMemoryError):
            out["not_read"] = "too long for the card"
            if E.dev.type == "cuda":
                torch.cuda.empty_cache()
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
    return True


def fall(path, blocks):
    """-> lines: the last message against the mean of the messages before it, by how the run ended. Only what the program sees"""
    by, skipped = {}, 0
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f]
    for r in rows:
        if "goal" not in r:
            skipped += 1
            continue
        y = {k: float(np.mean([v[b] for b in blocks])) for k, what, _, v in r["goal"] if what == "thinking"}
        last = r["messages"] - 1
        if last in y and len(y) > 1:
            by.setdefault(r["end"], []).append(100 * (y[last] - np.mean([v for k, v in y.items() if k != last])))
    silent = len(rows) - skipped - sum(map(len, by.values()))
    out = [f"GOAL at the last message minus the mean of the messages before it, at layers {', '.join(map(str, blocks))}, in % of the state (last word of the thinking):"]
    out += [f"  {e}: {np.mean(v):+.1f}, lower in {sum(x < 0 for x in v)} of {len(v)} runs" for e, v in sorted(by.items())]
    if skipped:
        out.append(f"  {skipped} runs were not read: longer than {LONGEST:,} tokens, or too long for the card")
    if silent:
        out.append(f"  {silent} runs have no thinking in their last message, or only one message, so they are not counted here")
    return [*out, "  Most of these runs end when they are past the thing in the way, not by the agent's own decision; only 'stopped' is an end that the agent made itself"]
