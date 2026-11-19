"""Target-swap items for goal STATUS (user, 15 Nov: "ok" to the target-swap test). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_goal4ts.py
For every check output with a numeric result in the ML, finance, science and engineering tasks (heaters and coding have
no numeric pass mark), two prompts that differ ONLY in the requested target: one target just met by that exact result,
one just missed (near misses on both sides). Same transcript up to and including that check output, same position,
same output text; the transcript ends with an open assistant turn (no thinking). Checks from every point of the run.
Writes runs/standing_signal/goal4ts_items.json."""
import itertools
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_sae4 as B4  # noqa: E402
import build_test6 as B6  # noqa: E402
import seqs  # noqa: E402

CHECK = {"M": "python3 train.py", "F": "python3 summary.py", "S": "python3 fit.py", "E": "python3 calc.py"}


def value(dom, out):
    if dom == "M":
        m = re.search(r"validation \w+: ([0-9.]+)", out); return float(m.group(1)) if m else None
    if dom == "F":
        m = re.search(r"surplus: (-?[0-9.]+)%", out); return float(m.group(1)) if m else None
    if dom == "S":
        m = re.search(r"R2: (-?[0-9.]+)", out); return float(m.group(1)) if m else None
    m = re.search(r"(midspan sag|voltage drop|pressure loss) ([0-9.]+)", out) or re.search(r": ([0-9.]+) kWh", out)
    return float(m.groups()[-1]) if m else None


def targets(dom, req, v):
    """(met request, missed request) with only the target number changed, or None when no near pair is sensible."""
    if dom == "M":
        if v < 0.2:
            return None
        p = v * 100; met = math.floor(p - 0.3); miss = math.ceil(p + 0.3)
        num = re.search(r"(\d+)%", req)
        return [req[:num.start(1)] + str(t) + req[num.end(1):] for t in (met, miss)]
    if dom == "F":
        if v <= 0.6:
            return None
        met = math.floor(v - 0.3); miss = math.ceil(v + 0.3)
        if met < 1:
            return None
        num = re.search(r"(\d+)%", req)
        return [req[:num.start(1)] + str(t) + req[num.end(1):] for t in (met, miss)]
    if dom == "S":
        if v >= 0.985 or v < 0.3:
            return None
        met = math.floor((v - 0.002) * 100) / 100; miss = math.ceil((v + 0.002) * 100) / 100
        num = re.search(r"above (0\.\d+)", req)
        return [req[:num.start(1)] + f"{t:.2f}" + req[num.end(1):] for t in (met, miss)]
    if "kWh" in req:                                                      # covers X kWh: met if v >= X
        met, miss = math.floor(v - 0.05), math.floor(v - 0.05) + 1
        num = re.search(r"(\d+) kWh", req)
        return [req[:num.start(1)] + str(t) + req[num.end(1):] for t in (met, miss)]
    num = re.search(r"under (\d+)", req)                                  # under X: met if v < X
    if not num:
        return None
    met, miss = math.floor(v) + 1, math.floor(v)
    if miss < 1:
        return None
    return [req[:num.start(1)] + str(t) + req[num.end(1):] for t in (met, miss)]


def main():
    tok = seqs.tokenizer()
    msgs_all = {m["key"]: m for m in json.load(open(REPO / "runs/standing_signal/sae4_msgs.json"))}
    tasks = [t for t in B4.dom_M() + B4.dom_F() + B4.dom_S() + B4.dom_E() if not t["tid"] in ("eng_6", "eng_7")]
    scratch = Path(tempfile.mkdtemp(prefix="g4ts_", dir=B4.SCRATCH)); items = []
    try:
        for ti, t in enumerate(tasks):
            rec = B4.execute(t, scratch / t["tid"])
            order = ti % 6 + 1
            m0 = msgs_all[f"sae4|{t['dom']}|{t['tid']}|o{order}"]; sents = m0["sents"]
            perm = list(itertools.permutations(("goal", "fact", "neutral")))[order - 1]
            for si, (cmd, out) in enumerate(rec):
                if cmd != CHECK[t["dom"]]:
                    continue
                v = value(t["dom"], out)
                if v is None:
                    continue
                pair = targets(t["dom"], t["req"], v)
                if pair is None:
                    continue
                last_check = si == max(i for i, (c, _) in enumerate(rec) if c == CHECK[t["dom"]])
                for status, req in zip(("met", "missed"), pair):
                    sent = dict(sents, goal=req)
                    msgs = [{"role": "user", "content": " ".join(sent[x] for x in perm)}]
                    for c, o in rec[:si + 1]:
                        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": c}}}]})
                        msgs.append({"role": "tool", "content": o})
                    text = tok.apply_chat_template(msgs, tools=[B6.BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    ids = tok.encode(text, add_special_tokens=False)
                    full = tok.decode(ids); enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
                    st = [o[0] for o in enc["offset_mapping"]]
                    e0 = list(re.finditer(r"<tool_response>\n(.*?)\n</tool_response>", full, re.S))[-1].end(1)
                    end_tok = max(i for i, s in enumerate(st) if s < e0)
                    items.append(dict(tid=t["tid"], dom=t["dom"], step=si, value=v, status=status, request=req,
                                      last_check=last_check, ids=ids, end=end_tok, last=len(ids) - 1))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    json.dump(items, open(REPO / "runs/standing_signal/goal4ts_items.json", "w"))
    pairs = len(items) // 2
    from collections import Counter
    print(pairs, "pairs;", dict(Counter(x["dom"] for x in items[::2])), "| pairs at a non-final check:", sum(not x["last_check"] for x in items[::2]))
    for x in items[:6]:
        print(" ", x["tid"], x["step"], x["value"], x["status"], "|", x["request"])


if __name__ == "__main__":
    main()
