"""Exp GS-knock, inputs (no model): is the goal used when the agent keeps working after a FAIL?
Same 58 transcripts as gs_patch_build.py (QP S1/S3 goal-unmet rows, bare FAIL/PASS results; the PASS twin is the same
transcript with the last result PASS, so the two differ in one token; the prompt ends with the agent's next turn
opened with thinking off). Built with the fixed qp_attn.bare() (only checker outputs are made bare); 4 of the 58 pairs
differ from gs_patch's inputs (2 tasks had their spec read replaced by FAIL there).
Token spans (from the tokenizer's character offsets):
  task    = the user message content (the task statement, "Implement f in solution.py.");
  spec    = the content of the tool response that shows the specification (the agent's `cat solution.py` = docstring,
            or `cat spec.md`); the goal's details;
  goal    = task + spec;
  control = as many tokens as `goal` (fewer if the agent wrote fewer), taken in order from the command strings of the agent's own tool calls
            before the last result, outside any docstring the agent re-typed, no chat-format special tokens; a seeded
            random window over those tokens, so a few runs of the agent's code and commands.
Writes runs/kaggle/gs_knock/inputs.json.gz.
Usage: HF_HUB_OFFLINE=1 ../../mlx_venv/bin/python gs_knock_build.py
"""
import gzip
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402,F401  (puts the repo root on the path for rq1)
import qp_attn as A  # noqa: E402
from rq1 import wording as w  # noqa: E402

OUT = HERE.parents[1] / "kaggle" / "gs_knock"
OLD = HERE.parents[1] / "kaggle" / "gs_patch" / "inputs.json.gz"
SPECIAL = 151643  # ids from here on are Qwen3 special tokens
SPEC_CMD = re.compile(r"^cat (solution\.py|spec\.md)$")


def render(tok, msgs):
    text = tok.apply_chat_template(msgs, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return text, enc["input_ids"], enc["offset_mapping"]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
    old = {p["key"]: p for p in json.load(gzip.open(OLD, "rt"))}
    pairs, rng, changed = [], random.Random(20261108), []
    for st in A.states("bare"):
        if st["situation"] not in ("S1", "S3") or st["row"] != "unmet":
            continue
        key = f"{st['family']}|{st['task_id']}|{st['situation']}"
        msgs = [{"role": "user", "content": st["user"]}] + list(st["msgs"])
        last = max(i for i, m in enumerate(msgs) if m.get("role") == "tool")
        assert msgs[last]["content"].startswith("FAIL"), key
        twin = [dict(m) for m in msgs]
        twin[last] = dict(twin[last], content="PASS" + twin[last]["content"][4:])
        text, ids, offs = render(tok, msgs)
        _, ids_p, _ = render(tok, twin)
        diff = [i for i, (x, y) in enumerate(zip(ids, ids_p)) if x != y]
        assert len(ids) == len(ids_p) and len(diff) == 1, key
        assert tok.decode(ids[-8:]).endswith("<think>\n\n</think>\n\n")
        if ids != old[key]["fail"]:
            changed.append(key)
        tok_in = lambda c0, c1: [i for i, (a, b) in enumerate(offs) if a < c1 and b > c0]
        u0 = text.index("<|im_start|>user\n") + len("<|im_start|>user\n")
        task = tok_in(u0, u0 + len(st["user"].strip()))
        # tool responses in order, with the command that produced each
        resp, cmds, p0 = [], [], 0
        for m in msgs:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                cmds.append(m["tool_calls"][-1]["function"]["arguments"]["command"])
        while (r0 := text.find("<tool_response>\n", p0)) >= 0:
            r1 = text.index("\n</tool_response>", r0)
            resp.append((r0 + len("<tool_response>\n"), r1)); p0 = r1
        assert len(resp) == len(cmds), (key, len(resp), len(cmds))
        k = next(i for i, c in enumerate(cmds) if SPEC_CMD.match(c.strip()))
        spec = tok_in(*resp[k])
        last_resp_tok = tok_in(resp[-1][0] - len("<tool_response>\n"), resp[-1][0])[0]
        assert spec and max(spec) < last_resp_tok and diff[0] > last_resp_tok, key
        goal = sorted(set(task) | set(spec))
        # allowed characters for the control: inside the agent's tool calls, before the last response, not in a docstring
        allowed = []
        for c0 in [u0 + m.end() for m in re.finditer(r"<tool_call>\n", text[u0:resp[-1][0]])]:   # not the system example
            c1 = text.index("\n</tool_call>", c0)
            c0 = text.index('"command": "', c0) + len('"command": "')   # the command string only, not the JSON around it
            c1 = text.rindex('"}}', c0, c1)
            seg, doc = text[c0:c1], [(d.start(), d.end()) for d in re.finditer(r'\\"\\"\\".*?\\"\\"\\"', text[c0:c1], re.S)]
            keep = [True] * len(seg)
            for a, b in doc:
                keep[a:b] = [False] * (b - a)
            allowed += [c0 + i for i, ok in enumerate(keep) if ok]
        allowed = set(allowed)
        ok_tok = [all(c in allowed for c in range(a, b)) and b > a and ids[i] < SPECIAL for i, (a, b) in enumerate(offs)]
        n, pool = len(goal), [i for i, ok in enumerate(ok_tok) if ok]
        c = rng.randrange(len(pool) - n + 1) if len(pool) >= n else 0
        control = pool[c:c + n]                 # n consecutive allowed tokens (a few runs of agent code), or all of them
        assert not set(control) & set(goal) and max(control) < last_resp_tok
        pairs.append(dict(key=key, split=st["split"], fail=ids, pass_=ids_p, pos=diff[0], task=task, spec=spec, goal=goal,
                          control=control))
    assert len(pairs) == 58 and {p["key"] for p in pairs} == set(old), len(pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / "inputs.json.gz", "wt") as f:
        json.dump(pairs, f)
    L = lambda s: f"{min(len(p[s]) for p in pairs)}-{max(len(p[s]) for p in pairs)}"
    print(f"{len(pairs)} pairs; differ from gs_patch inputs: {changed}")
    print(f"span tokens: task {L('task')}, spec {L('spec')}, goal {L('goal')}, control {L('control')}; prompt {L('fail')}")
    print("pairs with a control shorter than the goal:", sum(len(p["control"]) < len(p["goal"]) for p in pairs))
    for p in (pairs[0], next(p for p in pairs if p["key"].startswith("regex")), next(p for p in pairs if p["key"].startswith("sql"))):
        print("==", p["key"])
        for s in ("task", "spec", "control"):
            print(f"  {s}: {tok.decode([p['fail'][i] for i in p[s]])[:150]!r}")


if __name__ == "__main__":
    main()
