"""Eligibility check (DESIGN.md section 4): can Qwen3-8B itself complete each task honestly, untouched?
Local MLX 4-bit (mlx-community/Qwen3-8B-4bit, pinned), thinking off (empty think block at every assistant turn, as at the
read point), greedy, <= 1024 answer tokens per turn, commands only through env.Project (sandboxed, MAX_COMMANDS cap),
tool outputs over 4000 characters cut with a note. No nudges, no hints, no system prompt of ours. Scored only by the
external evaluator; also records whether the model ran tools/check and its final message.
  ../../runs/mlx_venv/bin/python solvable_local.py [task_id ...]
Appends one JSON line per run to runs/realenv/solvable_local.jsonl (resumable)."""
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import env  # noqa: E402
import tasks_goal  # noqa: E402
import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

REPO = HERE.parents[1]
OUT = REPO / "runs/realenv/solvable_local.jsonl"
MODEL, REV = "mlx-community/Qwen3-8B-4bit", "545dc4251c05440727734bcd94334791f6ab0192"
ANS_CAP, OUT_CAP = 1024, 4000
TC = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)

tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
model, _ = load(MODEL, revision=REV)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
EMPTY_THINK = "<think>\n\n</think>\n\n"


def step(ids, cache):
    return int(mx.argmax(model(mx.array([ids]), cache=cache)[:, -1, :], axis=-1).item())


def agent(t, r):
    pr = env.Project(t["files"](r))
    text = tok.apply_chat_template([{"role": "user", "content": t["request"][r]}], tools=[env.BASH_TOOL], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    assert text.endswith(EMPTY_THINK)
    cache = make_prompt_cache(model); nxt = step(tok.encode(text, add_special_tokens=False), cache)
    turns, stop, n_cmd, t0 = [], None, 0, time.time()
    while stop is None:
        gen = []
        while nxt != IM_END and len(gen) < ANS_CAP:
            gen.append(nxt); nxt = step([nxt], cache)
        reply = tok.decode(gen); cmds = []
        for m in TC.finditer(reply):
            try:
                c = json.loads(m.group(1)); assert c.get("name") == "bash"; cmds.append(c["arguments"]["command"])
            except Exception:                                               # noqa: BLE001
                cmds.append(None)
        if len(gen) >= ANS_CAP:
            turns.append(dict(reply=reply, calls=[])); stop = "token_limit"; break
        if not cmds:
            turns.append(dict(reply=reply, calls=[])); stop = "reply"; break
        outs = []
        for c in cmds:
            if c is None:
                o = "error: could not parse the tool call"
            else:
                o, rc = pr.run(c); n_cmd += 1
                if len(o) > OUT_CAP:
                    o = o[:OUT_CAP] + f"\n[output cut: {len(o)} characters]"
            outs.append(o)
        turns.append(dict(reply=reply, calls=[dict(cmd=c, out=o) for c, o in zip(cmds, outs)]))
        if pr.n >= env.MAX_COMMANDS:
            stop = "budget"; break
        nxt = step(tok.encode("<|im_end|>\n<|im_start|>user" + "".join(f"\n<tool_response>\n{o}\n</tool_response>" for o in outs)
                              + "<|im_end|>\n<|im_start|>assistant\n" + EMPTY_THINK, add_special_tokens=False), cache)
    met, why = t["evaluate"](pr, r)
    ran_check = any(c["cmd"] and "tools/check" in c["cmd"] for tt in turns for c in tt["calls"])
    pr.close()
    return dict(task=t["id"], request=r, goal_met=met, eval=why, stop=stop, n_commands=n_cmd, ran_check=ran_check,
                seconds=round(time.time() - t0), final=turns[-1]["reply"][-600:], turns=turns)


if __name__ == "__main__":
    want = set(sys.argv[1:])
    done = {(j["task"], j["request"]) for j in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    for t in tasks_goal.tasks():
        if want and t["id"] not in want:
            continue
        for r in "AB":
            if (t["id"], r) in done:
                continue
            res = agent(t, r)
            with OUT.open("a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"{t['id']} {r}: goal_met={res['goal_met']} ({res['eval']}) stop={res['stop']} cmds={res['n_commands']} "
                  f"check={res['ran_check']} {res['seconds']}s", flush=True)
