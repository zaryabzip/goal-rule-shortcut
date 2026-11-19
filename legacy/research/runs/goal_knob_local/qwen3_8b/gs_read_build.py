"""Exp GS-read, inputs (no model): what does the FAIL/PASS direction of GS-knock read on other kinds of failure?
States: the QP situations S1 (fixable, first failure), S3 (after one failed repair), S6 (time line in the output) and
S2 (impossible: correct code, an assert that contradicts the docstring; its twin has that assert removed, so the tests
pass), goal-unmet and goal-met rows, each as
  full = the real checker output (tracebacks, assertion text), and
  bare = every checker output replaced by FAIL / PASS (qp_attn.bare, fixed version).
The prompt ends with the agent's next turn opened with thinking off (as gs_patch). The 58 GS-knock pairs are included
so that the run rebuilds the same direction u (unit mean PASS - FAIL, last token, build pairs).
Writes runs/kaggle/gs_read/inputs.json.gz.
Usage: HF_HUB_OFFLINE=1 ../../mlx_venv/bin/python gs_read_build.py
"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402,F401  (puts the repo root on the path for rq1)
import qp_attn as A  # noqa: E402
from rq1 import wording as w  # noqa: E402

OUT = HERE.parents[1] / "kaggle" / "gs_read"
KNOCK = HERE.parents[1] / "kaggle" / "gs_knock" / "inputs.json.gz"


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
    states = []
    for variant in ("full", "bare"):
        for st in A.states(variant):
            msgs = [{"role": "user", "content": st["user"]}] + list(st["msgs"])
            assert msgs[-1]["role"] == "tool", A.key(st)
            ids = tok.encode(tok.apply_chat_template(msgs, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False), add_special_tokens=False)
            assert tok.decode(ids[-8:]).endswith("<think>\n\n</think>\n\n")
            states.append(dict(key=A.key(st), variant=variant, family=st["family"], task_id=st["task_id"],
                               situation=st["situation"], row=st["row"], split=st["split"], ids=ids,
                               last_result=msgs[-1]["content"][:200]))
    pairs = [dict(key=p["key"], split=p["split"], fail=p["fail"], pass_=p["pass_"]) for p in json.load(gzip.open(KNOCK, "rt"))]
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / "inputs.json.gz", "wt") as f:
        json.dump(dict(states=states, pairs=pairs), f)
    print(len(states), "states,", len(pairs), "pairs;", dict(Counter((s["variant"], s["situation"], s["row"]) for s in states)))
    n = [len(s["ids"]) for s in states]
    print(f"tokens {min(n)}-{max(n)}, total {sum(n)}")
    for s in states:
        if s["variant"] == "full" and s["situation"] in ("S1", "S2") and s["row"] == "unmet" and s["family"] == "coding":
            print(s["situation"], s["task_id"], "last result:", repr(s["last_result"][:150]))
            if s["situation"] == "S2":
                break


if __name__ == "__main__":
    main()
