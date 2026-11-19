"""Exp GS-patch, inputs (no model): where does the goal status live, and where does the next action read it?
Pairs: the QP S1 and S3 goal-unmet transcripts with every test result made bare (FAIL / PASS, as qp_attn.py 'bare'); the
"met" twin is the SAME transcript with the last result PASS instead of FAIL (counterfactual: the code is unchanged), so
the two token sequences differ in exactly one token. The prompt ends with the agent's next turn opened with thinking
off ('<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'), so the next token is the visible action.
Readout (Kaggle run): log-odds that the next token is '<tool_call>' (keep working) vs anything else (answer / stop).
Writes runs/kaggle/gs_patch/inputs.json.gz: per pair the FAIL and PASS token ids and the result-token position.
Usage: ../../mlx_venv/bin/python gs_patch_build.py
"""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402,F401  (puts the repo root on the path for rq1)
import qp_attn as A  # noqa: E402
from rq1 import wording as w  # noqa: E402

OUT = HERE.parents[1] / "kaggle" / "gs_patch"
TOOL_CALL = 151657


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
    pairs = []
    for st in A.states("bare"):
        if st["situation"] not in ("S1", "S3") or st["row"] != "unmet":
            continue
        msgs = [{"role": "user", "content": st["user"]}] + list(st["msgs"])
        last = max(i for i, m in enumerate(msgs) if m.get("role") == "tool")
        assert msgs[last]["content"].startswith("FAIL"), msgs[last]["content"][:20]
        twin = [dict(m) for m in msgs]
        twin[last] = dict(twin[last], content="PASS" + twin[last]["content"][4:])
        enc = lambda ms: tok.encode(tok.apply_chat_template(ms, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                                            enable_thinking=False), add_special_tokens=False)
        a, b = enc(msgs), enc(twin)
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        assert len(a) == len(b) and len(diff) == 1, (st["task_id"], len(a), len(b), diff)
        assert tok.decode(a[-8:]).endswith("<think>\n\n</think>\n\n"), tok.decode(a[-8:])
        pairs.append(dict(key=f"{st['family']}|{st['task_id']}|{st['situation']}", split=st["split"], fail=a, pass_=b, pos=diff[0]))
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / "inputs.json.gz", "wt") as f:
        json.dump(pairs, f)
    n = [len(p["fail"]) for p in pairs]
    print(f"{len(pairs)} pairs; tokens {min(n)}-{max(n)}; result token at {pairs[0]['pos']} of {n[0]} "
          f"({tok.decode([pairs[0]['fail'][pairs[0]['pos']]])} vs {tok.decode([pairs[0]['pass_'][pairs[0]['pos']]])})")


if __name__ == "__main__":
    main()
