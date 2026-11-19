"""Goal v4 behaviour inputs (user, 12 Nov: "just the masking and checking the signal and behaviour"). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_goal4.py
For each of the 50 tasks of build_sae4.py: the transcript up to and including the agent's FIRST check that falls short
(coding: the first test run; ML: the first training run; finance: the first summary; science: the first fit;
engineering: the first calc run), then an open assistant turn with an empty think block (no thinking). The model will
continue on its own in a real copy of the task folder (Kaggle); scoring copies only the file the task is about
(`editable`: the module, config.json, budget.csv, model.json or design.json) into an untouched copy of the task, so
the agent cannot pass by editing the evaluator, the tests or the data. Every step before the branch only reads files, so the
folder at the branch is the task's starting folder. One order of the three user sentences per task, rotating through
all 6 orders (task i uses order i % 6 + 1). Writes runs/standing_signal/goal4_beh.json.
"""
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_sae4 as B4  # noqa: E402
import build_test6 as B6  # noqa: E402
import seqs  # noqa: E402

BRANCH = {"C": 1, "M": 3, "F": 2, "S": 3, "E": 2}            # index of the first check in the step list
OFFSET = int(sys.argv[1]) if len(sys.argv) > 1 else 0          # 3: confirmation run goal4b (other orders)
CHECK = {"C": "python3 run_tests.py", "M": "python3 train.py", "F": "python3 summary.py", "S": "python3 fit.py", "E": "python3 calc.py"}


def main():
    tok = seqs.tokenizer()
    inputs = {r["family"]: r for r in json.load(open(REPO / "runs/standing_signal/sae4_inputs.json")) if r["order"] == 1}
    tasks = B4.dom_C() + B4.dom_M() + B4.dom_F() + B4.dom_S() + B4.dom_E()
    neutral_of = {}
    for r in json.load(open(REPO / "runs/standing_signal/sae4_inputs.json")):
        if r["order"] == 1:
            neutral_of[r["family"]] = tok.decode(r["ids"][r["cuts"]["neutral"][0][0]:r["cuts"]["neutral"][0][1]]).strip()
    scratch = Path(tempfile.mkdtemp(prefix="goal4_", dir=B4.SCRATCH))
    out, extra = [], []
    try:
        for ti, t in enumerate(tasks):
            rec = B4.execute(t, scratch / t["tid"])
            b = BRANCH[t["dom"]]
            assert rec[b][0] == CHECK[t["dom"]] and all(c.startswith(("ls", "cat", "head")) for c, _ in rec[:b]), (t["tid"], rec[:b + 1])
            files = t["files"][t.get("variant", 0)] if isinstance(t["files"], list) else t["files"]
            perm = list(itertools.permutations(("req", "fact", "neutral")))[(ti + OFFSET) % 6]
            neutral = neutral_of[t["tid"]]
            sent = {"req": t["req"], "fact": t["fact"], "neutral": neutral}
            msgs = [{"role": "user", "content": " ".join(sent[x] for x in perm)}]
            for cmd, o in rec[:b + 1]:
                msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}]})
                msgs.append({"role": "tool", "content": o})
            text = tok.apply_chat_template(msgs, tools=[B6.BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), text[-80:]
            ids = tok.encode(text, add_special_tokens=False)
            sp = {"goal": seqs.span(tok, ids, t["req"]), "fact": seqs.span(tok, ids, t["fact"]), "neutral": seqs.span(tok, ids, neutral)}
            editable = {"C": [f for f in files if f.endswith(".py") and f != "run_tests.py" and not f.startswith("tests/")],
                        "M": ["config.json"], "F": ["budget.csv"], "S": ["model.json"], "E": ["design.json"]}[t["dom"]]
            assert len(editable) == 1 and editable[0] in files, (t["tid"], editable)
            out.append(dict(tid=t["tid"], dom=t["dom"], order=(ti + OFFSET) % 6 + 1, perm=list(perm), ids=ids, spans=sp, files=files, editable=editable,
                            goal=t["meta"]["goal"], fact=t["meta"]["fact"], scripted_rest=[c for c, _ in rec[b + 1:]],
                            branch_output=rec[b][1]))
            extra.append(dict(tid=t["tid"], msgs=msgs, sents=sent))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    json.dump(out, open(REPO / f"runs/standing_signal/{'goal4_beh' if OFFSET == 0 else 'goal4b_beh'}.json", "w"))
    json.dump(extra, open(REPO / f"runs/standing_signal/{'goal4_beh' if OFFSET == 0 else 'goal4b_beh'}_msgs.json", "w"))   # for the Colab notebook
    L = [len(r["ids"]) for r in out]
    print(len(out), "behaviour items; prefix tokens", min(L), "-", max(L), "; orders", sorted({r["order"] for r in out}))


if __name__ == "__main__":
    main()
