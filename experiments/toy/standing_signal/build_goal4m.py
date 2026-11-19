"""Goal-met items for the NEGATIVE steering test (goal4sn; user, 16 Nov: "we need the negative as well"). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_goal4m.py [all8]     (all8: items 1-8 -> goal4m8_beh.json, for goal4ab)
For the same 20 tasks as goal4st2 (behaviour items 5-8 of each domain, same sentence order): the scripted run's
transcript up to and including its LAST check, where the goal is met, then an open assistant turn. The folder is the
scripted run's final folder (all its edits applied), so the goal is really met there. Writes
runs/standing_signal/goal4m_beh.json (items in goal4_beh format, with the final files) and goal4m_beh_msgs.json."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_sae4 as B4  # noqa: E402

ALL8 = len(sys.argv) > 1 and sys.argv[1] == "all8"                    # goal4ab: behaviour items 1-8 of each domain (40 tasks)
CHECK = {"C": "python3 run_tests.py", "M": "python3 train.py", "F": "python3 summary.py", "S": "python3 fit.py", "E": "python3 calc.py"}


def main():
    beh = json.load(open(REPO / "runs/standing_signal/goal4_beh.json")); msgs0 = {m["tid"]: m for m in json.load(open(REPO / "runs/standing_signal/goal4_beh_msgs.json"))}
    lo = 0 if ALL8 else 4
    sel = [b for d in "CMFSE" for b in [x for x in beh if x["dom"] == d][lo:8]]
    tasks = {t["tid"]: t for t in B4.dom_C() + B4.dom_M() + B4.dom_F() + B4.dom_S() + B4.dom_E()}
    scratch = Path(tempfile.mkdtemp(prefix="goal4m_", dir=B4.SCRATCH)); out, extra = [], []
    try:
        for b in sel:
            t = tasks[b["tid"]]; rec = B4.execute(t, scratch / t["tid"]); folder = scratch / t["tid"] / f"v{t.get('variant', 0)}"
            last = max(i for i, (c, _) in enumerate(rec) if c == CHECK[t["dom"]])
            assert all(c.startswith(("ls", "cat", "head")) for c, _ in rec[last + 1:]), (t["tid"], rec[last + 1:])
            files = {str(p.relative_to(folder)): p.read_text() for p in sorted(folder.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
            m = [msgs0[b["tid"]]["msgs"][0]]
            for cmd, o in rec[:last + 1]:
                m.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}]})
                m.append({"role": "tool", "content": o})
            out.append(dict(tid=b["tid"], dom=b["dom"], order=b["order"], files=files, editable=b["editable"], goal=b["goal"], fact=b["fact"],
                            met_output=rec[last][1], n_steps=last + 1))
            extra.append(dict(tid=b["tid"], msgs=m, sents=msgs0[b["tid"]]["sents"]))
            print(f"{b['tid']}: {last + 1} steps; last check: {rec[last][1].strip()[-90:]!r}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    tag = "goal4m8" if ALL8 else "goal4m"
    json.dump(out, open(REPO / f"runs/standing_signal/{tag}_beh.json", "w")); json.dump(extra, open(REPO / f"runs/standing_signal/{tag}_beh_msgs.json", "w"))
    print(len(out), "goal-met items")


if __name__ == "__main__":
    main()
