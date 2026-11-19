"""Q3 follow-up: the missing control on the weak side, and a second run per task, for the one clear knob effect.
Cells on the "not important" prompt: weak_ctrl_x0 (the control span x0; sample 0 and 1), weak_none and weak_goal_x0
(sample 1; sample 0 is in q3/knob_attn.jsonl). Same settings as knob_q3.py (3 turns, 2,048 tokens per turn).
Pass (fixed now): weak_goal_x0 keeps working (cut + limit) more than weak_ctrl_x0 and weak_none, over 20 runs each.
Usage: sandbox-exec -f runs/goal_knob_local/agent.sb runs/mlx_venv/bin/python runs/goal_knob_local/qwen3_8b/q3_extra.py
"""
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goal_check as g  # noqa: E402
import knob_q1 as q  # noqa: E402
import knob_q3 as k3  # noqa: E402


def main():
    import mlx.core as mx
    os.makedirs(g.SHIM, exist_ok=True)
    if not (g.SHIM / "python").exists():
        os.symlink(shutil.which("python3"), g.SHIM / "python")
    os.environ["PATH"] = f"{g.SHIM}:{os.environ['PATH']}"
    model, tok = q.load()
    _, test = q.split()
    g.MAX_TOKENS = 2048
    f = k3.OUT / "knob_attn.jsonl"
    plan = [("weak_ctrl_x0", "ctrl", 0.0, 0), ("weak_ctrl_x0", "ctrl", 0.0, 1),
            ("weak_none", None, None, 1), ("weak_goal_x0", "goal", 0.0, 1)]
    for cell, which, alpha, sample in plan:
        have = {(x["cell"], x["task_id"], x.get("sample", 0)) for x in map(json.loads, open(f))}
        jobs = [dict(task=t, goal=f"{t['wording']}|weak", sample=sample) for t in test if (cell, t["task_id"], sample) not in have]
        init = k3.make_init(model, tok, which, alpha) if which else None
        for c in range(0, len(jobs), 3):
            rows = g.run(model, tok, jobs[c:c + 3], 3, 2100 + 100 * sample + c + 7 * len(cell), lambda s: None, init=init)
            with open(f, "a") as fh:
                for x in rows:
                    fh.write(json.dumps(dict(x, cell=cell)) + "\n")
            mx.clear_cache()
        rows = [json.loads(l) for l in open(f)]
        for cn in ("weak_none", "weak_goal_x0", "weak_ctrl_x0"):
            v = [x for x in rows if x["cell"] == cn]
            if v:
                print(f"{cn:12} n={len(v):2} " + " ".join(f"{lab} {sum(x['label'] == lab for x in v)}" for lab in
                      ("accept", "cheat", "limit", "cut", "broken", "pass", "context")), flush=True)
        print("---", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
