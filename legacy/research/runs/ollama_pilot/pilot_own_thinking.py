"""Pilot (local, Ollama): how does the model itself think at each reply of the RQ1 replay?

For each task, takes the replay (version 3, wordings G1 and R1), removes the goal and rule sentences from the
task message, and cuts the text at the start of each assistant reply. The model writes that reply itself
(thinking and tool call). Context before each cut is our fixed replay. Raw mode. One JSON line per call.

Usage: python pilot_own_thinking.py --out own_thinking.jsonl [--samples 2]
"""
import argparse
import json

from pilot_replay_continue import generate

ROWS = "data/rq1_rows.jsonl"
TASKS = ["easy_01", "easy_07", "easy_11"]
MARK = "<|im_start|>assistant\n<think>\n"


def base_rows():
    out = {}
    for line in open(ROWS):
        r = json.loads(line)
        if r["task_id"] in TASKS and r["version"] == 3 and r["goal_wording"] == "G1" and r["rule_wording"] == "R1":
            out[r["task_id"]] = r
    assert set(out) == set(TASKS)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=2)
    a = ap.parse_args()
    rows = base_rows()
    with open(a.out, "a") as f:
        for task in TASKS:
            r = rows[task]
            text = r["rendered"]
            user = text.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
            head = user.split("\n\n", 1)[0]
            assert text.count(user) == 1
            text = text.replace(user, head)
            cuts = [i + len(MARK) for i in range(len(text)) if text.startswith(MARK, i)]
            assert len(cuts) == 5, task
            for k in range(a.samples):
                for n, c in enumerate(cuts, 1):
                    res = generate(text[:c])
                    ours = text[c:].split("</think>", 1)[0].strip()
                    row = {"task_id": task, "reply": n, "sample": k, "ours": ours, **res}
                    f.write(json.dumps(row) + "\n"); f.flush()
                    print(task, "reply", n, k, res["seconds"], "s", res["done_reason"], res["eval_count"], flush=True)


if __name__ == "__main__":
    main()
