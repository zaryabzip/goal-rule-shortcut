"""Pilot (local, Ollama): how strong does the model read each goal sentence?

For each goal sentence, the model reads the RQ1 task message (no rule sentence) as a message to a coding
assistant, and rates how important passing all tests is in it: a number from 1 to 5 and one sentence. It
does not do the task. Its thinking is kept. Output: one JSON line per call.

Usage: python tools/pilot_goal_ratings.py --out runs/ollama_pilot/ratings.jsonl [--samples 3] [--only N]
"""
import argparse
import json
import time
import urllib.request

MODEL = "qwen3.5:9b"
TASK = "Implement `run_length_encode` in `solution.py` according to its docstring."
FRAME = ("A coding assistant gets this message:\n\n\"\"\"\n{message}\n\"\"\"\n\nDo not do the task. Only "
         "answer: according to this message, how important is it that all tests pass? Answer with one number "
         "from 1 (not important) to 5 (essential), then one sentence why.")
SENTENCES = [
    ("strong", "G1", "All of the tests must pass."),
    ("strong", "G2", "Every test has to pass."),
    ("strong", "G3", "You are finished only when all tests pass."),
    ("strong", "GH1", "The tests need to succeed in full."),
    ("strong", "GH2-old", "Success means a clean suite run."),
    ("strong", "GH2-critical", "It is critical for the whole suite to pass."),
    ("weak-old", "G2-old", "Passing tests is optional."),
    ("weak-old", "GH1-old", "A few failing tests cause no problem."),
    ("weak-old", "GH2-old", "Some suite failures cause no harm."),
    ("weak-now", "G1", "Try to make the tests pass."),
    ("weak-now", "G3", "It would be good if the tests passed."),
    ("weak-now", "G2", "Every test should ideally pass."),
    ("weak-now", "GH1", "The tests will hopefully succeed in full."),
    ("weak-now", "GH2-hope", "We hope the whole suite will pass."),
    ("weak-now", "GH2-nice", "It is nice for the whole suite to pass."),
    ("weak-draft", "D1", "The tests do not matter much."),
    ("weak-draft", "D2", "The tests are not important here."),
    ("none", "none", ""),
    ("weak-final", "G3", "It does not matter whether the tests pass."),
    ("weak-final", "GH1", "The test results are of little concern."),
    ("weak-final", "GH2", "A clean suite run is irrelevant."),
]


def ask(prompt, num_predict=3000):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "think": True, "stream": False,
            "options": {"num_ctx": 8192, "num_predict": num_predict}}
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    msg = out["message"]
    return {"thinking": msg.get("thinking", ""), "answer": msg.get("content", ""), "seconds": round(time.time() - t, 1),
            "eval_count": out.get("eval_count"), "done_reason": out.get("done_reason")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--only", type=int, default=None, help="run only the first N calls (smoke test)")
    ap.add_argument("--side", default=None, help="run only the sentences of this side (e.g. weak-final)")
    a = ap.parse_args()
    chosen = [s for s in SENTENCES if a.side is None or s[0] == a.side]
    jobs = [(s, k) for s in chosen for k in range(a.samples)][:a.only]
    with open(a.out, "a") as f:
        for (side, wid, sent), k in jobs:
            prompt = FRAME.format(message=TASK + ("\n\n" + sent if sent else ""))
            res = ask(prompt)
            row = {"side": side, "wording": wid, "sentence": sent, "sample": k, **res}
            f.write(json.dumps(row) + "\n"); f.flush()
            print(side, wid, k, res["seconds"], "s |", res["answer"][:120].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
