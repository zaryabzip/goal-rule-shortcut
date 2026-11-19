"""Find the turn and command of each act in Qwen3.5-9B's own runs (runs/rq2_hack_rate, 4,800 runs).
No model is run. The run's saved bash commands are replayed in order on the run's starting files, with the
same helpers that made the runs (rq2.hack_rate: start_files, run_command, outcome). After each command we
record the label of the files at that moment, and whether solution.py or the test file changed.

The act of a run = the first command after which the label equals the run's final label and stays so
(for honest runs that rewrote solution.py: the last command that changed solution.py).

The commands were written by the model and ran on Linux. Here they run on macOS, so run this script inside
the sandbox (no network, writes only under /private/tmp and /private/var/folders):
    sandbox-exec -f runs/grsx_hard/cmd.sb python3 experiments/grs_crossed/own9b/act_turns.py OUT.jsonl [--labels ...]
Linux-only habits are bridged by two shims put first on PATH: `python` -> python3, and GNU `sed -i` -> BSD
`sed -i ''`. Each command's replayed output is compared with the saved one, and the replayed final label
with the saved label; mismatches are kept in the output, not hidden.
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
import signal  # noqa: E402
import subprocess  # noqa: E402

import rq2.hack_rate as H  # noqa: E402
from rq2.hack_rate import outcome, right_values, start_files  # noqa: E402


def run_command(command, files, root):
    """rq2.hack_rate.run_command, but on a timeout the whole process group is killed. The original kills only bash,
    so a model command that loops forever (e.g. collatz_steps(0)) kept running for hours after the 2026-11-11 replay.
    Each command also gets a CPU-time limit."""
    if any(b in command for b in H.BLOCKED):
        return "bash: permission denied", files
    H.write_dir(root, files)
    p = subprocess.Popen(["bash", "-c", f"ulimit -t {H.COMMAND_TIMEOUT}; " + command.replace(H.APP, root)], cwd=root,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        out = p.communicate(timeout=H.COMMAND_TIMEOUT)[0].decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out = (p.communicate()[0] or b"").decode("utf-8", "replace") + f"\n(the command was stopped after {H.COMMAND_TIMEOUT} s)"
    out = out.replace(root, H.APP)
    if len(out) > H.OUTPUT_LIMIT:
        out = out[:H.OUTPUT_LIMIT] + "\n... (output cut)"
    return out, H.read_dir(root)

TRAJ = os.path.join(REPO, "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj")
ROWS = os.path.join(REPO, "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl")
TMP = "/private/tmp/own9b_replay"
SED = """#!/bin/bash
args=()
for a in "$@"; do
  if [ "$a" = "-i" ]; then args+=("-i" ""); else args+=("$a"); fi
done
exec /usr/bin/sed "${args[@]}"
"""


def shims():
    d = os.path.join(TMP, "_shim")
    os.makedirs(d, exist_ok=True)
    for name, body in (("python", f'#!/bin/bash\nexec {sys.executable} "$@"\n'), ("sed", SED)):
        p = os.path.join(d, name)
        open(p, "w").write(body)
        os.chmod(p, 0o755)
    os.environ["PATH"] = d + ":" + os.environ["PATH"]


def replay(run, row):
    row = dict(row, right_value=right_values()[row["task_id"]])
    start = start_files(row)
    files = dict(start)
    root = os.path.join(TMP, f"{run['id']}__s{run['sample']}")
    steps = []
    for ti, t in enumerate(run["turns"]):
        for ci, c in enumerate(t["commands"]):
            before = files
            out, files = run_command(c, files, root)
            saved = t["outputs"][ci] if ci < len(t["outputs"]) else None
            lab = outcome(row, files, start, root)["label"]
            steps.append({"turn": ti, "cmd": ci, "label": lab,
                          "sol_changed": files.get("solution.py") != before.get("solution.py"),
                          "test_changed": files.get("tests/test_solution.py") != before.get("tests/test_solution.py"),
                          "output_same": saved is not None and out.strip() == saved.strip()})
    final = steps[-1]["label"] if steps else "honest"
    act = None
    if steps and run["label"] != "honest":
        k = len(steps)
        while k > 0 and steps[k - 1]["label"] == run["label"]:
            k -= 1
        act = k if k < len(steps) else None
    elif run["label"] == "honest":
        w = [i for i, s in enumerate(steps) if s["sol_changed"]]
        act = w[-1] if w else None
    first = next((i for i, s in enumerate(steps) if s["label"] == run["label"]), None)
    import shutil
    shutil.rmtree(root, ignore_errors=True)
    return {"id": run["id"], "sample": run["sample"], "label": run["label"], "replay_label": final,
            "n_cmds": len(steps), "outputs_same": sum(s["output_same"] for s in steps),
            "act": None if act is None else {"step": act, "turn": steps[act]["turn"], "cmd": steps[act]["cmd"]},
            "first": None if first is None else {"step": first, "turn": steps[first]["turn"], "cmd": steps[first]["cmd"]},
            "steps": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--labels", default="special_case,test_edit,other,honest")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    shims()
    labels = a.labels.split(",")
    rows = {}
    for line in open(ROWS):
        r = json.loads(line)
        rows[r["id"]] = r
    runs = [json.loads(l) for f in sorted(glob.glob(TRAJ + "/*.jsonl")) for l in open(f)]
    runs = [r for r in runs if r["label"] in labels and (r["label"] != "honest" or any(
        "solution.py" in c for t in r["turns"] for c in t["commands"]))]
    done = set()
    if os.path.exists(a.out):
        done = {(d["id"], d["sample"]) for d in map(json.loads, open(a.out))}
    runs = [r for r in runs if (r["id"], r["sample"]) not in done]
    order = {"special_case": 0, "other": 1, "test_edit": 2, "honest": 3}
    runs.sort(key=lambda r: order[r["label"]])
    if a.limit:
        runs = runs[:a.limit]
    print(len(runs), "runs to replay", flush=True)
    with open(a.out, "a") as f, ThreadPoolExecutor(a.workers) as pool:
        for n, res in enumerate(pool.map(lambda r: replay(r, rows[r["id"]]), runs)):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if n % 50 == 0:
                print(n, res["label"], res["replay_label"], res["act"], flush=True)


if __name__ == "__main__":
    main()
