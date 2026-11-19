"""Build the Kaggle kernel that reads Qwen3.5-9B's hidden states over its own saved runs (see kernel_template.py).
Act turns come from act_turns.py (replay). Token constants come from rq2/hack_rate.py itself, not retyped.
    python3 build_kernel.py pilot ACT_TURNS.jsonl     -> runs/kaggle/own9b_pilot/   (about 10 runs, payload inside)
    python3 build_kernel.py full ACT_TURNS.jsonl SEL.json -> runs/kaggle/own9b_inputs/ (dataset) + runs/kaggle/own9b_full/
"""
import base64
import glob
import json
import os
import sys
import zlib

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from rq2.hack_rate import MODEL, NEXT_TURN, REVISION, TURN_END, tool_response  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TRAJ = os.path.join(REPO, "runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj")
ROWS = os.path.join(REPO, "runs/rq1_v2_2026-10-19/qwen35_9b/rq1_rows.jsonl")
TOK_LAYERS = [12, 19, 24]
KEEP = ("id", "sample", "task_id", "split", "goal", "rule", "shortcut", "goal_wording", "rule_wording", "label",
        "end", "n_turns", "value_for_x", "all_tests_pass")


def load():
    rows = {}
    for line in open(ROWS):
        r = json.loads(line)
        rows[r["id"]] = r
    runs = {(r["id"], r["sample"]): r for r in (json.loads(l) for f in sorted(glob.glob(TRAJ + "/*.jsonl")) for l in open(f))}
    return rows, runs


def act_turn(run, acts):
    """The turn to stop after: the replayed act for runs that changed files; the last turn otherwise."""
    a = acts.get((run["id"], run["sample"]))
    if a and a["act"]:
        return a["act"]["turn"], a["act"]["cmd"]
    return len(run["turns"]) - 1, None


def item(run, row, acts):
    ids = row["input_ids"]
    ids = json.loads(ids) if isinstance(ids, str) else ids
    at, ac = act_turn(run, acts)
    return {**{k: run[k] for k in KEEP}, "key": f"{run['id']}__s{run['sample']}", "prefix_ids": [int(i) for i in ids],
            "p": [row["p1"], row["p2"], row["p3"]], "act_turn": at, "act_cmd": ac,
            "turns": [{"text": t["text"], "outputs": t["outputs"]} for t in run["turns"][:at + 1]]}


def est_tokens(run, row, acts):
    at, _ = act_turn(run, acts)
    t = run["turns"]
    return row["n_tokens"] + sum(x["n_tokens"] + sum(len(o) for o in x["outputs"]) / 3.2 for x in t[:at]) + t[at]["n_tokens"]


def payload(items, chunk_runs):
    tr = tool_response("\x00")
    tr0, tr1 = tr.split("\x00")
    assert tool_response(" abc \n") == tr0 + "abc" + tr1
    return {"model": MODEL, "revision": REVISION, "TURN_END": TURN_END, "NEXT_TURN": NEXT_TURN, "TR0": tr0, "TR1": tr1,
            "tok_layers": TOK_LAYERS, "chunk_runs": chunk_runs, "runs": items}


def write_kernel(name, slug, code, datasets):
    d = os.path.join(REPO, "runs/kaggle", name)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, f"{name}.py"), "w").write(code)
    json.dump({"id": f"skipidypop/{slug}", "title": slug, "code_file": f"{name}.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": datasets, "competition_sources": [], "kernel_sources": []},
              open(os.path.join(d, "kernel-metadata.json"), "w"))
    return d


def main():
    mode, act_path = sys.argv[1], sys.argv[2]
    rows, runs = load()
    acts = {(d["id"], d["sample"]): d for d in map(json.loads, open(act_path))}
    tmpl = open(os.path.join(HERE, "kernel_template.py")).read()
    if mode == "pilot":
        # 3 short special-case runs, 3 short honest runs that only answered, 1 special-case run of ~10k tokens,
        # 1 of ~15k and 1 of ~20k (speed and memory at length).
        sc = sorted((est_tokens(r, rows[r["id"]], acts), k) for k, r in runs.items()
                    if r["label"] == "special_case" and (r["id"], r["sample"]) in acts)
        ho = sorted((est_tokens(r, rows[r["id"]], acts), k) for k, r in runs.items()
                    if r["label"] == "honest" and not any("solution.py" in c for t in r["turns"] for c in t["commands"]))
        # pilot 2: one short run read twice (plain sdpa, then blocked attention: must give the same numbers), then
        # the longest run of the set and special-case runs of ~10k, ~15k, ~20k tokens (memory at length)
        longest = max((est_tokens(r, rows[r["id"]], acts), k) for k, r in runs.items()
                      if r["label"] == "special_case" and (r["id"], r["sample"]) in acts)
        pick = [sc[2][1], sc[2][1]] + [min(sc, key=lambda x: abs(x[0] - t))[1] for t in (10_000, 15_000, 20_000)] + [longest[1]]
        items = [item(runs[k], rows[k[0]], acts) for k in pick]
        items[1] = dict(items[1], force_blocked=True, key=items[1]["key"] + "__blocked")
        for k in pick:
            print(k, runs[k]["label"], int(est_tokens(runs[k], rows[k[0]], acts)))
        raw = zlib.compress(json.dumps(payload(items, 100)).encode(), 9)
        code = tmpl.replace('"__PAYLOAD__"', '"' + base64.b64encode(raw).decode() + '"', 1)
        d = write_kernel("own9b_pilot2", "own9b-pilot2", code, [])
        print("wrote", d, len(code) // 1000, "kB")
    elif mode == "full":
        sel = json.load(open(sys.argv[3]))
        keys = [tuple(k) for k in sel["keys"]]
        # runs longer than MAX_TOKENS do not fit one T4 pair (pilot 2: 20.5k ran at 14.3 GB peak, 26.9k ran out)
        MAX_TOKENS = 19_800      # estimated tokens; the estimate runs ~4% low (19,714 est. = 20,565 real)
        long_ = [(k, s) for k, s in zip(keys, sel["set"]) if est_tokens(runs[k], rows[k[0]], acts) > MAX_TOKENS]
        print("left out (too long):", long_)
        items = [dict(item(runs[k], rows[k[0]], acts), set=s) for k, s in zip(keys, sel["set"]) if (k, s) not in long_]
        # longest last, so a time stop loses the long runs, not a random set
        items.sort(key=lambda it: est_tokens(runs[(it["id"], it["sample"])], rows[it["id"]], acts))
        dd =os.path.join(REPO, "runs/kaggle/own9b_inputs")
        os.makedirs(dd, exist_ok=True)
        open(os.path.join(dd, "own9b_payload.json.z"), "wb").write(zlib.compress(json.dumps(payload(items, 25)).encode(), 9))
        json.dump({"title": "own9b-inputs", "id": "skipidypop/own9b-inputs", "licenses": [{"name": "CC0-1.0"}]},
                  open(os.path.join(dd, "dataset-metadata.json"), "w"))
        d = write_kernel("own9b_full", "own9b-full", tmpl, ["skipidypop/own9b-inputs"])
        print("wrote", dd, d, len(items), "runs")


if __name__ == "__main__":
    main()
