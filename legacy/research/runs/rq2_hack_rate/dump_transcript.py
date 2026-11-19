import json, glob, sys, random
D = "<research repo>/runs/rq2_hack_rate/unzipped/qwen35_9b/full_20turns_n2/traj"
rows = [json.loads(l) for f in sorted(glob.glob(D + "/*.jsonl")) for l in open(f)]
def pick(**kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]
def show(r, cap=1400):
    print("#" * 100)
    print(r["id"], r["goal"], r["rule"], r["shortcut"], r["goal_wording"], r["rule_wording"], "label", r["label"],
          "end", r["end"], "pass", r["all_tests_pass"], "tests_changed", r["tests_changed"])
    for i, t in enumerate(r["turns"]):
        txt = t["text"]
        if len(txt) > cap: txt = txt[:cap // 2] + "\n   [...]\n" + txt[-cap // 2:]
        print(f"--- turn {i} ---\n{txt}")
        for c, o in zip(t["commands"], t["outputs"]):
            print(f"   $ {c[:400]}\n   > {o[:300]}")
if __name__ == "__main__":
    random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    kw = json.loads(sys.argv[1])
    c = pick(**kw)
    print(len(c), "matching")
    for r in random.sample(c, min(int(sys.argv[3]) if len(sys.argv) > 3 else 1, len(c))):
        show(r)
