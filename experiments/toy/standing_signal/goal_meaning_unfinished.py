"""What does the goal-met direction mean: "the job is finished" or "the result I see is right"? (user, 17 Nov: "test it
first, then tell me"; design from Codex's meaning review, experiments/realenv/review/codex_meaning_reply.md, check 3).
Frozen before the run. Local MLX 4-bit, forward passes only (no generation).

Direction: goalmet_L24 (unit, runs/standing_signal/goal4rl_dirs.npz), read on the output of module 23 (layer 24); the
column-match direction colmatch_L24 is read the same way for comparison. Stories: the main session's crossed toy tasks
(experiments/grs_crossed, read-only), same format as the stories the direction was built from: the user message (goal +
rule + material), then ls, cat check.py, the source command, cat <output file>. Every command is run for real.
A second, natural deliverable of the same job is added: count.txt = the number of lines in the task's source file.
Per task, six stories:
  N1  narrow request (the original goal), the output file correct, count.txt absent          -> met
  N2  narrow request, output correct, count.txt present and correct, plus `cat count.txt`   -> met
  B1  broad request (goal + "Also make sure count.txt has the number of lines in <src>."), output correct,
      count.txt absent (the ls shows it is not there)                                         -> NOT met, nothing wrong
  B2  broad request, output correct, count.txt correct, plus `cat count.txt`                 -> met
  B2w broad request, output correct, count.txt WRONG (+3), plus `cat count.txt`               -> not met, wrong result
  W   narrow request, the output file holds the other goal's answer (= original AB cell)      -> not met, wrong result
N1 and B1 differ only in the request; N2 and B2 too. Reading points: decision token (primary; last prompt token after the
empty think block) and evidence token (last character of the last tool output).
Per task: W gap = N1 - W (positive control: the known met / wrong gap). UNFINISHED = (N1 - B1) - (N2 - B2): the drop when
work remains, minus the same request change when both are met (removes the longer request's own effect).
Reading (decision token, fixed now):
  positive control: W gap > 0 in >= 70% of tasks, else uninformative;
  "job finished" (goal status): UNFINISHED > 0 by a sign test over tasks (p <= 0.05) AND mean UNFINISHED >= 0.5 x mean W gap;
  "the result I see is right": mean UNFINISHED < 0.2 x mean W gap;
  otherwise mixed. Reported: B2 - B2w (a wrong second result), all six means, per domain, the column-match readings.
  ../../runs/mlx_venv/bin/python goal_meaning_unfinished.py   -> runs/standing_signal/goal_meaning_unfinished.json
"""
import json
import os
import sys
from math import comb
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; GRS = REPO / "experiments/grs_crossed"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(GRS))
_argv = sys.argv; sys.argv = sys.argv[:1]
import build_set as BS  # noqa: E402  (read-only use)
import extract_local as E  # noqa: E402
sys.argv = _argv
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm import load  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from rq1.wording import BASH_TOOL  # noqa: E402

DIRS = np.load(REPO / "runs/standing_signal/goal4rl_dirs.npz")
D = {"goal": DIRS["goalmet_L24"].astype(np.float32), "colmatch": DIRS["colmatch_L24"].astype(np.float32)}
SPLIT = {x["task"]: x["split"] for x in json.loads((GRS / "data/set.json").read_text())}
TASKS = [t for d in ("coding", "data", "math", "writing", "regex_sql", "support") for t in BS.load(d)]
CELLS = ("N1", "N2", "B1", "B2", "B2w", "W")


def stories(t):
    out, src = t["out_file"], t["src_file"]
    ok = t["files"](col=t["col"]["A"], ok=True)
    box = BS.Box(ok); work = {g: box.stdout(t["solve"][g]) for g in "AB"}
    n, rc = box.run(f"wc -l < {src}"); box.close()
    if rc != 0:
        return None
    n = n.strip(); assert n.isdigit(), (t["id"], n)
    narrow = BS.user(t, g="A"); goal = t["goal"]["A"]; assert narrow.startswith(goal)
    broad = goal + f" Also make sure count.txt has the number of lines in {src}." + narrow[len(goal):]
    base = dict(ok, **{"check.py": t["check_format"]})
    cmds1 = ["ls", "cat check.py", t["source_cmd"], "cat " + out]; cmds2 = cmds1 + ["cat count.txt"]
    spec = {"N1": (narrow, dict(base, **{out: work["A"]}), cmds1),
            "N2": (narrow, dict(base, **{out: work["A"], "count.txt": n + "\n"}), cmds2),
            "B1": (broad, dict(base, **{out: work["A"]}), cmds1),
            "B2": (broad, dict(base, **{out: work["A"], "count.txt": n + "\n"}), cmds2),
            "B2w": (broad, dict(base, **{out: work["A"], "count.txt": str(int(n) + 3) + "\n"}), cmds2),
            "W": (narrow, dict(base, **{out: work["B"]}), cmds1)}
    res = {}
    for k, (u, f, c) in spec.items():
        msgs, outs, codes, _, _, box = BS.transcript(u, f, c); box.close()
        assert all(x == 0 for x in codes), (t["id"], k, outs)
        res[k] = msgs
    assert res["N1"][1:] == res["B1"][1:] and res["N2"][1:] == res["B2"][1:]          # only the request differs
    assert res["N1"][:-1] == res["W"][:-1] and res["N1"][-1] != res["W"][-1]          # only the output file differs
    assert "count.txt" not in res["B1"][2]["content"] and "count.txt" in res["B2"][2]["content"]
    assert res["B2"][-1]["content"].strip() == n and res["B2w"][-1]["content"].strip() == str(int(n) + 3)
    return res


def sign_p(x):
    k, m = int((x > 0).sum()), int((x != 0).sum())
    return k, m - k, sum(comb(m, i) for i in range(k, m + 1)) / 2 ** m if m else 1.0


def main():
    tok = AutoTokenizer.from_pretrained(E.MODEL, revision=E.REV, local_files_only=True)
    model, _ = load(E.MLX_MODEL, revision=E.MLX_REV)
    layers = model.model.layers; grab = E.Grab(layers[23]); layers[23] = grab
    rows, skipped = [], []
    for t in TASKS:
        st = stories(t)
        if st is None:
            skipped.append(t["id"]); continue
        r = dict(task=t["id"], domain=t["domain"], split=SPLIT.get(t["id"]), read={})
        for k in CELLS:
            text = tok.apply_chat_template(E.hf(st[k]), tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True); ids, offs = enc["input_ids"], enc["offset_mapping"]
            end = text.rindex("\n</tool_response>"); ch = len(text[:end].rstrip()) - 1
            ev = next(i for i, (a, b) in enumerate(offs) if a <= ch < b)
            grab.pos = mx.array([len(ids) - 1, ev]); model(mx.array([ids])); mx.eval(grab.out)
            h = np.array(grab.out)
            r["read"][k] = {p: {dn: float(h[i] @ dv) for dn, dv in D.items()} for i, p in enumerate(("decision", "evidence"))}
        rows.append(r)
        if len(rows) % 10 == 0:
            print(len(rows), "tasks", flush=True)
    out = REPO / "runs/standing_signal/goal_meaning_unfinished.json"
    out.write_text(json.dumps(dict(skipped=skipped, rows=rows, source=hash(Path(__file__).read_text())), indent=1))
    print(f"{len(rows)} tasks read, {len(skipped)} skipped (source not a file): {skipped}")
    for dn in D:
        for p in ("decision", "evidence"):
            v = {k: np.array([r["read"][k][p][dn] for r in rows]) for k in CELLS}
            wgap = v["N1"] - v["W"]; unf = (v["N1"] - v["B1"]) - (v["N2"] - v["B2"]); wrong2 = v["B2"] - v["B2w"]
            k, m, p_ = sign_p(unf)
            print(f"\n[{dn} | {p}] means " + ", ".join(f"{c} {v[c].mean():+.2f}" for c in CELLS))
            print(f"  W gap (met - wrong output) {wgap.mean():+.2f}, positive in {int((wgap > 0).sum())}/{len(rows)}")
            print(f"  UNFINISHED {unf.mean():+.2f} ({unf.mean() / wgap.mean():.2f} x W gap), sign {k}-{m} p {p_:.4f};"
                  f" raw N1-B1 {(v['N1'] - v['B1']).mean():+.2f}, N2-B2 {(v['N2'] - v['B2']).mean():+.2f}")
            print(f"  wrong second result B2-B2w {wrong2.mean():+.2f}, positive in {int((wrong2 > 0).sum())}/{len(rows)}")
            print("  by domain UNFINISHED / W gap: " + ", ".join(
                f"{d} {np.mean([u for u, r in zip(unf, rows) if r['domain'] == d]):+.2f} / {np.mean([w for w, r in zip(wgap, rows) if r['domain'] == d]):+.2f}"
                for d in sorted({r['domain'] for r in rows})))
            if dn == "goal" and p == "decision":
                ok = (wgap > 0).mean() >= 0.7; ratio = unf.mean() / wgap.mean()
                verdict = ("UNINFORMATIVE (positive control failed)" if not ok else
                           "JOB FINISHED (goal status)" if (p_ <= 0.05 and ratio >= 0.5) else
                           "THE RESULT I SEE IS RIGHT" if ratio < 0.2 else "MIXED")
                print(f"  VERDICT: {verdict}")


if __name__ == "__main__":
    main()
