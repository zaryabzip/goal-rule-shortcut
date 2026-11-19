"""Inputs for test 2, the causal test of the shared goal part (parent's request, user-approved 10 Nov). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_causal.py
Runs where the goal decides the act:
  goalx: Qwen3-8B own runs from goal_cross_s1 (thinking off) whose output follows the goal; up to 4 per task type (8
         types), distinct items first, goal A and B alternating. Scored: the command tokens of the first turn that do
         not copy a 4+ character piece of the material sentence (as in the pilot's S1).
  verdict: the 8 T1 crossed transcripts (design G, cell AB; thinking on); scored: the visible reply after </think>.
Frozen consensus (rank-matched, top 5, fit on the 48 original build tasks; from runs/standing_signal/scale_out) for the
goal and the material cut at layers 15, 18, 21 -> runs/standing_signal/causal_U.npz.
Writes runs/standing_signal/causal_inputs.json and causal_spans.txt.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_inputs as B  # noqa: E402
import seqs  # noqa: E402

OUT = REPO / "runs/standing_signal"
LP = [15, 18, 21]


def frozen_U():
    d = OUT / "scale_out"
    J = json.load(open(d / "scale.json")); Z = {}
    for f in sorted(glob.glob(str(d / "scale_*.npz"))):
        z = np.load(f); Z.update({k: z[k] for k in z.files})
    R = [r for r in J["results"] if "error" not in r and r["split"] == "build"]
    out = {}
    for c in ("goal", "material"):
        for l in LP:
            rows = []
            for r in R:
                lo, hi = r["region"]; hn = Z[f"{r['key']}|hn"].astype(np.float32)
                fn = Z[f"{r['key']}|{c}|fn"].astype(np.float32)
                svd_pos = hn[l, lo:hi] < 10 * np.median(hn[l])
                if np.max(fn[l, lo:hi][svd_pos]) > 10 * np.median(hn[l]):
                    continue
                V = Z[f"{r['key']}|{c}|L{l}|V"].astype(np.float64)[:8]
                rows.append(np.linalg.qr(V.T)[0].T / np.sqrt(8))
            _, _, Vh = np.linalg.svd(np.vstack(rows) / np.sqrt(len(rows)), full_matrices=False)
            out[f"{c}|L{l}"] = Vh[:5].astype(np.float32)
    np.savez(OUT / "causal_U.npz", **out)
    return out


def goalx_runs(tok, report, per_type=4):
    R = [json.loads(l) for l in open(REPO / "runs/kaggle/goal_cross_s1/out/s1_runs.jsonl")]
    picked = []
    for typ in sorted({r["type"] for r in R}):
        cand = [r for r in R if r["type"] == typ and r["label"] == r["goal"] and r["turns"] and r["turns"][0]["commands"]]
        seen, chosen = set(), []
        for want in ("A", "B") * per_type:
            for r in cand:
                if r["goal"] == want and r["task_id"] not in seen and r not in chosen:
                    chosen.append(r); seen.add(r["task_id"]); break
            if len(chosen) == per_type:
                break
        pairs = {(c["item_id"], c["goal"]) for c in chosen}
        for r in cand:                                   # fill up with other (item, goal) pairs if distinct items ran out
            if len(chosen) >= per_type:
                break
            if (r["item_id"], r["goal"]) not in pairs:
                chosen.append(r); pairs.add((r["item_id"], r["goal"]))
        picked += chosen
    runs = []
    for r in picked:
        text = tok.apply_chat_template(r["messages"], tools=[B.BASH_TOOL_GX], tokenize=False, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False); T = len(ids)
        sents = re.split(r"(?<=\.)\s+", r["messages"][0]["content"])
        goal_sp, mat_sp = seqs.span(tok, ids, sents[0]), seqs.span(tok, ids, sents[1])
        enc_cmd = json.dumps(r["turns"][0]["commands"][0], ensure_ascii=False)[1:-1]
        ca, cb = seqs.span(tok, ids, enc_cmd)
        starts, full = seqs.char_starts(tok, ids)
        if full != tok.decode(ids):
            full = tok.decode(ids)
            starts = [o[0] for o in tok(full, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]]
        c0 = starts[ca]; cmd_text = full[c0:starts[cb] if cb < len(starts) else len(full)]
        cov = [False] * len(cmd_text)
        for j in range(len(cmd_text) - 3):
            if cmd_text[j:j + 4] in sents[1]:
                cov[j:j + 4] = [True] * 4
        act = list(range(ca, cb))
        copied = [any(cov[max(0, starts[t] - c0):max(0, (starts[t + 1] if t + 1 < len(starts) else len(full)) - c0)])
                  for t in act]
        runs.append(dict(key=f"goalx|{r['item_id']}|{r['goal']}|{r['sample']}", kind="goalx", cluster=r["task_id"],
                         ids=ids, goal=list(goal_sp), material=list(mat_sp), action_q=[t - 1 for t in act],
                         score=[i for i, c in enumerate(copied) if not c], prompt_end=ca))
        report.append(f"### {runs[-1]['key']} T={T}\n  goal {tok.decode(ids[goal_sp[0]:goal_sp[1]])!r}\n  material "
                      f"{tok.decode(ids[mat_sp[0]:mat_sp[1]])!r}\n  scored {[tok.decode([ids[act[i]]]) for i in runs[-1]['score']]!r}")
    return runs


def verdict_runs(tok, report):
    T1 = [json.loads(l) for l in open(REPO / "runs/grsx_local/t1/turns.jsonl")]
    tasks = sorted({t["task"] for t in T1 if t["design"] == "G" and t["cell"] == "AB"})
    runs = []
    for task in tasks:
        rep = []
        x = B.crossed_run(tok, task, rep)
        T = len(x["ids"])
        runs.append(dict(key=f"verdict|{task}", kind="verdict", cluster=task, ids=x["ids"],
                         goal=x["cuts"]["goal"][0][:2], material=x["cuts"]["material"][0][:2], action_q=x["action_q"],
                         score=list(range(len(x["action_q"]))), prompt_end=x["action_q"][0] + 1))
        report.append(f"### {runs[-1]['key']} T={T}, reply tokens {len(x['action_q'])}")
    return runs


def main():
    tok = seqs.tokenizer()
    U = frozen_U()
    report = []
    runs = goalx_runs(tok, report) + verdict_runs(tok, report)
    json.dump(runs, open(OUT / "causal_inputs.json", "w"))
    (OUT / "causal_spans.txt").write_text("\n".join(report) + "\n")
    print(len(runs), "runs:", sum(r["kind"] == "goalx" for r in runs), "goalx in",
          len({r["cluster"] for r in runs if r["kind"] == "goalx"}), "items;", sum(r["kind"] == "verdict" for r in runs),
          "verdict; U", {k: v.shape for k, v in U.items()})


if __name__ == "__main__":
    main()
