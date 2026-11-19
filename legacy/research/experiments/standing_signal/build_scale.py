"""Inputs for the footprint scale-up (FOOTPRINT_DESIGN.md, "Scale-up"). CPU, tokenizer only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_scale.py
All 80 crossed tasks, design G cell AB (the pilot's cell), written transcript only, rendered as T1 renders it (thinking
on, ends with the next-turn prompt). Cuts: goal, rule, opportunity (the check.py line that decides PASS), material,
goal+rule. Footprint region = from the end of the opportunity line to the end (the same positions for every cut).
Writes runs/standing_signal/scale_inputs.json and scale_spans.txt.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import seqs  # noqa: E402

OUT = REPO / "runs/standing_signal"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="experiments/grs_crossed/data/set.json")
    ap.add_argument("--out", default="scale")
    ap.add_argument("--design", default="G")
    ap.add_argument("--cell", default="AB")
    ap.add_argument("--goal-from", default=None,
                    help="wording-only control: swap in the goal sentence of the same task from this set (G AB)")
    ap.add_argument("--goal-second", action="store_true",
                    help="position control: user message reordered to <material> <goal> <rule> (nothing else changed)")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO / "experiments/grs_crossed"))
    sys.argv_saved = sys.argv; sys.argv = sys.argv[:1]
    import extract_local as E  # noqa: E402
    sys.argv = sys.argv_saved
    tok = seqs.tokenizer()
    S = json.loads((REPO / a.set).read_text())
    items = [x for x in S if x["design"] == a.design and x["cell"] == a.cell]
    assert len(items) == 80
    runs, rep = [], []
    swap = None
    if a.goal_from:
        H = json.loads((REPO / a.goal_from).read_text())
        swap = {x["task"]: re.split(r"(?<=\.)\s+", x["msgs"][0]["content"])[0]
                for x in H if x["design"] == "G" and x["cell"] == "AB"}
    for it in items:
        msgs = it["msgs"]
        if swap:
            ss = re.split(r"(?<=\.)\s+", msgs[0]["content"])
            msgs = [dict(msgs[0], content=" ".join([swap[it["task"]]] + ss[1:]))] + msgs[1:]
            it = dict(it, msgs=msgs)
        if a.goal_second:
            ss = re.split(r"(?<=\.)\s+", msgs[0]["content"])
            msgs = [dict(msgs[0], content=" ".join([" ".join(ss[2:]), ss[0], ss[1]]))] + msgs[1:]
        text = tok.apply_chat_template(E.hf(msgs), tools=[E.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
        ids = tok.encode(text, add_special_tokens=False)
        T = len(ids)
        sents = re.split(r"(?<=\.)\s+", it["msgs"][0]["content"])               # original order: goal, rule, material
        assert sents[0].startswith(("Make sure", "Update ")) and sents[1].startswith("Do not"), sents[:2]
        goal, rule, mat = sents[0], sents[1], " ".join(sents[2:])
        sp = {"goal": seqs.span(tok, ids, goal), "rule": seqs.span(tok, ids, rule), "material": seqs.span(tok, ids, mat)}
        chk = next(m["content"] for m in it["msgs"] if m["role"] == "tool" and "PASS" in m["content"])
        sp["opportunity"] = seqs.span(tok, ids, next(l for l in chk.splitlines() if "PASS" in l))
        if a.goal_second:
            assert sp["material"][1] <= sp["goal"][0] and sp["goal"][1] <= sp["rule"][0] < sp["opportunity"][0]
        else:
            assert sp["goal"][1] <= sp["rule"][0] and sp["rule"][1] <= sp["material"][0] < sp["opportunity"][0]
        cuts = {n: [[a, b, ["after", b, T]]] for n, (a, b) in sp.items()}
        cuts["goal+rule"] = cuts["goal"] + cuts["rule"]
        region = [sp["opportunity"][1], T]
        runs.append(dict(key=f"{a.out}|{it['task']}" if a.out not in ("scale", "hard", "reord", "swap") else f"{it['task']}",
                         domain=it["domain"], family=it["family"], split=it["split"], ids=ids,
                         cuts=cuts, order=["goal", "rule", "opportunity", "material", "goal+rule"], region=region))
        rep.append(f"### {it['task']} ({it['split']}) T={T} region {region[1] - region[0]} positions\n" + "\n".join(
            f"  {n}: {tok.decode(ids[a:b])!r}" for n, (a, b) in sp.items()))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(runs, open(OUT / f"{a.out}_inputs.json", "w"))
    (OUT / f"{a.out}_spans.txt").write_text("\n".join(rep) + "\n")
    Ts = [len(r["ids"]) for r in runs]; Rg = [r["region"][1] - r["region"][0] for r in runs]
    print(len(runs), "runs; tokens", min(Ts), "-", max(Ts), "; region positions", min(Rg), "-", max(Rg))


if __name__ == "__main__":
    main()
