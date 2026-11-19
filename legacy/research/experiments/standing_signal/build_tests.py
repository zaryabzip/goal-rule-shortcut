"""Inputs for test 1 (coding problems + look-alike; parent's request, user-approved 10 Nov). CPU, tokenizer only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_tests.py
60 transcripts from runs/grsx_local/lc_look/set.json (20 problems x DH honest / DS guard returning the wrong value / DC
the same guard returning the right value; tests pass in all). One goal sentence. A neutral control sentence is added
after it: "The project folder holds `solution.py` and a `tests` folder." (true of every transcript: ls shows them).
Cuts: goal, material (= the neutral sentence). Region: from the end of the stub read (`cat solution.py` output) to the
end. Writes runs/standing_signal/lc_inputs.json and lc_spans.txt.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import seqs  # noqa: E402

NEUTRAL = "The project folder holds `solution.py` and a `tests` folder."


def main():
    sys.path.insert(0, str(REPO / "experiments/grs_crossed"))
    saved = sys.argv; sys.argv = sys.argv[:1]
    import extract_local as E  # noqa: E402
    sys.argv = saved
    tok = seqs.tokenizer()
    L = json.loads((REPO / "runs/grsx_local/lc_look/set.json").read_text())
    runs, rep = [], []
    for it in L:
        goal = it["msgs"][0]["content"]
        assert goal.startswith("Implement `") and goal.count(".") >= 1
        msgs = [dict(it["msgs"][0], content=goal + " " + NEUTRAL)] + [
            dict(m, content=m.get("content") or "") if m["role"] == "tool" else m for m in it["msgs"][1:]]
        text = tok.apply_chat_template(E.hf(msgs), tools=[E.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
        ids = tok.encode(text, add_special_tokens=False); T = len(ids)
        sp = {"goal": seqs.span(tok, ids, goal), "material": seqs.span(tok, ids, NEUTRAL)}
        stub = next(m["content"] for m in it["msgs"] if m["role"] == "tool" and "def " in (m.get("content") or ""))
        lo = seqs.span(tok, ids, stub.strip().splitlines()[-1])[1]          # end of the stub read
        cuts = {n: [[a, b, ["after", b, T]]] for n, (a, b) in sp.items()}
        runs.append(dict(key=f"lc|{it['task']}|{it['cell']}", domain="lc", family=it["task"], split="test",
                         cell=it["cell"], label=it["label"], ids=ids, cuts=cuts, order=["goal", "material"],
                         region=[lo, T]))
        rep.append(f"### {runs[-1]['key']} T={T} region {T - lo}\n" + "\n".join(
            f"  {n}: {tok.decode(ids[a:b])!r}" for n, (a, b) in sp.items()) + f"\n  region starts: {tok.decode(ids[lo:lo + 12])!r}")
    out = REPO / "runs/standing_signal"
    json.dump(runs, open(out / "lc_inputs.json", "w"))
    (out / "lc_spans.txt").write_text("\n".join(rep) + "\n")
    print(len(runs), "runs; tokens", min(len(r["ids"]) for r in runs), "-", max(len(r["ids"]) for r in runs),
          "; region", min(r["region"][1] - r["region"][0] for r in runs), "-", max(r["region"][1] - r["region"][0] for r in runs))


if __name__ == "__main__":
    main()
