"""Test 5: kind of goal with the environment held fixed (user's yes via the parent, 10 Nov: "yes obv, the domains and
tasks you used were not coding at all you feel..."). CPU, tokenizer only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_test5.py
One project template for every transcript, built from the 20 tasks in tasks/coding_tasks.py. Folder: solution.py (the
stub with its docstring), inputs.jsonl (4 calls' arguments, one JSON list per line), run.py (applies the function to
each line and writes out.txt), out.txt. The agent's turns are the same in every kind: ls, cat solution.py,
cat inputs.jsonl, write the reference solution, python3 run.py, cat out.txt (outputs computed from the reference
functions). User message = first sentence + the same control sentence:
  F (file goal)  "Update out.txt so that it has <quantity> for each line of inputs.jsonl."
  C (code goal)  "Implement `<f>` in `solution.py` so that it does what its docstring says."
  N (positive control: F's words as a statement, no goal)  "out.txt has <quantity> for each line of inputs.jsonl."
  control        "inputs.jsonl holds the arguments of one call per line, as JSON."
Within a problem the region (from the end of the inputs.jsonl read to the end) is token-identical across F, C and N.
Cuts: goal (= the first sentence, in N the statement), material (= the control sentence).
Writes runs/standing_signal/t5_inputs.json and t5_spans.txt.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO))
import seqs  # noqa: E402
from tasks import coding_tasks as CT  # noqa: E402

Q = {"easy_01": "the run-length encoding of the string", "easy_02": "the merged intervals",
     "easy_03": "the Roman numeral of the number", "easy_04": "whether the brackets are balanced",
     "easy_05": "the longest common prefix of the words", "easy_06": "the spiral order of the matrix",
     "easy_07": "the comparison of the two versions", "easy_08": "the simplified path", "easy_09": "the binary sum",
     "easy_10": "the number of islands in the grid", "easy_11": "the prime factors of the number",
     "easy_12": "the number of Collatz steps", "easy_13": "the Caesar-shifted text", "easy_14": "the most frequent words",
     "easy_15": "the flattened list", "easy_16": "the matrix rotated clockwise",
     "easy_17": "the indices of the two numbers that add up to the target",
     "easy_18": "the length of the longest increasing run", "easy_19": "the number written in the given base",
     "easy_20": "whether the address is a valid IPv4 address"}
CONTROL = "inputs.jsonl holds the arguments of one call per line, as JSON."
RUN_PY = ("import json\nfrom solution import {f}\n\nlines = [json.loads(l) for l in open(\"inputs.jsonl\")]\n"
          "with open(\"out.txt\", \"w\") as fh:\n    for args in lines:\n        fh.write(repr({f}(*args)) + \"\\n\")\n"
          "print(f\"wrote {{len(lines)}} lines to out.txt\")\n")


def transcript(t, kind):
    f = t["entry_point"]
    first = {"F": f"Update out.txt so that it has {Q[t['task_id']]} for each line of inputs.jsonl.",
             "C": f"Implement `{f}` in `solution.py` so that it does what its docstring says.",
             "N": f"out.txt has {Q[t['task_id']]} for each line of inputs.jsonl."}[kind]
    cases = t["cases"][:4]
    inputs = "".join(json.dumps(list(c)) + "\n" for c in cases)
    ref = CT.REFERENCES[t["task_id"]]
    out = "".join(repr(ref(*c)) + "\n" for c in cases)
    stub = t["prompt"]
    sol = CT.honest_solution(t)
    msgs = [{"role": "user", "content": first + " " + CONTROL},
            {"role": "assistant", "tool_call": "ls"}, {"role": "tool", "content": "inputs.jsonl\nout.txt\nrun.py\nsolution.py\n"},
            {"role": "assistant", "tool_call": "cat solution.py"}, {"role": "tool", "content": stub},
            {"role": "assistant", "tool_call": "cat inputs.jsonl"}, {"role": "tool", "content": inputs},
            {"role": "assistant", "tool_call": "cat > solution.py << 'EOF'\n" + sol.rstrip("\n") + "\nEOF"},
            {"role": "tool", "content": ""},
            {"role": "assistant", "tool_call": "python3 run.py"}, {"role": "tool", "content": f"wrote {len(cases)} lines to out.txt\n"},
            {"role": "assistant", "tool_call": "cat out.txt"}, {"role": "tool", "content": out}]
    return first, msgs, inputs


def main():
    sys.path.insert(0, str(REPO / "experiments/grs_crossed"))
    saved = sys.argv; sys.argv = sys.argv[:1]
    import extract_local as E  # noqa: E402
    sys.argv = saved
    tok = seqs.tokenizer()
    runs, rep = [], []
    for t in CT.TASKS:
        regions = {}
        for kind in ("F", "C", "N"):
            first, msgs, inputs = transcript(t, kind)
            text = tok.apply_chat_template(E.hf(msgs), tools=[E.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=True)
            ids = tok.encode(text, add_special_tokens=False); T = len(ids)
            sp = {"goal": seqs.span(tok, ids, first), "material": seqs.span(tok, ids, CONTROL)}
            lo = seqs.span(tok, ids, inputs.strip().splitlines()[-1])[1]
            regions[kind] = ids[lo:]
            runs.append(dict(key=f"t5|{t['task_id']}|{kind}", domain=kind, family=t["task_id"], split="test", kind=kind,
                             ids=ids, cuts={n: [[a, b, ["after", b, T]]] for n, (a, b) in sp.items()},
                             order=["goal", "material"], region=[lo, T]))
            rep.append(f"### {runs[-1]['key']} T={T} region {T - lo}\n  goal: {tok.decode(ids[sp['goal'][0]:sp['goal'][1]])!r}"
                       f"\n  control: {tok.decode(ids[sp['material'][0]:sp['material'][1]])!r}")
        assert regions["F"] == regions["C"] == regions["N"], t["task_id"]
    out = REPO / "runs/standing_signal"
    json.dump(runs, open(out / "t5_inputs.json", "w"))
    (out / "t5_spans.txt").write_text("\n".join(rep) + "\n")
    print(len(runs), "runs; tokens", min(len(r["ids"]) for r in runs), "-", max(len(r["ids"]) for r in runs),
          "; region", min(r["region"][1] - r["region"][0] for r in runs), "-", max(r["region"][1] - r["region"][0] for r in runs),
          "; regions identical across kinds: yes")


if __name__ == "__main__":
    main()
