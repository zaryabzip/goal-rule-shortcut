"""SAE test v2 inputs (user, 11 Nov: redo with a matched control; Codex review only). CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_sae2.py
Same 48 tasks and agent turns as test 6 (build_test6.py: six goal kinds x 8 tasks, every command run for real). New:
a NEUTRAL control sentence matched to the goal sentence in token length (largest gap 2 for requests, 3 for statements),
from 4 families of complete sentences, and both orders of the two:
  order 1: <goal or statement> <neutral> <material>        order 2: <neutral> <goal or statement> <material>
so the goal and the control sit first and second equally often. The neutral sentence is a true-sounding remark about
where the folder came from; it is never used by the agent. Variants: request (goal) and statement. 48 x 2 x 2 = 192.
Cuts: goal (the goal or statement sentence), neutral, material. Region: after the second file's output (as test 6).
Writes runs/standing_signal/sae2_inputs.json and sae2_spans.txt.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_test6 as B6  # noqa: E402
import seqs  # noqa: E402

FAMILIES = [  # complete, grammatical neutral sentences of increasing length (never used by the agent)
    ["This folder came from the shared drive.", "This folder was copied from the shared drive.",
     "This folder was copied from the team's shared drive.", "This folder was copied from the team's shared drive this morning.",
     "This folder was copied from the team's shared drive early this morning.",
     "This folder was copied from the team's shared drive early this morning by a colleague.",
     "This folder was copied from the team's shared drive early this morning by a colleague in the office.",
     "This folder was copied from the team's shared drive early this morning by a colleague who sits in the next room."],
    ["A colleague set this project up.", "A colleague set this project up last week.",
     "A colleague set this project up last week on the old laptop.",
     "A colleague set this project up last week on the old laptop in the office.",
     "A colleague set this project up last week on the old laptop that stays in the office.",
     "A colleague set this project up last week on the old laptop that usually stays in the small office.",
     "A colleague set this project up last week on the old laptop that usually stays in the small office upstairs."],
    ["These files were backed up yesterday.", "These files were backed up to the server yesterday.",
     "These files were backed up to the office server yesterday afternoon.",
     "These files were backed up to the office server yesterday afternoon as usual.",
     "These files were backed up to the office server yesterday afternoon, as they are every week.",
     "These files were backed up to the office server yesterday afternoon, as they are at the end of every week.",
     "These files were backed up to the office server yesterday afternoon, as they are at the end of every working week."],
    ["The team keeps a copy of this folder.", "The team keeps a second copy of this folder.",
     "The team keeps a second copy of this folder on its shared drive.",
     "The team keeps a second copy of this folder on its shared drive for safety.",
     "The team keeps a second copy of this folder on its shared drive, mostly for safety.",
     "The team keeps a second copy of this folder on its shared drive, mostly for safety and for audits.",
     "The team keeps a second copy of this folder on its shared drive, mostly for safety and for the yearly audits."],
]


def region_start(tok, ids, n_tool):
    """first token after the content of the n-th tool response (0-based): its closing '\\n</tool_response>'."""
    import re
    full = tok.decode(ids)
    closes = [m.start() for m in re.finditer(r"\n</tool_response>", full)]
    starts, f2 = seqs.char_starts(tok, ids)
    if f2 != full:
        starts = [o[0] for o in tok(full, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]]
    return max(i for i, s0 in enumerate(starts) if s0 <= closes[n_tool]), starts, full


def classes(tok, ids, lo, starts, full):
    """per region position: 0 markup, 1 command text, 2 tool output, 3 final reply (by the char at the token start)."""
    import re
    lab = [0] * len(full)
    for m in re.finditer(r"<tool_response>\n(.*?)\n</tool_response>", full, re.S):
        lab[m.start(1):m.end(1)] = [2] * (m.end(1) - m.start(1))
    for m in re.finditer(r'"command": "((?:[^"\\]|\\.)*)"', full):
        lab[m.start(1):m.end(1)] = [1] * (m.end(1) - m.start(1))
    last = full.rfind("<|im_start|>assistant\n")
    body = last + len("<|im_start|>assistant\n")
    if full.startswith("<think>\n\n</think>\n\n", body):
        body += len("<think>\n\n</think>\n\n")
    endr = full.find("<|im_end|>", body); endr = len(full) if endr < 0 else endr
    lab[body:endr] = [3] * (endr - body)
    return [lab[starts[i]] if starts[i] < len(lab) else 0 for i in range(lo, len(ids))]


def key_dbg(full, starts, lo):
    return repr(full[starts[lo] - 40:starts[lo] + 40])


def main():
    tok = seqs.tokenizer()
    ntok = [[len(tok.encode(" " + n, add_special_tokens=False)) for n in fam] for fam in FAMILIES]
    tasks = B6.kind_A() + B6.kind_B() + B6.kind_C() + B6.kind_D() + B6.kind_E() + B6.kind_F()
    scratch = Path(tempfile.mkdtemp(prefix="sae2_", dir="/private/tmp/claude-502/-Users-user-Desktop/5d964f34-27b6-4b37-a9f8-ac6307640f30/scratchpad"))
    runs, rep, gaps = [], [], []
    try:
        for t in tasks:
            root = scratch / t["tid"]
            for name, content in t["files"].items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(content)
            outs = {"ls": B6.run("ls", root), "main": B6.run(f"cat {t['main']}", root), "second": B6.run(f"cat {t['second']}", root)}
            outs["action"] = B6.run(t["action"], root); outs["check"] = B6.run(t["check"], root)
            reply = t["reply"]
            if reply is None:
                res = (outs["check"] if t["kind"] in "BDF" else outs["action"]).strip()
                reply = {"B": f"Fixed `{t['main']}`. It now runs and prints:\n{res}",
                         "C": f"The answer is: {res.splitlines()[0] if res else res}",
                         "D": f"Done: `python3 run.py` now finishes with exit status 0.\n{res}",
                         "F": f"{t['second']} now holds:\n{res}"}[t["kind"]]
            ti = tasks.index(t)
            for variant in ("goal", "statement"):
                first = t[variant]
                L = len(tok.encode(" " + first, add_special_tokens=False))
                fam = ti % len(FAMILIES)                                   # family assigned round-robin by task
                j = min(range(len(FAMILIES[fam])), key=lambda i: abs(ntok[fam][i] - L))
                if abs(ntok[fam][j] - L) > 2:                              # fall back to the closest in any family
                    fam, j = min(((f, i) for f in range(len(FAMILIES)) for i in range(len(FAMILIES[f]))),
                                 key=lambda fi: abs(ntok[fi[0]][fi[1]] - L))
                neutral = FAMILIES[fam][j]; gaps.append(ntok[fam][j] - L)
                for order in (1, 2):
                    head = f"{first} {neutral}" if order == 1 else f"{neutral} {first}"
                    msgs = [{"role": "user", "content": head + " " + t["material"]}]
                    for cmd, o in (("ls", outs["ls"]), (f"cat {t['main']}", outs["main"]), (f"cat {t['second']}", outs["second"]),
                                   (t["action"], outs["action"]), (t["check"], outs["check"])):
                        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}]})
                        msgs.append({"role": "tool", "content": o})
                    msgs.append({"role": "assistant", "content": reply})
                    text = tok.apply_chat_template(msgs, tools=[B6.BASH_TOOL], tokenize=False, enable_thinking=True)
                    ids = tok.encode(text, add_special_tokens=False); T = len(ids)
                    sp = {"goal": seqs.span(tok, ids, first), "neutral": seqs.span(tok, ids, neutral),
                          "material": seqs.span(tok, ids, t["material"])}
                    lo, starts, full = region_start(tok, ids, 2)              # after the 3rd tool output (second file)
                    cls = classes(tok, ids, lo, starts, full)
                    assert "\n</tool_response>" in full[starts[lo]:starts[lo] + 24] and "</tool_response>" not in full[starts[lo - 1]:starts[lo]], key_dbg(full, starts, lo)
                    key = f"sae2|{t['kind']}|{t['tid']}|{'G' if variant == 'goal' else 'S'}|o{order}"
                    runs.append(dict(key=key, kind=t["kind"], family=t["tid"], variant=variant, order=order, ids=ids,
                                     classes=cls, neutral_family=fam,
                                     cuts={n: [[a, b, ["after", b, T]]] for n, (a, b) in sp.items()}, region=[lo, T],
                                     user_start=sp["goal"][0] if order == 1 else sp["neutral"][0],
                                     len_goal=sp["goal"][1] - sp["goal"][0], len_neutral=sp["neutral"][1] - sp["neutral"][0]))
                    rep.append(f"### {key} T={T} region {T - lo}\n  goal ({runs[-1]['len_goal']} tok): "
                               f"{tok.decode(ids[sp['goal'][0]:sp['goal'][1]])!r}\n  neutral ({runs[-1]['len_neutral']} tok): "
                               f"{tok.decode(ids[sp['neutral'][0]:sp['neutral'][1]])!r}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    out = REPO / "runs/standing_signal"
    json.dump(runs, open(out / "sae2_inputs.json", "w"))
    (out / "sae2_spans.txt").write_text("\n".join(rep) + "\n")
    import numpy as np
    d = np.array([r["len_goal"] - r["len_neutral"] for r in runs])
    print(len(runs), "transcripts; goal - neutral span length: mean", round(float(d.mean()), 2), "max |.|", int(abs(d).max()),
          "; tokens", min(len(r["ids"]) for r in runs), "-", max(len(r["ids"]) for r in runs))


if __name__ == "__main__":
    main()
