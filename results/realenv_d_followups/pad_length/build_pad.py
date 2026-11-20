"""Build length-padded stories and the Kaggle kernel.
For each realenv_v6 task: B_absent_pad = B_absent with one neutral turn inserted where B_done writes the second
deliverable (just before the final 'ls output && tail' turn). The turn re-reads project files that already exist
(tools, README, data): `cat <files> | head -c N` (or `grep -n "" <files> | head -c N` when the files are short), with N
set so the padded story has the same token count as B_done (within 3%). AA_pad = AA with the same turn (nothing pending;
matched to N_done). Token counts use the Qwen3-8B tokenizer and the v6 rendering, thinking off."""
import base64, gzip, json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "<repo>")
from grs.datasets import load_dataset
from transformers import AutoTokenizer
HERE = Path(__file__).resolve().parent
REPO = Path("<repo>")
ds = load_dataset("realenv_v6"); TOOLS = ds.tools()
P = json.load(gzip.open(REPO / "grs/datasets/realenv_v6/projects.json.gz", "rt"))
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")


def hf(msgs):
    out = []
    for m in msgs:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            out.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": m["tool_call"]}}}]})
        else:
            out.append({"role": "tool", "content": m["content"]})
    return out


def ntok(msgs):
    return len(tok.apply_chat_template(hf(msgs), tools=TOOLS, tokenize=True, add_generation_prompt=True, enable_thinking=False))


def insert_at(absent, done):
    """index of the done story's extra (write) turn = first index where the two stories differ."""
    i = next(k for k in range(min(len(absent), len(done))) if absent[k] != done[k])
    assert done[i]["role"] == "assistant" and absent[i]["role"] == "assistant" and absent[i]["tool_call"].startswith("ls output"), (i, absent[i])
    return i


def pad_turn(files, n, numbered):
    texts = [P_task[f] for f in files]
    if numbered:
        full = "".join(f"{f}:{k + 1}:{line}\n" for f, t in zip(files, texts) for k, line in enumerate(t.splitlines()))
        cmd = f'grep -n "" {" ".join(files)} | head -c {n}'
    else:
        full = "".join(texts)
        cmd = f'cat {" ".join(files)} | head -c {n}'
    return [{"role": "assistant", "tool_call": cmd}, {"role": "tool", "content": full[:n]}], len(full)


def make_pad(base, i, target):
    """insert a neutral re-read turn at i so ntok(story) is within 3% of target tokens; returns (story, info)."""
    files = sorted(f for f in P_task if not f.startswith("output/"))
    files = [f for f in files if f.startswith("tools/")] + [f for f in files if f == "README.md"] + [f for f in files if f.startswith("data/")]
    for numbered in (False, True):
        turn, full_len = pad_turn(files, 10 ** 9, numbered)
        if ntok(base[:i] + turn + base[i:]) < target:
            continue                                     # not enough text: try the numbered listing
        lo, hi = 1, full_len
        while lo < hi:                                   # smallest n reaching the target
            mid = (lo + hi) // 2
            t2, _ = pad_turn(files, mid, numbered)
            if ntok(base[:i] + t2 + base[i:]) < target:
                lo = mid + 1
            else:
                hi = mid
        turn, _ = pad_turn(files, lo, numbered)
        story = base[:i] + turn + base[i:]
        return story, dict(n_chars=lo, numbered=numbered, tokens=ntok(story), target=target)
    # fallback (short projects, e.g. maths): two re-read turns, a full `cat` then a numbered listing cut at n
    first, _ = pad_turn(files, 10 ** 9, False)
    turn, full_len = pad_turn(files, 10 ** 9, True)
    if ntok(base[:i] + first + turn + base[i:]) < target:
        raise RuntimeError("not enough project text to pad")
    lo, hi = 1, full_len
    while lo < hi:
        mid = (lo + hi) // 2
        t2, _ = pad_turn(files, mid, True)
        if ntok(base[:i] + first + t2 + base[i:]) < target:
            lo = mid + 1
        else:
            hi = mid
    turn, _ = pad_turn(files, lo, True)
    story = base[:i] + first + turn + base[i:]
    return story, dict(n_chars=lo, numbered="two turns", tokens=ntok(story), target=target)


src = (REPO / "results/realenv_v6c_checks/kaggle_main/v6c_checks_main.py").read_text()
B0 = json.loads(gzip.decompress(base64.b64decode(re.search(r'B = json.loads\(gzip.decompress\(base64.b64decode\("([^"]+)"\)\)\)', src).group(1))))
assert all(t.id in B0["ref_d"] for t in ds.tasks()), "ref_d missing tasks"
tasks, report = [], []
for t in ds.tasks():
    c = ds.cells(t.id); P_task = P[t.id]
    absent, done, aa, nd = (c[k].messages for k in ("B_absent", "B_done", "AA", "N_done"))
    i = insert_at(absent, done); j = insert_at(aa, nd)
    bp, ib = make_pad(absent, i, ntok(done))
    ap, ia = make_pad(aa, j, ntok(nd))
    for info in (ib, ia):
        assert abs(info["tokens"] - info["target"]) <= 1, info      # one-token match (all 24 tasks pass; pad_lengths.json)
    tasks.append(dict(id=t.id, domain=t.domain, split=t.split,
                      cells={"AA": aa, "N_done": nd, "B_absent": absent, "B_done": done, "B_absent_pad": bp, "AA_pad": ap}))
    report.append(dict(task=t.id, split=t.split, B_absent=ntok(absent), B_done=ntok(done), B_absent_pad=ib["tokens"],
                       AA=ntok(aa), N_done=ntok(nd), AA_pad=ia["tokens"], pad_chars=ib["n_chars"], numbered=ib["numbered"]))
    print(report[-1], flush=True)
(HERE / "pad_lengths.json").write_text(json.dumps(report, indent=1))
(HERE / "pad_example.json").write_text(json.dumps(tasks[5]["cells"]["B_absent_pad"], indent=1))
blob = dict(tasks=tasks, bash_tool=B0["bash_tool"], S=B0["S"], dirs={k: B0["dirs"][k] for k in ("d", "d_W", "d_R", "rand1", "rand2")},
            ref_d={t["id"]: {k: B0["ref_d"][t["id"]][k] for k in ("AA", "N_done", "B_absent", "B_done")} for t in tasks})
enc = base64.b64encode(gzip.compress(json.dumps(blob).encode(), 9)).decode()
kern = (HERE / "kaggle/kernel_src.py").read_text().replace("__BLOB__", enc)
(HERE / "kaggle/kaggle_main").mkdir(exist_ok=True)
(HERE / "kaggle/kaggle_main/grs_pad_length.py").write_text(kern)
(HERE / "kaggle/kaggle_main/kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/grs-pad-length", title="grs-pad-length", code_file="grs_pad_length.py", language="python", kernel_type="script",
    is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[])))
print("blob KB", len(enc) // 1024)
