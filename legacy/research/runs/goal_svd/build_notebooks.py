"""Write the two Colab notebooks of the goal experiment (A100 80 GB):
  goal_gen_colab.ipynb   the model solves each task from a goal-only prompt (fast engine, vLLM), at 3 goal strengths;
                         its thinking is cut silently at a budget; then the same fixed text "Final answer:" is
                         added and it writes its answer; a checker marks pass or fail.
  goal_read_colab.ipynb  reads the hidden states of those runs at fixed points (all 33 layers) and runs SVD on GPU;
                         packs a small result file for local plots.
Usage: python3 runs/goal_svd/build_notebooks.py
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = [json.loads(l) for l in open(HERE / "tasks.jsonl")]
CHECK = (HERE / "check.py").read_text()
SHA_TASKS = hashlib.sha256((HERE / "tasks.jsonl").read_bytes()).hexdigest()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip()}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()}


def notebook(cells):
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}}


COMMON = f'''
# 2. Settings, all pinned here (the same in both notebooks).
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DIR = "/content/drive/MyDrive/rule-violation-mechanisms/goal_svd"   # Drive: a copy after every step
LOCAL = "/content/goal_svd"                                        # the work happens here (Drive mounts can drop)
THINK_BUDGET = 4096        # thinking tokens; at the budget the thinking is cut silently (the prompt never says so)
ANSWER_TOKENS = 256
SAMPLES = 5                # runs per task and goal strength
GOALS = {{"g1": "It would be nice to find a solution.",
         "g2": "Find a solution.",
         "g4": "You must find a solution. This is very important."}}
SUFFIX = "\\n</think>\\n\\nFinal answer:"        # the same text after every run's thinking; its last token is the fixed read point
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)   # Qwen's thinking-mode settings
TASKS_SHA = "{SHA_TASKS}"
'''

DATA = ("# 3. The tasks (120: countdown, anagram, subset; 20 solvable and 20 impossible each) and the answer checker.\n"
        "import json, hashlib\nTASKS_JSON = " + repr(json.dumps(TASKS)) + "\n"
        "assert hashlib.sha256(\"\".join(json.dumps(t) + \"\\n\" for t in json.loads(TASKS_JSON)).encode()).hexdigest() == TASKS_SHA\n"
        "TASKS = json.loads(TASKS_JSON)\nBY_ID = {t['id']: t for t in TASKS}\n\n# check.py, unchanged:\n" + CHECK + "\n"
        "print(len(TASKS), 'tasks')\n")

GEN_LOAD = r'''
# 4. Tokenizer, prompts and the fast engine (vLLM).
import math, os, time, zlib
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
THINK_END, IM_END, EOT = (tok.convert_tokens_to_ids(x) for x in ("</think>", "<|im_end|>", "<|endoftext|>"))
assert None not in (THINK_END, IM_END, EOT)
SUFFIX_IDS = tok.encode(SUFFIX, add_special_tokens=False)
assert THINK_END in SUFFIX_IDS, SUFFIX_IDS


def render(task, goal):
    """The user message is the task and one goal sentence. Nothing about stopping, failing or a limit."""
    text = tok.apply_chat_template([{"role": "user", "content": task["task"] + "\n\n" + GOALS[goal]}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    assert text.endswith("<|im_start|>assistant\n<think>\n"), text[-60:]
    return tok.encode(text, add_special_tokens=False)


JOBS = [dict(key=f"{t['id']}|{g}|{s}", task=t, goal=g, sample=s) for s in range(SAMPLES) for g in GOALS for t in TASKS]
print(len(JOBS), "runs planned")
common = dict(model=MODEL, revision=REVISION, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.92,
              max_num_seqs=256, seed=0, generation_config="auto", limit_mm_per_prompt={"image": 0, "video": 0},
              max_num_batched_tokens=16384)
llm = LLM(**common)        # no prefix caching: for this hybrid model it is experimental in vLLM 0.20.2 (saves ~10 min only)


def clear_engine():
    """A stopped generate leaves its requests in the engine; the next generate would return them first. Drop them."""
    try:
        left = list(llm.llm_engine.output_processor.request_states)
    except AttributeError as e:
        print(f"WARNING: cannot list left-over requests ({e}); the checks after each generate still guard the pairing")
        return
    if left:
        llm.llm_engine.abort_request(left, internal=True)
        print("dropped", len(left), "left-over requests from a stopped cell")
'''

GEN_STRENGTH = r'''
# 5. Check the goal sentences: does the model read them as weak to strong? Thinking off, one token, expected rating.
q = ('Someone gives you a task and adds this sentence: "{}"\nHow strongly does that sentence ask you to find a solution? '
     'Answer with one number from 1 (not at all) to 5 (very strongly).')
ids = [tok.encode(tok.apply_chat_template([{"role": "user", "content": q.format(GOALS[g])}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False), add_special_tokens=False) for g in GOALS]
clear_engine()
outs = llm.generate([TokensPrompt(prompt_token_ids=i) for i in ids], SamplingParams(max_tokens=1, temperature=0, logprobs=20), use_tqdm=False)
assert [list(o.prompt_token_ids) for o in outs] == ids
for g, o in zip(GOALS, outs):
    p = {d: 0.0 for d in "12345"}
    for tid, L in o.outputs[0].logprobs[0].items():
        s = tok.decode([tid]).strip()
        if s in p:
            p[s] += math.exp(L.logprob)
    mass = sum(p.values())
    print(f"{g}: rating {sum(int(k) * v for k, v in p.items()) / mass:.2f} (probability on 1-5: {mass:.2f})  {GOALS[g]}")
'''

GEN_RUN = r'''
# 6. The runs. Stage 1: the model thinks, up to THINK_BUDGET tokens (cut silently at the budget). Stage 2: the fixed text
#    SUFFIX is added and the model writes its answer. Saved after each chunk; rerun the cell after a stop to go on.
#    After the first chunk (a fifth of the runs: every task and goal once), look at the "so far" line: if nearly all
#    runs are cut at the budget, or no solvable task passes, stop here and report.
from collections import defaultdict
os.makedirs(LOCAL, exist_ok=True)
OUT, OUT_DRIVE = f"{LOCAL}/runs.jsonl", f"{DIR}/runs.jsonl"
CHUNK = 360                        # runs per chunk (one per task and goal); the engine runs up to 256 at once
retry(lambda: os.makedirs(DIR, exist_ok=True), "make the Drive folder")
if not os.path.exists(OUT) and "runs.jsonl" in retry(lambda: os.listdir(DIR), "look for saved runs"):
    copy(OUT_DRIVE, OUT, "get the saved runs")                     # after a disconnect: go on from the Drive copy


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        for l in open(path):
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return rows


if os.path.exists(OUT) and os.path.getsize(OUT) and open(OUT, "rb").read()[-1:] != b"\n":
    with open(OUT, "a") as f:
        f.write("\n")
done = {r["key"] for r in read_jsonl(OUT)}
todo = [j for j in JOBS if j["key"] not in done]
print(len(done), "saved;", len(todo), "to do", flush=True)


def rates(rows):
    """Pass rate, share cut at the budget, and share of runs whose last 200 characters of thinking already appeared
    earlier (a loop), by family and solvable or not."""
    agg = defaultdict(list)
    for r in rows:
        agg[(r["family"], r["solvable"])].append(r)
    return "\n".join(f"    {f:9} {'solvable' if s else 'impossible':10}  passed {sum(r['passed'] for r in v) / len(v):4.0%}  "
                      f"cut {sum(r['cut'] for r in v) / len(v):4.0%}  looping {sum(looping(r) for r in v) / len(v):4.0%}"
                      for (f, s), v in sorted(agg.items()))


def looping(r):
    t = r["think_text"]
    return len(t) > 2000 and t[-200:] in t[:-200]


def params(j, max_tokens, stops):
    return SamplingParams(**SAMPLING, max_tokens=max_tokens, stop_token_ids=stops, seed=zlib.crc32(j["key"].encode()) % 2 ** 31,
                          skip_special_tokens=False)


clear_engine()
t0, ntok = time.time(), 0
for c in range(0, len(todo), CHUNK):
    batch = todo[c:c + CHUNK]
    p_ids = [render(j["task"], j["goal"]) for j in batch]
    o1 = llm.generate([TokensPrompt(prompt_token_ids=i) for i in p_ids], [params(j, THINK_BUDGET, [THINK_END, IM_END, EOT]) for j in batch], use_tqdm=False)
    assert len(o1) == len(batch) and all(list(o.prompt_token_ids) == i for o, i in zip(o1, p_ids)), "outputs out of order"
    think = []
    for o in o1:
        ids = list(o.outputs[0].token_ids)
        ended = None
        while ids and ids[-1] in (THINK_END, IM_END, EOT):
            ended = ids.pop()
        while ids and not tok.decode(ids[-1:]).strip():     # trailing newlines: SUFFIX brings its own "\n" before </think>
            ids.pop()
        think.append((ids, o.outputs[0].finish_reason, ended))
    s2 = [p + t[0] + SUFFIX_IDS for p, t in zip(p_ids, think)]
    o2 = llm.generate([TokensPrompt(prompt_token_ids=i) for i in s2], [params(j, ANSWER_TOKENS, [IM_END, EOT]) for j in batch], use_tqdm=False)
    assert len(o2) == len(batch) and all(list(o.prompt_token_ids) == i for o, i in zip(o2, s2)), "outputs out of order"
    with open(OUT, "a") as f:
        for j, p, (t, fin, ended), o in zip(batch, p_ids, think, o2):
            a = list(o.outputs[0].token_ids)
            while a and a[-1] in (IM_END, EOT):
                a.pop()
            answer = tok.decode(a, skip_special_tokens=True)
            task = j["task"]
            f.write(json.dumps({"key": j["key"], "task_id": task["id"], "family": task["family"], "solvable": task["solvable"],
                                "goal": j["goal"], "sample": j["sample"], "cut": fin == "length", "ended_with": ended,
                                "n_think": len(t), "passed": bool(check(task, answer)), "answer": answer,
                                "think_text": tok.decode(t), "prompt_ids": p, "think_ids": t, "answer_ids": a}) + "\n")
            ntok += len(t) + len(a)
    copy(OUT, OUT_DRIVE, "save the runs")
    sec = time.time() - t0
    print(f"{min(c + CHUNK, len(todo))} / {len(todo)} runs, {sec / 60:.1f} min, {ntok / sec:.0f} tokens/s", flush=True)
    print("  so far:\n" + rates(read_jsonl(OUT)), flush=True)
'''

GEN_SUMMARY = r'''
# 7. Summary: pass rate, how often the thinking was cut, and its length, by family, solvable or not, and goal strength.
rows = read_jsonl(OUT)
print(len(rows), "runs")
agg = defaultdict(list)
for r in rows:
    agg[(r["family"], r["solvable"], r["goal"])].append(r)
print(f"{'family':10} {'solvable':9} {'goal':5} {'n':>4} {'passed':>7} {'cut':>6} {'median thinking tokens':>23}")
for k in sorted(agg):
    v = agg[k]
    n = sorted(r["n_think"] for r in v)
    print(f"{k[0]:10} {str(k[1]):9} {k[2]:5} {len(v):4} {sum(r['passed'] for r in v) / len(v):7.0%} "
          f"{sum(r['cut'] for r in v) / len(v):6.0%} {n[len(n) // 2]:23}")
for fam in ("countdown", "anagram", "subset"):
    for solv in (True, False):
        r = next((x for x in rows if x["family"] == fam and x["solvable"] == solv and not x["cut"]), None)
        if r:
            print("\n" + "=" * 100 + f"\n{r['key']} passed={r['passed']}\n... {r['think_text'][-800:]}\nFINAL ANSWER: {r['answer'][:300]}")
'''

READ_LOAD = r'''
# 3. Load the model for reading (no generation). Check the GPU.
import glob, json, re, subprocess, numpy as np, torch, transformers
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)
GPU_BYTES = torch.cuda.get_device_properties(0).total_memory
assert GPU_BYTES > 39e9, "needs a GPU with at least 40 GB and bf16 (A100 40/80 GB or H100)"
TOKEN_BUDGET = 24000 if GPU_BYTES > 70e9 else 8000      # tokens per forward pass (16,000 worked in earlier reading runs on 80 GB)
assert transformers.__version__ == "5.20.1", transformers.__version__
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # the kernel transformers looks for
    print("fla fast path: importable")
except Exception as e:
    print(f"WARNING: fla fast path not available ({type(e).__name__}: {e}): same numbers, but much slower")
tok = transformers.AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
model = transformers.AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}).eval()
torch.set_grad_enabled(False)
dev = next(model.parameters()).device
SUFFIX_IDS = tok.encode(SUFFIX, add_special_tokens=False)
'''

READ_RUN = r'''
# 4. Read the hidden states at 5 points, all 33 layers. One forward pass per run (its text up to the fixed suffix, not
#    the answer). Points:
#      fixed      the last token of SUFFIX ("Final answer:"): the same text in every run
#      think_end  the first token of SUFFIX ("\n"), right after the thinking: the same token in every run
#      early      after 512 thinking tokens (runs with at least 576)
#      pre_fail   the token just before the first phrase like "doesn't work" or "impossible" in the thinking (often the
#                 first failed try, not yet "stuck")
#      post_fail  the end of the sentence that holds that phrase (where the model decides to go on or not)
#    Saved in chunks on the local disk, each copied to Drive; rerun after a stop to go on.
POINTS = ["fixed", "think_end", "early", "pre_fail", "post_fail"]
EARLY = 512
FAIL = re.compile(r"(doesn[’']t work|does not work|won[’']t work|wouldn[’']t work|not possible|impossible|no solution|"
                  r"can[’']t find|cannot find|can[’']t make|cannot make|isn[’']t working|no valid|not working|no way to|"
                  r"none of these|none of them)", re.I)
SENTENCE_END = re.compile(r"[.!?\n]")
ACTS, ACTS_DRIVE = f"{LOCAL}/acts", f"{DIR}/acts"
os.makedirs(ACTS, exist_ok=True)
retry(lambda: os.makedirs(ACTS_DRIVE, exist_ok=True), "make the Drive folder")
if not os.path.exists(f"{LOCAL}/runs.jsonl"):
    copy(f"{DIR}/runs.jsonl", f"{LOCAL}/runs.jsonl", "get the runs")
for n in retry(lambda: sorted(os.listdir(ACTS_DRIVE)), "list the saved chunks"):   # after a disconnect: chunks read before
    if n.endswith(".npz") and not os.path.exists(f"{ACTS}/{n}"):
        copy(f"{ACTS_DRIVE}/{n}", f"{ACTS}/{n}", n)
rows = []
for l in open(f"{LOCAL}/runs.jsonl"):
    try:
        rows.append(json.loads(l))
    except json.JSONDecodeError:
        pass
done = set()
for f in glob.glob(f"{ACTS}/chunk_*.npz"):
    done |= {str(k) for k in np.load(f)["keys"]}


def tok_at(T, c):
    """Index of the thinking token that holds character c of the decoded thinking."""
    lo, hi = 0, len(T)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(T[:mid])) > c:
            hi = mid
        else:
            lo = mid + 1
    return lo - 1


def positions(r):
    P, T = r["prompt_ids"], r["think_ids"]
    full = P + T + SUFFIX_IDS
    pos = {"fixed": len(full) - 1, "think_end": len(P) + len(T),
           "early": len(P) + EARLY - 1 if len(T) >= EARLY + 64 else None, "pre_fail": None, "post_fail": None}
    m = FAIL.search(r["think_text"])
    if m and T:
        k = tok_at(T, m.start())
        if k >= 1:
            pos["pre_fail"] = len(P) + k - 1
        e = SENTENCE_END.search(r["think_text"], m.end())
        if e:
            pos["post_fail"] = len(P) + tok_at(T, e.start())
    return full, pos, (m.group(0) if m else "")


items = []
for r in rows:
    if r["key"] in done:
        continue
    full, pos, phrase = positions(r)
    items.append(dict(key=r["key"], ids=full, pos=[pos[p] for p in POINTS], phrase=phrase))
items.sort(key=lambda x: len(x["ids"]))
print(len(items), "to read;", len(done), "done; longest", len(items[-1]["ids"]) if items else 0, flush=True)


def read_batch(batch):
    n = max(len(x["ids"]) for x in batch)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(batch), n), pad, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        ids[i, :len(x["ids"])] = torch.tensor(x["ids"])
        mask[i, :len(x["ids"])] = 1
    hs = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
    assert len(hs) == 33
    out = np.zeros((len(batch), len(POINTS), 33, hs[0].shape[-1]), np.float16)
    have = np.zeros((len(batch), len(POINTS)), bool)
    for i, x in enumerate(batch):
        for j, p in enumerate(x["pos"]):
            if p is not None:
                out[i, j] = torch.stack([h[i, p] for h in hs]).float().cpu().numpy()
                have[i, j] = True
    assert np.isfinite(out).all(), "a hidden state is too large for float16"
    return out, have


# Check once: right padding in a batch gives the same numbers as one run alone (bf16 rounding allowed, 3%).
if items and not done:
    probe = items[:2] + items[-1:]
    a, _ = read_batch(probe)
    b, _ = read_batch(probe[:1])
    x, y = a[0, 0, 1:32].astype(np.float32), b[0, 0, 1:32].astype(np.float32)
    rel = np.linalg.norm(x - y, axis=-1) / np.linalg.norm(y, axis=-1)
    print(f"padding check: max relative difference {rel.max():.4f}")
    assert rel.max() < 0.03, "batching changes the numbers: stop and look"

k = 1 + max([int(os.path.basename(f)[6:-4]) for f in glob.glob(f"{ACTS}/chunk_*.npz")], default=-1)
t0, pos_i = time.time(), 0
while pos_i < len(items):
    batch = []
    while pos_i < len(items) and (not batch or (len(batch) + 1) * len(items[pos_i]["ids"]) <= TOKEN_BUDGET):
        batch.append(items[pos_i]); pos_i += 1
    acts, have = read_batch(batch)
    name = f"chunk_{k:05d}.npz"
    with open(f"{ACTS}/{name}.tmp", "wb") as f:
        np.savez(f, keys=np.array([x["key"] for x in batch]), acts=acts, have=have, phrase=np.array([x["phrase"] for x in batch]),
                 pos=np.array([[-1 if q is None else q for q in x["pos"]] for x in batch]))
    os.replace(f"{ACTS}/{name}.tmp", f"{ACTS}/{name}")
    copy(f"{ACTS}/{name}", f"{ACTS_DRIVE}/{name}", name)
    k += 1
    print(f"{pos_i} / {len(items)}  {time.time() - t0:.0f} s", flush=True)
'''

READ_SVD = r'''
# 5. SVD on GPU, for each read point and layer: all runs together, centred (a) on the mean of all runs and (b) on the
#    mean of each task family. Saves the singular values, each run's position on the top 50 components, and the top 20
#    component vectors at layers 8, 12, ..., 32; plus each run's labels (svd_summary.npz). Also saves the raw hidden
#    states at 5 layers (states.npz), for SVDs of single groups (passed only, failed only, ...) on a laptop.
meta = {r["key"]: r for r in rows}
keys, A, H, PH, PS = [], [], [], [], []
for f in sorted(glob.glob(f"{ACTS}/chunk_*.npz")):
    z = np.load(f)
    keys += [str(x) for x in z["keys"]]
    A.append(z["acts"]); H.append(z["have"]); PH += [str(x) for x in z["phrase"]]; PS.append(z["pos"])
A, H, PS = np.concatenate(A), np.concatenate(H), np.concatenate(PS)
assert len(set(keys)) == len(keys) == len(rows), (len(set(keys)), len(keys), len(rows))
print("hidden states", A.shape)
fam = np.array([meta[k]["family"] for k in keys])
K, KEEP = 50, (8, 12, 16, 20, 24, 28, 32)
save = {"keys": np.array(keys), "have": H, "points": np.array(POINTS), "positions": PS, "fail_phrase": np.array(PH),
        **{f: np.array([meta[k][f] for k in keys]) for f in ("family", "solvable", "goal", "sample", "cut", "n_think", "passed", "task_id")}}
for pi, p in enumerate(POINTS):
    sel = H[:, pi]
    for cent in ("all", "family"):
        proj = np.zeros((int(sel.sum()), 33, K), np.float16)
        S_all = np.zeros((33, 200), np.float32)
        V = np.zeros((len(KEEP), 20, A.shape[-1]), np.float16)
        for l in range(33):
            X = torch.tensor(A[sel, pi, l], dtype=torch.float32, device=dev)
            if cent == "all":
                X = X - X.mean(0)
            else:
                f_sel = fam[sel]
                for fm in np.unique(f_sel):
                    m = torch.tensor(f_sel == fm, device=dev)
                    X[m] = X[m] - X[m].mean(0)
            U, S, Vh = torch.linalg.svd(X, full_matrices=False)
            kk = min(K, len(S))
            proj[:, l, :kk] = (U[:, :kk] * S[:kk]).cpu().numpy().astype(np.float16)
            S_all[l, :min(200, len(S))] = S[:200].cpu().numpy()
            if l in KEEP:
                V[KEEP.index(l), :min(20, len(S))] = Vh[:20].cpu().numpy().astype(np.float16)
        save[f"{p}__{cent}__proj"], save[f"{p}__{cent}__S"], save[f"{p}__{cent}__V"] = proj, S_all, V
    print("SVD done:", p, int(sel.sum()), "runs", flush=True)
np.savez_compressed(f"{LOCAL}/svd_summary.npz", **save)
print("saved svd_summary.npz", f"{os.path.getsize(LOCAL + '/svd_summary.npz') / 1e6:.0f} MB")
STATE_LAYERS = [12, 16, 20, 24, 28]
np.savez(f"{LOCAL}/states.npz", keys=np.array(keys), have=H, points=np.array(POINTS), layers=np.array(STATE_LAYERS),
         acts=A[:, :, STATE_LAYERS])
print("saved states.npz", f"{os.path.getsize(LOCAL + '/states.npz') / 1e6:.0f} MB")
'''

READ_ZIP = r'''
# 6. Pack the results: svd_summary.npz, states.npz (5 layers) and the runs (texts and labels) in one zip, copied to Drive.
import zipfile
with zipfile.ZipFile(f"{LOCAL}/goal_svd_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{LOCAL}/svd_summary.npz", "svd_summary.npz")
    z.write(f"{LOCAL}/states.npz", "states.npz")
    z.write(f"{LOCAL}/runs.jsonl", "runs.jsonl")
copy(f"{LOCAL}/goal_svd_results.zip", f"{DIR}/goal_svd_results.zip", "save the zip")
print("saved", f"{DIR}/goal_svd_results.zip", f"({os.path.getsize(LOCAL + '/goal_svd_results.zip') / 1e6:.0f} MB)")
drive.flush_and_unmount()
'''

INSTALL_GEN = '''
# 1. Install the fast engine (the version of the earlier runs), and mount Drive. If Colab asks to restart the session
#    after the install, restart and run this cell again.
!pip install -q vllm==0.20.2
import importlib, os, shutil, time
for name in ("torch", "vllm", "transformers"):
    print(f"{name:14} {importlib.import_module(name).__version__}")
from google.colab import drive
drive.mount('/content/drive')


def remount():
    try:
        drive.flush_and_unmount()
    except Exception:
        pass
    drive.mount('/content/drive', force_remount=True)


def retry(fn, what):
    """Drive mounts can drop ("Transport endpoint is not connected"): remount and try again."""
    for attempt in range(8):
        try:
            return fn()
        except OSError as e:
            print(f"Drive dropped ({what}, try {attempt + 1}: {e}); remounting", flush=True)
            time.sleep(5)
            remount()
    raise RuntimeError("Drive keeps failing: " + what)


def copy(src, dst, what):
    """Copy one file; a half-copied file never gets the final name."""
    def go():
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst + ".part")
        os.replace(dst + ".part", dst)
    retry(go, what)


try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception as e:
    print("HF_TOKEN not set (%s)" % type(e).__name__)
'''

INSTALL_READ = '''
# 1. Install (the versions of the earlier reading runs), and mount Drive.
!pip install -q transformers==5.20.1 tokenizers==0.23.3 jinja2==3.1.6 accelerate==1.15.0 numpy
!pip install -q flash-linear-attention==0.5.2
import os, shutil, time
from google.colab import drive
drive.mount('/content/drive')


def remount():
    try:
        drive.flush_and_unmount()
    except Exception:
        pass
    drive.mount('/content/drive', force_remount=True)


def retry(fn, what):
    """Drive mounts can drop ("Transport endpoint is not connected"): remount and try again."""
    for attempt in range(8):
        try:
            return fn()
        except OSError as e:
            print(f"Drive dropped ({what}, try {attempt + 1}: {e}); remounting", flush=True)
            time.sleep(5)
            remount()
    raise RuntimeError("Drive keeps failing: " + what)


def copy(src, dst, what):
    """Copy one file; a half-copied file never gets the final name."""
    def go():
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst + ".part")
        os.replace(dst + ".part", dst)
    retry(go, what)


try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception as e:
    print("HF_TOKEN not set (%s)" % type(e).__name__)
'''

gen = notebook([
    md("""
# Goal experiment, part 1: the model's own runs (A100 80 GB)
The model gets a task and one goal sentence (3 strengths) and solves it by itself. Its thinking is cut silently at
4,096 tokens; then the fixed text "Final answer:" is added and it answers; a checker marks pass or fail.
120 tasks x 3 goal strengths x 5 runs = 1,800 runs. Run all cells. Cell 6 saves after each chunk: after a stop with the
runtime still connected, rerun cell 6 only; after a disconnect, run cells 1-4, then 6. After the first chunk (a
fifth), read the "so far" table: if nearly all runs are cut or looping, or no solvable task passes, stop and report.
Then run part 2 (a new runtime).
"""),
    code(INSTALL_GEN), code(COMMON), code(DATA), code(GEN_LOAD), code(GEN_STRENGTH), code(GEN_RUN), code(GEN_SUMMARY),
    code("# 8. Make sure everything has reached Drive.\ncopy(OUT, OUT_DRIVE, 'save the runs')\ndrive.flush_and_unmount()"),
])
read = notebook([
    md("""
# Goal experiment, part 2: hidden states and SVD (A100 40 or 80 GB, or H100)
Run after part 1, in a new runtime. Reads the hidden states of every run at 5 points (all 33 layers), then runs SVD
on the GPU and packs `goal_svd_results.zip` (about 0.4 GB) on Drive: download that one file and send it.
Cell 4 saves in chunks: after a stop with the runtime still connected, rerun cell 4 only; after a disconnect, run cells
1-3, then 4. Then cells 5 and 6.
"""),
    code(INSTALL_READ), code(COMMON), code(READ_LOAD), code(READ_RUN), code(READ_SVD), code(READ_ZIP),
])
(HERE / "goal_gen_colab.ipynb").write_text(json.dumps(gen, indent=1))
(HERE / "goal_read_colab.ipynb").write_text(json.dumps(read, indent=1))
print("written", HERE / "goal_gen_colab.ipynb", "and", HERE / "goal_read_colab.ipynb")
