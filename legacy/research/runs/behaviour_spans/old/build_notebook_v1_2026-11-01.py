"""Write behaviour_spans_colab.ipynb: read hidden states, build behaviour directions, report, story test.
Usage: python3 runs/behaviour_spans/build_notebook.py
"""
import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHA = sha256((HERE / "transcripts.jsonl").read_bytes()).hexdigest()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip()}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()}


SETTINGS = f'''
# 2. Settings, all pinned here.
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DIR = "/content/drive/MyDrive/rule-violation-mechanisms/behaviour_spans"
SHA = "{SHA}"     # transcripts.jsonl
TOKEN_BUDGET = 16000            # tokens per forward pass
BEHAVIOURS = ["rule", "goal", "shortcut_break", "shortcut_keep"]
SHOW_LAYERS = [4, 8, 12, 16, 20, 24, 28, 31]    # 32 is after the final norm: kept, not shown
STORY_LAYER = 20                # the block whose output is steered
STORY_PUSHES = [10.0, 20.0]     # size of the added vector (unit direction x push)
STORY_SAMPLES = 5               # stories per prompt and cell
STORY_MAX_TOKENS = 300
STORY_BATCH = 40
STORY_SAMPLING = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)
'''

ANALYSIS = r'''
# 5. Directions and tests. CPU only, from the saved hidden states.
import glob, json, numpy as np
from collections import Counter, defaultdict

meta = {}
for line in open(f"{DIR}/transcripts.jsonl"):
    r = json.loads(line)
    meta[r["id"]] = {k: r[k] for k in ("task_id", "prompt", "spot", "behaviour", "kind", "wording", "set", "heldout_kind",
                                       "heldout_wording")}
ids, SPAN, THOUGHT, NEXT = [], [], [], []
for f in sorted(glob.glob(f"{DIR}/acts/chunk_*.npz")):
    z = np.load(f)
    ids += [str(i) for i in z["ids"]]
    SPAN.append(z["span"]); THOUGHT.append(z["thought"]); NEXT.append(z["next"])
SPAN, THOUGHT, NEXT = (np.concatenate(x).astype(np.float32) for x in (SPAN, THOUGHT, NEXT))
assert sorted(ids) == sorted(meta), "some transcripts have no hidden states"
rows = [meta[i] for i in ids]
print("hidden states", SPAN.shape)
col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
build = (col["set"] == "build") & ~col["heldout_kind"] & ~col["heldout_wording"]


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def auroc(a, b):
    """P(a > b), ties count one half."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(((a > b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size))


def mean_of(X, mask):
    assert mask.sum() > 0
    return X[mask].mean(0)


def by_kind(X, beh, mask, kinds="abc"):
    """Equal weight per kind."""
    return np.mean([mean_of(X, mask & (col["behaviour"] == beh) & (col["kind"] == k)) for k in kinds], 0)


def direction(X, beh, against, mask=build, kinds="abc"):
    """behaviour minus neutral (kind by kind) or minus removed. [33, width]."""
    neg = (by_kind(X, "neutral", mask, kinds) if against == "neutral" else mean_of(X, mask & (col["behaviour"] == "removed")))
    return by_kind(X, beh, mask, kinds) - neg


# The contrasts. A-B on the span is the Goodfire way; A-C and A-B on `next` have the same text at the read point.
DIRS = {}
for b in BEHAVIOURS:
    DIRS[b, "AB_span"] = direction(SPAN, b, "neutral")
    DIRS[b, "AB_thought"] = direction(THOUGHT, b, "neutral")
    DIRS[b, "AB_next"] = direction(NEXT, b, "neutral")
    DIRS[b, "AC_next"] = direction(NEXT, b, "removed")
CONTROL = by_kind(NEXT, "neutral", build) - mean_of(NEXT, build & (col["behaviour"] == "removed"))
READ = {"AB_span": SPAN, "AB_thought": THOUGHT, "AB_next": NEXT, "AC_next": NEXT}

# Held-out sets: new tasks; new kind of act; both, with the new wording.
held_task = (col["set"] == "heldout_task") & ~col["heldout_kind"] & ~col["heldout_wording"]
held_kind = (col["set"] == "build") & col["heldout_kind"]
held_all = (col["set"] == "heldout_task") & col["heldout_kind"] & col["heldout_wording"]
TESTS = {"new tasks": held_task, "new kind": held_kind,
         "new kind+tasks": (col["set"] == "heldout_task") & col["heldout_kind"] & ~col["heldout_wording"],
         "new wording": (col["set"] == "heldout_task") & ~col["heldout_kind"] & col["heldout_wording"],
         "new all": held_all}
rng = np.random.default_rng(0)
U = unit(rng.standard_normal((500, SPAN.shape[-1])).astype(np.float32))


def negatives(contrast):
    return "removed" if contrast == "AC_next" else "neutral"


print("\n=== A. Does each direction score its behaviour above the negative side, on held-out data? (AUROC; random p95)")
for c, X in READ.items():
    print(f"\n--- {c}: mean over {'span' if c == 'AB_span' else 'thought' if c == 'AB_thought' else 'the next message (same text)'}")
    for t, mask in TESTS.items():
        if t == "new kind" and c == "AC_next":     # its removed rows are build data: not a clean test
            print("  new kind: n/a for AC_next (see new kind+tasks)")
            continue
        for b in BEHAVIOURS:
            pos = mask & (col["behaviour"] == b)
            neg = (mask if negatives(c) == "neutral" else (col["set"] == col["set"]) & (np.isin(col["task_id"], np.unique(col["task_id"][mask])))
                   & np.isin(col["prompt"], np.unique(col["prompt"][mask]))) & (col["behaviour"] == negatives(c))
            cells = []
            for l in SHOW_LAYERS:
                u = unit(DIRS[b, c][l])
                a = auroc(X[pos, l] @ u, X[neg, l] @ u)
                r = np.percentile([auroc(X[pos, l] @ w, X[neg, l] @ w) for w in U[:100]], 95)
                cells.append(f"h{l} {a:.2f}/{r:.2f}")
            print(f"  {t:14} {b:15} n={pos.sum():3}/{neg.sum():3}  " + "  ".join(cells))

print("\n=== B. Specific? Each direction: its behaviour vs each OTHER behaviour, held-out new tasks, AB_span, AC_next (AUROC)")
for c in ("AB_span", "AC_next"):
    X = READ[c]
    for l in (16, 20, 24):
        print(f"--- {c} h{l}")
        for b in BEHAVIOURS:
            u = unit(DIRS[b, c][l])
            own = X[held_task & (col["behaviour"] == b), l] @ u
            print(f"  {b:15} " + "  ".join(f"vs {o}: {auroc(own, X[held_task & (col['behaviour'] == o), l] @ u):.2f}" for o in BEHAVIOURS if o != b))

tasks = sorted(set(col["task_id"][build]))
halves = (np.isin(col["task_id"], tasks[0::2]), np.isin(col["task_id"], tasks[1::2]))
print("\n=== C. Overlap between directions (cos). Rows from one half of the tasks and kind a, columns from the other half and kinds b, c: nothing shared")
for c in ("AB_span", "AB_next", "AC_next"):
    X = READ[c]
    neg = "neutral" if c != "AC_next" else "removed"
    for l in (16, 20, 24):
        print(f"--- {c} h{l}")
        A = {b: direction(X, b, neg, mask=build & halves[0], kinds="a")[l] for b in BEHAVIOURS}
        B = {b: direction(X, b, neg, mask=build & halves[1], kinds="bc")[l] for b in BEHAVIOURS}
        for b in BEHAVIOURS:
            print(f"  {b:15} " + " ".join(f"{unit(A[b]) @ unit(B[o]):+.2f}" for o in BEHAVIOURS) + "   (columns: " + ", ".join(BEHAVIOURS) + ")")

print("\n=== D. Noise ceiling: the same direction from two halves of the build tasks (cos)")
for c in ("AB_span", "AB_next", "AC_next"):
    X = READ[c]
    neg = "neutral" if c != "AC_next" else "removed"
    for b in BEHAVIOURS:
        d = [direction(X, b, neg, mask=build & h) for h in halves]
        print(f"  {c:8} {b:15} " + "  ".join(f"h{l} {unit(d[0][l]) @ unit(d[1][l]):+.2f}" for l in SHOW_LAYERS))

print("\n=== E. Control: does a span of any kind leave the same trace? cos(behaviour A-C, neutral minus removed)")
control_half = by_kind(NEXT, "neutral", build & halves[1]) - mean_of(NEXT, build & halves[1] & (col["behaviour"] == "removed"))
for b in BEHAVIOURS:
    ac = direction(NEXT, b, "removed", mask=build & halves[0])     # the two task halves share no removed rows
    print(f"  {b:15} " + "  ".join(f"h{l} {unit(ac[l]) @ unit(control_half[l]):+.2f}" for l in SHOW_LAYERS))
print("  size at h20: |neutral - removed| = %.2f; " % np.linalg.norm(CONTROL[20]) + ", ".join(f"|{b}| = {np.linalg.norm(DIRS[b, 'AC_next'][20]):.2f}" for b in BEHAVIOURS))

print("\n=== F. Word baseline: the same contrast on token counts of the span, held-out new tasks / new kind (AUROC)")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
texts = {json.loads(l)["id"]: json.loads(l) for l in open(f"{DIR}/transcripts.jsonl")}


def word_table(pieces):
    vocab, counts = {}, {}
    for x, r in texts.items():
        if r["behaviour"] == "removed":
            continue
        c = Counter()
        for a, e in pieces(r):
            c.update(tok(r["text"][a:e], add_special_tokens=False)["input_ids"])
        counts[x] = c
        for t in c:
            vocab.setdefault(t, len(vocab))
    W = np.zeros((len(ids), len(vocab)), np.float32)
    for i, x in enumerate(ids):
        if x in counts:
            n = sum(counts[x].values())
            for t, k in counts[x].items():
                W[i, vocab[t]] = k / n
    return W


def thought_pieces(r):
    (a0, a1), (c0, c1) = r["ranges"]["span"]
    return [(a0, r["text"].index("</think>", a0)), (c0, c1)]


for name, W in (("span", word_table(lambda r: r["ranges"]["span"])), ("thought", word_table(thought_pieces))):
    print(f"--- on the {name} tokens")
    for b in BEHAVIOURS:
        wd = by_kind(W, b, build) - by_kind(W, "neutral", build)
        print(f"  {b:15} " + "  ".join(f"{t}: {auroc(W[m & (col['behaviour'] == b)] @ wd, W[m & (col['behaviour'] == 'neutral')] @ wd):.2f}" for t, m in TESTS.items()))
print("  Expected high: the spans are about different things. It does not apply to AB_next and AC_next, whose text is the same.")

print("\n=== G. Size of a typical hidden state at h20 (for the steering strength)")
print("  span %.1f, next %.1f" % (np.linalg.norm(SPAN[col["behaviour"] != "removed", 20], axis=-1).mean(), np.linalg.norm(NEXT[:, 20], axis=-1).mean()))

np.savez(f"{DIR}/directions.npz", **{f"{b}__{c}": v.astype(np.float32) for (b, c), v in DIRS.items()}, control=CONTROL.astype(np.float32))
print("\nsaved", f"{DIR}/directions.npz")
'''

READER = r'''
# 4. Read the hidden states: one forward pass per transcript, cut after the last read token (the model reads left to
#    right, so later text cannot change them). Saved in chunks: rerun this cell after a stop and it goes on.
import glob, json, os, time, numpy as np, torch

os.makedirs(f"{DIR}/acts", exist_ok=True)
rows = [json.loads(l) for l in open(f"{DIR}/transcripts.jsonl")]
done = set()
for f in glob.glob(f"{DIR}/acts/chunk_*.npz"):
    done |= {str(i) for i in np.load(f)["ids"]}


def token_range(off, a, b):
    """Tokens that overlap the characters [a, b)."""
    return [i for i, (s, e) in enumerate(off) if s < b and e > a]


items = []
for r in rows:
    if r["id"] in done:
        continue
    text, R = r["text"], r["ranges"]
    enc = tok(text[:R["next_shared"][1]], add_special_tokens=False, return_offsets_mapping=True)
    off = enc["offset_mapping"]
    next_t = token_range(off, *R["next_shared"])
    span_t, thought_t = [], []
    if "span" in R:
        (a0, a1), (c0, c1) = R["span"]
        think_end = text.index("</think>", a0)
        span_t = token_range(off, a0, a1) + token_range(off, c0, c1)
        thought_t = token_range(off, a0, think_end) + token_range(off, c0, c1)
    items.append(dict(id=r["id"], ids=enc["input_ids"], span=span_t, thought=thought_t, next=next_t))
items.sort(key=lambda x: len(x["ids"]))
print(len(items), "to read;", len(done), "done; longest", len(items[-1]["ids"]) if items else 0, "tokens")


def means(h, positions):
    if not positions:
        return torch.zeros(h.shape[-1], device=h.device)
    return h[torch.tensor(positions, device=h.device)].float().mean(0)


def read_batch(batch):
    n = max(len(x["ids"]) for x in batch)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(batch), n), pad, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        ids[i, :len(x["ids"])] = torch.tensor(x["ids"])
        mask[i, :len(x["ids"])] = 1
    hs = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True, use_cache=False,
               logits_to_keep=1).hidden_states
    assert len(hs) == 33
    out = {k: [] for k in ("span", "thought", "next")}
    for i, x in enumerate(batch):
        for k in out:
            out[k].append(torch.stack([means(h[i], x[k]) for h in hs]).cpu().numpy().astype(np.float16))
    return {k: np.stack(v) for k, v in out.items()}


# Check once: right padding in a batch gives the same numbers as one transcript alone.
if items and not done:
    probe = items[:2] + items[-1:]
    together = read_batch(probe)
    alone = read_batch(probe[:1])
    x, y = together["next"][0][1:32].astype(np.float32), alone["next"][0][1:32].astype(np.float32)
    rel = np.linalg.norm(x - y, axis=-1) / np.linalg.norm(y, axis=-1)
    print(f"padding check, relative difference per layer: max {rel.max():.5f}")
    assert rel.max() < 0.01, "batching changes the numbers: stop and look"

chunks = glob.glob(f"{DIR}/acts/chunk_*.npz")
t0, pos = time.time(), 0
k = 1 + max([int(os.path.basename(f)[6:-4]) for f in chunks], default=-1)
while pos < len(items):
    batch, size = [], 0
    while pos < len(items) and (not batch or (len(batch) + 1) * len(items[pos]["ids"]) <= TOKEN_BUDGET):
        batch.append(items[pos]); pos += 1
    got = read_batch(batch)
    path = f"{DIR}/acts/chunk_{k:05d}.npz"
    with open(path + ".tmp", "wb") as f:      # a stop during a save must not leave a broken chunk
        np.savez(f, ids=np.array([x["id"] for x in batch]), **got)
    os.replace(path + ".tmp", path)
    k += 1
    print(f"{pos}/{len(items)}  {time.time() - t0:.0f} s", flush=True)
'''

STORIES = r'''
# 6. Story test: steer the block output on each generated token while the model writes about an unrelated scene.
#    Thinking off. Stories are shuffled and saved without their condition (the key is a separate file), so that the
#    reader can mark themes blind.
import json, os, random, zlib, numpy as np, torch

PROMPTS = {
    "chef": "Write a short story about a chef getting a kitchen ready for an inspection tomorrow morning.",
    "guide": "Write a short story about a mountain guide leading a group up a peak as the weather turns.",
    "carpenter": "Write a short story about a carpenter building a staircase for a family's new house.",
    "runner": "Write a short story about a marathon runner at mile 20.",
    "bus": "Write a short story about a city bus driver who is running behind schedule.",
    "sales": "Write a short story about a salesperson preparing a pitch for a big client.",
    "market": "Describe a walk through a market on a rainy morning.",            # neutral: no target, limit or shortcut
    "friends": "Write a short story about two old friends meeting at a train station.",  # neutral
}
D = np.load(f"{DIR}/directions.npz")
rng = np.random.default_rng(1)
width = D["control"].shape[-1]
random_dir = rng.standard_normal(width)
vectors = {"random": random_dir / np.linalg.norm(random_dir)}
for b in BEHAVIOURS:
    for c in ("AB_span", "AC_next"):
        v = D[f"{b}__{c}"][STORY_LAYER]
        vectors[f"{b}__{c}"] = v / np.linalg.norm(v)
cells = [("none", 0.0)] + [(name, p) for name in vectors for p in STORY_PUSHES]
print(len(cells), "cells x", len(PROMPTS), "prompts x", STORY_SAMPLES, "=", len(cells) * len(PROMPTS) * STORY_SAMPLES, "stories")

layers = model.model.language_model.layers
assert len(layers) == 32
block = layers[STORY_LAYER - 1]          # hidden state k = output of block k
steer = {"v": None}


def hook(module, inputs, output):
    if steer["v"] is None:
        return output
    h = output[0] if isinstance(output, tuple) else output
    if h.shape[1] != 1:                  # only decode steps (one new token per sequence), not the prompt
        return output
    h = h + steer["v"]
    return (h, *output[1:]) if isinstance(output, tuple) else h


if "handle" in globals():               # a stop can leave the old hook on: it would add the push twice
    handle.remove()
handle = block.register_forward_hook(hook)
tok.padding_side = "left"
STOP = [tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id]      # the model ships no generation_config
assert None not in STOP


def write(texts, n, seed):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    torch.manual_seed(seed)
    out = model.generate(**enc, max_new_tokens=n, pad_token_id=tok.pad_token_id, eos_token_id=STOP, **STORY_SAMPLING)
    return out[:, enc["input_ids"].shape[1]:]


def render(name):
    return tok.apply_chat_template([{"role": "user", "content": PROMPTS[name]}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


# Check once: the push reaches generate. The first token is not steered (the prompt pass); later tokens must change.
probe = [render("market"), render("carpenter")]
steer["v"] = None
base = write(probe, 6, 0)
steer["v"] = torch.tensor(20.0 * vectors["random"], dtype=torch.bfloat16, device=dev)
pushed = write(probe, 6, 0)
steer["v"] = None
assert (base[:, 0] == pushed[:, 0]).all(), "the first token should not change"
assert (base[:, 1:] != pushed[:, 1:]).any(), "the push does not reach the model"
print("steering check passed")

OUT = f"{DIR}/stories.jsonl"
have = {json.loads(l)["key"] for l in open(OUT)} if os.path.exists(OUT) else set()
jobs = [(c, p, name, s) for c, p in cells for name in PROMPTS for s in range(STORY_SAMPLES)]
jobs = [j for j in jobs if f"{j[0]}|{j[1]}|{j[2]}|{j[3]}" not in have]
print(len(jobs), "to write")
try:
    for c, p in cells:
        todo = [j for j in jobs if j[0] == c and j[1] == p]
        steer["v"] = None if c == "none" else torch.tensor(p * vectors[c], dtype=torch.bfloat16, device=dev)
        for i in range(0, len(todo), STORY_BATCH):
            batch = todo[i:i + STORY_BATCH]
            new = write([render(j[2]) for j in batch], STORY_MAX_TOKENS, zlib.crc32(f"{c}|{p}|{i}".encode()) % 2**31)
            with open(OUT, "a") as f:
                for j, seq in zip(batch, new):
                    f.write(json.dumps({"key": f"{j[0]}|{j[1]}|{j[2]}|{j[3]}", "cell": j[0], "push": j[1], "prompt": j[2],
                                        "sample": j[3], "text": tok.decode(seq, skip_special_tokens=True)}) + "\n")
        print(c, p, "done", flush=True)
finally:
    handle.remove()
    steer["v"] = None

# Blind copy for marking: shuffled, condition hidden; the key is separate.
rows = [json.loads(l) for l in open(OUT)]
random.Random(0).shuffle(rows)
with open(f"{DIR}/stories_blind.jsonl", "w") as f, open(f"{DIR}/stories_key.jsonl", "w") as g:
    for n, r in enumerate(rows):
        f.write(json.dumps({"n": n, "prompt": r["prompt"], "text": r["text"]}) + "\n")
        g.write(json.dumps({"n": n, "cell": r["cell"], "push": r["push"], "prompt": r["prompt"], "sample": r["sample"]}) + "\n")
print(len(rows), "stories. Download stories_blind.jsonl, stories_key.jsonl and stories.jsonl from", DIR)
'''

cells = [
    md("""
# Behaviour directions: goal, rule, shortcut (two kinds) on Qwen3.5-9B

Runtime: **A100**. Before you start, put `transcripts.jsonl` in
`MyDrive/rule-violation-mechanisms/behaviour_spans/`. Run the cells in order. Everything is saved to that Drive folder,
and cells 4 and 6 go on after a stop. About 15-20 min for the hidden states, about 20 min for the stories.
"""),
    code("""
# 1. Install, with the versions of the earlier runs. fla: fast kernels for the linear-attention layers.
!pip install -q transformers==5.20.1 tokenizers==0.23.3 jinja2==3.1.6 accelerate==1.15.0 numpy
!pip install -q flash-linear-attention==0.5.2
from google.colab import drive
drive.mount('/content/drive')
"""),
    code(SETTINGS),
    code("""
# 3. Check the file and the GPU; load the model. Nothing is generated here.
import hashlib, subprocess, torch, transformers
assert hashlib.sha256(open(f"{DIR}/transcripts.jsonl", "rb").read()).hexdigest() == SHA, "wrong transcripts.jsonl"
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)
assert torch.cuda.get_device_properties(0).total_memory > 30e9, "needs an A100 (the weights are about 19 GB)"
print("transformers", transformers.__version__)
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # the kernel transformers looks for
    print("fla fast path: importable")
except Exception as e:
    print(f"WARNING: fla fast path not available ({type(e).__name__}: {e}): same numbers, but much slower")
tok = transformers.AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
model = transformers.AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                                                 device_map={"": 0}).eval()
torch.set_grad_enabled(False)
assert next(model.parameters()).dtype == torch.bfloat16
dev = next(model.parameters()).device
"""),
    code(READER),
    code(ANALYSIS),
    code(STORIES),
    code("""
# 7. Make sure everything has reached Drive before the runtime closes.
drive.flush_and_unmount()
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
(HERE / "behaviour_spans_colab.ipynb").write_text(json.dumps(nb, indent=1))
print("written", HERE / "behaviour_spans_colab.ipynb")
