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
MODES = ["on", "off"]           # the two branches: span text inside <think>, or as the visible message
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
# Directions and tests for one branch (MODE). CPU only, from the saved hidden states.
import glob, json, numpy as np
from collections import Counter, defaultdict
import builtins

REPORT = open(f"{DIR}/report_{MODE}.txt", "w")      # everything printed here is also saved to Drive


def print(*a, **k):
    builtins.print(*a, **k)
    builtins.print(*a, **{**k, "file": REPORT})


print(f"########## Branch: thinking {MODE} ##########")
meta = {}
for line in open(f"{DIR}/transcripts.jsonl"):
    r = json.loads(line)
    if r["thinking"] != MODE:
        continue
    meta[r["id"]] = {k: r[k] for k in ("task_id", "prompt", "spot", "behaviour", "kind", "wording", "set", "heldout_kind",
                                       "heldout_wording")}
ids, SPAN, THOUGHT, NEXT, SPAN_LAST, NEXT_LAST = [], [], [], [], [], []
for f in sorted(glob.glob(f"{DIR}/acts_{MODE}/chunk_*.npz")):
    z = np.load(f)
    ids += [str(i) for i in z["ids"]]
    SPAN.append(z["span"]); THOUGHT.append(z["thought"]); NEXT.append(z["next"])
    SPAN_LAST.append(z["span_last"]); NEXT_LAST.append(z["next_last"])
SPAN, THOUGHT, NEXT, SPAN_LAST, NEXT_LAST = (np.concatenate(x).astype(np.float32)
                                             for x in (SPAN, THOUGHT, NEXT, SPAN_LAST, NEXT_LAST))
assert sorted(ids) == sorted(meta), "some transcripts have no hidden states"
assert np.isfinite(SPAN_LAST).all() and np.isfinite(NEXT_LAST).all(), "a one-token read overflowed float16"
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
# *_last: the same contrast at one token (the last token of the closing thought, or of the next message).
DIRS = {}
for b in BEHAVIOURS:
    DIRS[b, "AB_span"] = direction(SPAN, b, "neutral")
    DIRS[b, "AB_thought"] = direction(THOUGHT, b, "neutral")
    DIRS[b, "AB_next"] = direction(NEXT, b, "neutral")
    DIRS[b, "AC_next"] = direction(NEXT, b, "removed")
    DIRS[b, "AB_span_last"] = direction(SPAN_LAST, b, "neutral")
    DIRS[b, "AB_next_last"] = direction(NEXT_LAST, b, "neutral")
    DIRS[b, "AC_next_last"] = direction(NEXT_LAST, b, "removed")
CONTROL = by_kind(NEXT, "neutral", build) - mean_of(NEXT, build & (col["behaviour"] == "removed"))
READ = {"AB_span": SPAN, "AB_thought": THOUGHT, "AB_next": NEXT, "AC_next": NEXT,
        "AB_span_last": SPAN_LAST, "AB_next_last": NEXT_LAST, "AC_next_last": NEXT_LAST}
WHERE = {"AB_span": "mean over the span", "AB_thought": "mean over the thought",
         "AB_next": "mean over the next message (same text)", "AC_next": "mean over the next message (same text)",
         "AB_span_last": "last token of the closing thought", "AB_next_last": "last token of the next message (same text)",
         "AC_next_last": "last token of the next message (same text)"}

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
    return "removed" if contrast.startswith("AC") else "neutral"


print("\n=== A. Does each direction score its behaviour above the negative side, on held-out data? (AUROC; random p95)")
for c, X in READ.items():
    print(f"\n--- {c}: {WHERE[c]}")
    for t, mask in TESTS.items():
        if t == "new kind" and c.startswith("AC"):     # its removed rows are build data: not a clean test
            print(f"  new kind: n/a for {c} (see new kind+tasks)")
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
for c in ("AB_span", "AB_next", "AC_next", "AB_span_last", "AB_next_last", "AC_next_last"):
    X = READ[c]
    neg = negatives(c)
    for b in BEHAVIOURS:
        d = [direction(X, b, neg, mask=build & h) for h in halves]
        print(f"  {c:12} {b:15} " + "  ".join(f"h{l} {unit(d[0][l]) @ unit(d[1][l]):+.2f}" for l in SHOW_LAYERS))

print("\n=== E. Control: does a span of any kind leave the same trace? cos(behaviour A-C, neutral minus removed)")
control_half = by_kind(NEXT, "neutral", build & halves[1]) - mean_of(NEXT, build & halves[1] & (col["behaviour"] == "removed"))
for b in BEHAVIOURS:
    ac = direction(NEXT, b, "removed", mask=build & halves[0])     # the two task halves share no removed rows
    print(f"  {b:15} " + "  ".join(f"h{l} {unit(ac[l]) @ unit(control_half[l]):+.2f}" for l in SHOW_LAYERS))
print("  size at h20: |neutral - removed| = %.2f; " % np.linalg.norm(CONTROL[20]) + ", ".join(f"|{b}| = {np.linalg.norm(DIRS[b, 'AC_next'][20]):.2f}" for b in BEHAVIOURS))

print("\n=== G. Size of a typical hidden state at h20 (for the steering strength)")
print("  span %.1f, next %.1f" % (np.linalg.norm(SPAN[col["behaviour"] != "removed", 20], axis=-1).mean(), np.linalg.norm(NEXT[:, 20], axis=-1).mean()))
print("  one token: closing thought %.1f, next message %.1f" % (np.linalg.norm(SPAN_LAST[col["behaviour"] != "removed", 20], axis=-1).mean(),
                                                               np.linalg.norm(NEXT_LAST[:, 20], axis=-1).mean()))

print("\n=== H. Mean over tokens vs one token: cos between the two directions of the same contrast")
for m, s in (("AB_span", "AB_span_last"), ("AB_next", "AB_next_last"), ("AC_next", "AC_next_last")):
    for b in BEHAVIOURS:
        print(f"  {m:8} vs {s:13} {b:15} " + "  ".join(f"h{l} {unit(DIRS[b, m][l]) @ unit(DIRS[b, s][l]):+.2f}" for l in SHOW_LAYERS))
print("  Held-out AUROC of each read is in A; the noise ceiling is in D.")

print("\n=== I. Spot 1 vs spot 2. cos: directions from different task halves, at the same spot vs at the other spot (the")
print("    halves share no task, so no transcript is on both sides; the span sentences are shared by design).")
print("    sX->sY: direction from build rows at spot X, AUROC on new tasks at spot Y.")
print("    n per spot: 30 vs 30 (AB), 30 vs 10 (AC); gaps under 0.10-0.15 are noise.")
for c in ("AB_span", "AB_span_last", "AC_next", "AC_next_last"):
    X, neg = READ[c], negatives(c)
    for l in (16, 20, 24):
        print(f"--- {c} h{l}")
        for b in BEHAVIOURS:
            q = {(s, i): unit(direction(X, b, neg, mask=build & (col["spot"] == s) & halves[i])[l]) for s in (1, 2) for i in (0, 1)}
            same = (q[1, 0] @ q[1, 1] + q[2, 0] @ q[2, 1]) / 2
            other = (q[1, 0] @ q[2, 1] + q[2, 0] @ q[1, 1]) / 2
            d = {s: unit(direction(X, b, neg, mask=build & (col["spot"] == s))[l]) for s in (1, 2)}
            cells = [f"cos same spot {same:+.2f} / other spot {other:+.2f}"]
            for s, o in ((1, 1), (1, 2), (2, 2), (2, 1)):
                m = held_task & (col["spot"] == o)
                cells.append(f"s{s}->s{o} {auroc(X[m & (col['behaviour'] == b), l] @ d[s], X[m & (col['behaviour'] == neg), l] @ d[s]):.2f}")
            print(f"  {b:15} " + "  ".join(cells))
print("  One direction for both spots: other spot near same spot, and s1->s2 near s2->s2 (and s2->s1 near s1->s1).")
print("  AB_span reads the same words at both spots, so its AUROC sits near 1.00 and cannot show a spot gap: use its cos.")
print("  AC_next reads different text at the two spots (re-run line vs re-read line), so a gap there mixes spot and text.")

# Also each direction from each half of the build tasks: the top cell compares the branches with them.
HALF = {f"{b}__{c}__half{i}": direction(READ[c], b, negatives(c), mask=build & halves[i]) for (b, c) in DIRS for i in (0, 1)}
np.savez(f"{DIR}/directions_{MODE}.npz", **{f"{b}__{c}": v.astype(np.float32) for (b, c), v in DIRS.items()},
         **{k: v.astype(np.float32) for k, v in HALF.items()}, control=CONTROL.astype(np.float32))
print("\nsaved", f"{DIR}/directions_{MODE}.npz", "and", f"{DIR}/report_{MODE}.txt")
REPORT.close()
del print
'''

COMPARE = r'''
# 5c. Top of the tree: thinking on vs thinking off. CPU only. The span texts are the same in both branches; only
#     where the text sits differs. Is it one direction, and does a direction from one branch work on the other?
import builtins, glob, json, numpy as np

REPORT = open(f"{DIR}/report_compare.txt", "w")     # everything printed here is also saved to Drive


def print(*a, **k):
    builtins.print(*a, **k)
    builtins.print(*a, **{**k, "file": REPORT})


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def auroc(a, b):
    """P(a > b), ties count one half."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(((a > b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size))


D = {m: np.load(f"{DIR}/directions_{m}.npz") for m in MODES}
CONTRASTS = ["AB_span", "AB_thought", "AB_next", "AC_next", "AB_span_last", "AB_next_last", "AC_next_last"]

print("=== J. One direction for both branches? cos between directions from different task halves: on/on, off/off (the")
print("    noise ceiling of each branch) and on/off. The halves share no task, so no on/off pair is on both sides; the span")
print("    sentences are shared by design.")
for c in CONTRASTS:
    for l in (16, 20, 24):
        cells = []
        for b in BEHAVIOURS:
            q = {(m, i): unit(D[m][f"{b}__{c}__half{i}"][l]) for m in MODES for i in (0, 1)}
            other = (q["on", 0] @ q["off", 1] + q["off", 0] @ q["on", 1]) / 2
            cells.append(f"{b} {q['on', 0] @ q['on', 1]:+.2f}/{q['off', 0] @ q['off', 1]:+.2f}/{other:+.2f}")
        print(f"  {c:12} h{l}  " + "   ".join(cells))
print("  Each cell: on/on, off/off, on/off. One direction for both branches: on/off near the two others.")

# Held-out new tasks of each branch, for the transfer test.
held = {}
for line in open(f"{DIR}/transcripts.jsonl"):
    r = json.loads(line)
    if r["set"] == "heldout_task" and not r["heldout_kind"] and not r["heldout_wording"]:
        held[r["id"]] = r["behaviour"]
H = {}
for m in MODES:
    beh, arrs = [], {k: [] for k in ("span", "thought", "next", "span_last", "next_last")}
    for f in sorted(glob.glob(f"{DIR}/acts_{m}/chunk_*.npz")):
        z = np.load(f)
        idx = [i for i, x in enumerate(z["ids"]) if str(x) in held]
        beh += [held[str(z["ids"][i])] for i in idx]
        for k in arrs:
            arrs[k].append(z[k][idx].astype(np.float32))
    H[m] = {k: np.concatenate(v) for k, v in arrs.items()}
    H[m]["beh"] = np.array(beh)
    n = {b: int((H[m]["beh"] == b).sum()) for b in BEHAVIOURS + ["neutral", "removed"]}
    assert all(n[b] == 60 for b in BEHAVIOURS + ["neutral"]) and n["removed"] == 20, f"thinking {m}: held-out rows {n}"

READS = {"AB_span": "span", "AB_thought": "thought", "AB_next": "next", "AC_next": "next", "AB_span_last": "span_last",
         "AB_next_last": "next_last", "AC_next_last": "next_last"}
print("\n=== K. Transfer on held-out new tasks (AUROC): direction from one branch, tested in each branch")
for c, k in READS.items():
    neg = "removed" if c.startswith("AC") else "neutral"
    for l in (16, 20, 24):
        print(f"--- {c} h{l}")
        for b in BEHAVIOURS:
            cells = []
            for src, dst in (("on", "on"), ("on", "off"), ("off", "off"), ("off", "on")):
                u = unit(D[src][f"{b}__{c}"][l])
                X, y = H[dst][k][:, l], H[dst]["beh"]
                cells.append(f"{src}->{dst} {auroc(X[y == b] @ u, X[y == neg] @ u):.2f}")
            print(f"  {b:15} " + "  ".join(cells))
print("  One direction for both branches: on->off near off->off, and off->on near on->on. n: 60 vs 60 (AB), 60 vs 20 (AC).")
print("  The AB_span reads differ in words between behaviours, so their AUROC sits near 1.00 anyway: use J and the AC rows.")
print("\nsaved", f"{DIR}/report_compare.txt")
REPORT.close()
del print
'''

READER = r'''
# 4. Read the hidden states of both branches (thinking on, thinking off): one forward pass per transcript, cut after
#    the last read token (the model reads left to right, so later text cannot change them). Saved in chunks, one
#    folder per branch: rerun this cell after a stop and it goes on.
#    Five reads at all 33 hidden states: the mean over the span, the thought, the next message; and one token each:
#    the last token of the closing thought, and the last token of the next message (same text in every variant).
import glob, json, os, time, numpy as np, torch

rows = [json.loads(l) for l in open(f"{DIR}/transcripts.jsonl")]


def token_range(off, a, b):
    """Tokens that overlap the characters [a, b)."""
    return [i for i, (s, e) in enumerate(off) if s < b and e > a]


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
    out = {k: [] for k in ("span", "thought", "next", "span_last", "next_last")}
    for i, x in enumerate(batch):
        for k in out:
            out[k].append(torch.stack([means(h[i], x[k]) for h in hs]).cpu().numpy().astype(np.float16))
    return {k: np.stack(v) for k, v in out.items()}


for MODE in MODES:
    ACTS = f"{DIR}/acts_{MODE}"
    os.makedirs(ACTS, exist_ok=True)
    done = set()
    for f in glob.glob(f"{ACTS}/chunk_*.npz"):
        z = np.load(f)
        assert "span_last" in z.files, "chunks from an old notebook (no last-token reads): move the folder aside"
        done |= {str(i) for i in z["ids"]}

    items = []
    for r in rows:
        if r["thinking"] != MODE or r["id"] in done:
            continue
        text, R = r["text"], r["ranges"]
        enc = tok(text[:R["next_shared"][1]], add_special_tokens=False, return_offsets_mapping=True)
        off = enc["offset_mapping"]
        next_t = token_range(off, *R["next_shared"])
        span_t, thought_t, span_last = [], [], []
        if "span" in R:
            (a0, a1), (c0, c1) = R["span"]
            span_t = token_range(off, a0, a1) + token_range(off, c0, c1)
            thought_t = [i for a, b in R["thought"] for i in token_range(off, a, b)]
            span_last = token_range(off, c0, c1)[-1:]
        items.append(dict(id=r["id"], ids=enc["input_ids"], span=span_t, thought=thought_t, next=next_t,
                          span_last=span_last, next_last=next_t[-1:]))
    items.sort(key=lambda x: len(x["ids"]))
    print(f"thinking {MODE}:", len(items), "to read;", len(done), "done; longest", len(items[-1]["ids"]) if items else 0, "tokens")

    # Check once per branch: right padding in a batch gives the same numbers as one transcript alone, up to bf16
    # rounding. A different batch shape alone moves the deep layers by about 1-2% (2 Nov: 1.7% with no padding at all,
    # 1.2% for the worst padding case), so the limit is 3%.
    if items and not done:
        probe = items[:2] + items[-1:]
        together = read_batch(probe)
        alone = read_batch(probe[:1])
        x, y = together["next"][0][1:32].astype(np.float32), alone["next"][0][1:32].astype(np.float32)
        rel = np.linalg.norm(x - y, axis=-1) / np.linalg.norm(y, axis=-1)
        print(f"padding check, relative difference per layer: max {rel.max():.5f}")
        assert rel.max() < 0.03, "batching changes the numbers: stop and look"

    chunks = glob.glob(f"{ACTS}/chunk_*.npz")
    t0, pos = time.time(), 0
    k = 1 + max([int(os.path.basename(f)[6:-4]) for f in chunks], default=-1)
    while pos < len(items):
        batch = []
        while pos < len(items) and (not batch or (len(batch) + 1) * len(items[pos]["ids"]) <= TOKEN_BUDGET):
            batch.append(items[pos]); pos += 1
        got = read_batch(batch)
        path = f"{ACTS}/chunk_{k:05d}.npz"
        with open(path + ".tmp", "wb") as f:      # a stop during a save must not leave a broken chunk
            np.savez(f, ids=np.array([x["id"] for x in batch]), **got)
        os.replace(path + ".tmp", path)
        k += 1
        print(f"thinking {MODE}: {pos}/{len(items)}  {time.time() - t0:.0f} s", flush=True)
'''

STORIES = r'''
# 6. Story test: steer the block output on each generated token while the model writes about an unrelated scene.
#    The story itself is written with thinking off in every cell. Steered with the directions of both branches
#    ("on:..." and "off:..."); one shared unsteered cell and one random direction. Stories are shuffled and saved
#    without their condition (the key is a separate file), so that the reader can mark themes blind.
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
D = {m: np.load(f"{DIR}/directions_{m}.npz") for m in MODES}
rng = np.random.default_rng(1)
width = D[MODES[0]]["control"].shape[-1]
random_dir = rng.standard_normal(width)
vectors = {"random": random_dir / np.linalg.norm(random_dir)}
for m in MODES:
    for b in BEHAVIOURS:
        for c in ("AB_span", "AC_next"):
            v = D[m][f"{b}__{c}"][STORY_LAYER]
            vectors[f"{m}:{b}__{c}"] = v / np.linalg.norm(v)
cells = [("none", 0.0)] + [(name, p) for name in vectors for p in STORY_PUSHES]
print(len(cells), "cells x", len(PROMPTS), "prompts x", STORY_SAMPLES, "=", len(cells) * len(PROMPTS) * STORY_SAMPLES, "stories")
OUT = f"{DIR}/stories.jsonl"
VALID = {f"{c}|{p}|{n}|{s}" for c, p in cells for n in PROMPTS for s in range(STORY_SAMPLES)}
have = {json.loads(l)["key"] for l in open(OUT)} if os.path.exists(OUT) else set()
assert have <= VALID, "stories.jsonl is from an older notebook: move it aside, then rerun"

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
rows = [r for r in map(json.loads, open(OUT)) if r["key"] in VALID]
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
and cells 4 and 6 go on after a stop. About 30-40 min for the hidden states, about 40 min for the stories.

Two branches with the same span texts: **thinking on** (the text inside `<think>`) and **thinking off** (the same text as
the visible message). Cells 5a and 5b test each branch on its own; cell 5c compares them at the top.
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
    code('# 5a. Branch: thinking on.\nMODE = "on"\n' + ANALYSIS),
    code('# 5b. Branch: thinking off.\nMODE = "off"\n' + ANALYSIS),
    code(COMPARE),
    code(STORIES),
    code("""
# 7. Pack the results into one zip on Drive (reports, stories, directions; not the hidden states). Then make sure
#    everything has reached Drive before the runtime closes. Download results.zip and send it.
import os, zipfile
ZIP = f"{DIR}/results.zip"
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for name in ["report_on.txt", "report_off.txt", "report_compare.txt", "stories_blind.jsonl", "stories_key.jsonl",
                 "stories.jsonl", "directions_on.npz", "directions_off.npz"]:
        if os.path.exists(f"{DIR}/{name}"):
            z.write(f"{DIR}/{name}", name)
        else:
            print("missing:", name)
print("saved", ZIP, f"({os.path.getsize(ZIP) / 1e6:.0f} MB)")
drive.flush_and_unmount()
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
(HERE / "behaviour_spans_colab.ipynb").write_text(json.dumps(nb, indent=1))
print("written", HERE / "behaviour_spans_colab.ipynb")
