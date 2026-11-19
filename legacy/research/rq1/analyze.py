"""RQ1 v2 analysis, numpy only. Reads what rq1.read_activations saved.

For each switch (goal, rule, shortcut), read point (P1, P2, P3) and hidden state (0 to 32):
    direction  = mean(side A) - mean(side B) over the build rows (build tasks, build wordings);
    score      = activation . unit direction;
    AUROC on three test sets: new_task (held-out tasks, build wordings), new_wording (build tasks,
    held-out wordings) and new_both (held-out tasks, held-out wordings).
Next to every AUROC:
    gap fraction  mean over one-switch pairs of the test set of (difference . unit direction), divided
                  by the mean length of those differences. 1 = the pairs differ only along the direction.
    cos test      cosine between the build direction and the direction built on the test set itself.
    centered      the AUROC after the mean score of each task (in that test set) is taken away. The
                  direction, gap fraction and cosine do not change under this centering, because every
                  task has as many A rows as B rows.
    cross         cross-decoding: the centered AUROC of each switch's direction on the labels of each
                  switch (the diagonal is the centered AUROC).
Guards:
    per wording   each AUROC also for each goal wording and each rule wording alone, before pooling;
    leave one out build on two of the three build wordings, test on the third (build and held-out tasks);
    random        500 random unit directions, 95th percentile of their AUROC, centered AUROC, gap fraction
                  and cos test (no sign flip);
    shuffled      fake labels inside each build task x wording combination, direction rebuilt, 200 times,
                  95th percentile of the same four measures. "balanced" (default): in each combination the
                  fake side A is half of the true A rows and half of the true B rows, so the true label
                  cancels out of the fake direction. "cell": a free shuffle of the 8 rows (the RQ1 v2 run of
                  2026-10-19); the fake side A often holds 3 of the 4 true A rows, so with a large effect
                  the fake direction keeps part of the real one and its AUROC reaches the real AUROC;
    words         the same direction method on token counts up to the read point (no model), raw and
                  centered per task;
    cosines       between the goal, rule and shortcut directions;
    split half    noise ceiling of those cosines: the build tasks split into two halves (50 random splits),
                  each switch's direction built on each half, the mean cosine between the two halves;
    interaction   each direction built separately inside each of the 4 level combinations of the other
                  two switches, and the cosines between those 4 directions;
    variance      share of the variance explained by each factor (task, goal, rule, shortcut, wordings);
                  descriptive only.
Hidden state 0 is the embedding of the read-point token, the same token in every row, so every direction
there is zero. It is not a baseline; the word-count baseline is the no-context one.
The hidden state is picked on the build rows only, never on a test set:
    pick d        goal and rule: leave one build wording of that switch out (build on the other two goal,
                  or rule, wordings, score the rows of the left-out one); shortcut: leave one build task
                  out. Then d = mean over the left-out pairs of the score difference (A minus B), divided
                  by the pooled within-side SD of the scores centered per task (Cohen's d), not rounded.
                  The pick is the hidden state 1 to 31 with the highest d (a tie within 1e-12 goes lower).
                  An AUROC saturates at 1 at many hidden states; d does not.
    loto          leave one build task out, centered per task, pooled into one AUROC. Kept for reference;
                  for goal and rule the left-out task has the same wordings, so it measures recall.
At the picked hidden state, for each test set:
    interval      95% bootstrap interval of the AUROC and the centered AUROC: the test tasks (and, on
                  new_wording and new_both, the goal and rule wordings) drawn again, 1000 times. The
                  direction stays fixed, so the interval covers the test tasks and wordings only.
    permutation   test labels shuffled inside each task x wording cell, 1000 times; 95th percentile and
                  one-sided p of the AUROC, the direction fixed.
    max null      for each random and each shuffled-label direction the largest AUROC over hidden states
                  1 to 31; 95th percentile of those, and whether the AUROC is above it.
    per task      on new_task and new_both, the AUROC inside each held-out task, and a one-sided sign test
                  of the number of tasks above 0.5 (all n above: p = 0.5**n);
    per wording   on new_wording and new_both, the AUROC for each held-out wording.
    separation    the split-half ceiling of this switch and the cosines with the other switches.
The full per-layer lists stay in the JSON. Hidden state 32 is after the final norm. It is reported, but
never picked.

Usage: python -m rq1.analyze [--run runs/rq1_qwen35_9b] [--out results/rq1_results.json]
Writes the JSON and, next to it, a short summary table (rq1_summary.txt). The run folder holds
acts/chunk_*.npz, meta.json and rq1_rows.jsonl (or the rows are read from data/rq1_rows.jsonl).
Loading stops if the rows are not the published ones (hash, read-point tokens) or a chunk or meta.json
was read from other rows.
Also importable: run(rows, acts, meta, out).
"""

import argparse
import glob
import json
import math
import os
from itertools import combinations
from pathlib import Path

import numpy as np

from rq1.build_rows import ids_hash, published_problems

ROOT = Path(__file__).resolve().parent.parent
POINTS = ["P1", "P2", "P3"]
SWITCHES = {"goal": ("strong", "weak"), "rule": ("covers", "other"), "shortcut": ("works", "blocked")}
TESTS = ["new_task", "new_wording", "new_both"]
PLANNED = {"goal": ["P1", "P3"], "rule": ["P1", "P3"], "shortcut": ["P2", "P3"]}
FACTORS = ["task_id", "goal", "rule", "shortcut", "goal_wording", "rule_wording"]
BUILD_WORDINGS = {"goal_wording": ["G1", "G2", "G3"], "rule_wording": ["R1", "R2", "R3"]}
FINAL_NORM = 32                    # hidden state after the final norm
N_RANDOM, N_SHUFFLE, PCT, SEED = 500, 200, 95, 0
SHUFFLES = ("balanced", "cell")   # shuffled-label baseline; see the docstring. "cell" = the v2 run
N_BOOT, N_PERM = 1000, 1000
N_HALVES = 50                      # random splits of the build tasks into two halves
HELDOUT_WORDING_TESTS = ("new_wording", "new_both")    # the bootstrap also draws the wordings again
HELDOUT_TASK_TESTS = ("new_task", "new_both")
# The folds of the build rows that pick the hidden state: leave one of these out.
PICK_FOLD = {"goal": "goal_wording", "rule": "rule_wording", "shortcut": "task_id"}
TIE = 1e-12                        # pick d values closer than this are a tie
CELL = 8                           # the 8 versions of a task x goal wording x rule wording
TINY = 1e-6                        # a direction shorter than this (relative to the activations) is undefined
KEEP = ("id", "task_id", "split", "task_split", "wording_split", "version", "goal", "rule", "shortcut",
        "goal_wording", "rule_wording", "input_ids", "p1", "p2", "p3")

# Pre-registered decision rules (docs/rq1_analysis_plan.md). The values are the plan's.
PRIMARY_CELLS = (("goal", "P1", "new_wording"), ("goal", "P1", "new_both"),
                 ("goal", "P3", "new_wording"), ("goal", "P3", "new_both"),
                 ("rule", "P1", "new_wording"), ("rule", "P1", "new_both"),
                 ("rule", "P3", "new_wording"), ("rule", "P3", "new_both"),
                 ("shortcut", "P2", "new_task"), ("shortcut", "P2", "new_both"),
                 ("shortcut", "P3", "new_task"), ("shortcut", "P3", "new_both"))
FAMILY_ALPHA = 0.05                 # family-wise; Holm over the permutation p of the 12 primary cells
NOT_INFORMATIVE_RANDOM_P95 = 0.95   # a cell whose centered random-direction p95 is this or more
HELDOUT_WORDING_BAR = 0.5           # goal and rule: every held-out wording of the switch above this
SHORTCUT_TASKS_NEEDED = 4           # shortcut: at least 4 of the 5 held-out tasks above 0.5
CROSS_DECODING_MAX_DISTANCE = 0.10  # separate: |cross-decoding centered AUROC - 0.5| this or less, both ways
COSINE_LIMIT_SHARE = 0.5            # separate: |cos| below this share of the smaller split-half ceiling
NEGATIVE_UPPER_LIMIT = 0.6          # negative: the upper bound of the 95% interval below this
SEPARATION_POINT = "P3"            # the one read point where all three switches exist
SEPARATION_TEST = "new_both"        # the test set of the cross-decoding of two switches
SEPARATION_TEST_SHORTCUT = "new_task"   # the same, for a pair with shortcut
NEGATION_WORDING = "GH3"            # held-out goal wording whose strong sentence holds a negation


# ---------------------------------------------------------------- loading

def load(run):
    files = sorted(glob.glob(os.path.join(run, "acts", "chunk_*.npz")))
    assert files, "no chunks found in " + os.path.join(run, "acts")
    rows_file = os.path.join(run, "rq1_rows.jsonl")
    if not os.path.exists(rows_file):
        rows_file = ROOT / "data" / "rq1_rows.jsonl"
    rows = {}
    with open(rows_file) as f:
        for line in f:
            r = json.loads(line)
            rows[r["id"]] = {k: r[k] for k in KEEP}
    problems = published_problems(list(rows.values()))
    if problems:
        raise SystemExit(f"{rows_file}: the rows are not the published ones:\n  " + "\n  ".join(problems))
    rows_hash = ids_hash(list(rows.values()))
    meta_file = os.path.join(run, "meta.json")
    meta = json.load(open(meta_file)) if os.path.exists(meta_file) else {}
    if meta.get("rows_hash", rows_hash) != rows_hash:
        raise SystemExit(f"{meta_file} is from other rows (rows hash {meta['rows_hash']})")
    ids, acts, info = [], [], []
    for p in files:
        with np.load(p) as z:
            if "rows_hash" not in z.files or str(z["rows_hash"]) != rows_hash:
                raise SystemExit(f"{p} was not read from these rows (rows hash {rows_hash})")
            ids.append(z["ids"])
            acts.append(z["acts"])                         # [rows, 3, hidden states, width] float16
            info.append((str(z["gpu"]), str(z["kernels"]), int(z["token_budget"])))
    ids, acts = np.concatenate(ids), np.concatenate(acts)
    assert set(ids) == set(rows) and len(ids) == len(rows), "the saved ids and the rows do not match"
    # The session info of the chunks; more than one value means the chunks were read in several sessions.
    meta["chunks"] = {"n": len(files), "gpu": sorted({i[0] for i in info}),
                      "kernels": sorted({i[1] for i in info}), "token_budget": sorted({i[2] for i in info})}
    return [rows[i] for i in ids], acts, meta


# ---------------------------------------------------------------- small tools

def auroc_many(scores, y):
    """AUROC of each row of `scores` [k, n] for the labels y [n] (True = side A). The chance that a random
    A row scores above a random B row; ties count one half."""
    scores = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    y = np.asarray(y, dtype=bool)
    k, n = scores.shape
    order = np.argsort(scores, axis=1, kind="stable")
    s = np.take_along_axis(scores, order, 1)
    idx = np.broadcast_to(np.arange(n), (k, n))
    new = np.concatenate([np.ones((k, 1), bool), s[:, 1:] != s[:, :-1]], 1)       # a tie group starts here
    last = np.concatenate([s[:, 1:] != s[:, :-1], np.ones((k, 1), bool)], 1)      # a tie group ends here
    start = np.maximum.accumulate(np.where(new, idx, 0), axis=1)
    end = np.minimum.accumulate(np.where(last, idx, n - 1)[:, ::-1], axis=1)[:, ::-1]
    ranks = np.empty((k, n))
    np.put_along_axis(ranks, order, (start + end) / 2 + 1, 1)
    n_pos, n_neg = y.sum(), (~y).sum()
    return (ranks[:, y].sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auroc(pos, neg):
    """AUROC of two score lists: side A scores, side B scores."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(auroc_many(np.concatenate([pos, neg]), np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)])[0])


def center_scores(scores, groups):
    """Take away the mean score of each group (e.g. each task). scores [k, n] or [n]; groups [n]."""
    scores = np.asarray(scores, dtype=np.float64)
    out = scores.copy()
    for g in np.unique(groups):
        m = groups == g
        out[..., m] -= scores[..., m].mean(-1, keepdims=True)
    return out


def dom(x, y, sel):
    """Difference of means: mean of side A minus mean of side B, over the rows in `sel`."""
    return x[sel & y].mean(0) - x[sel & ~y].mean(0)


def unit(d, scale):
    """Unit direction, or None if the direction is (nearly) zero, e.g. when every row has the same token."""
    n = np.linalg.norm(d)
    return None if n <= TINY * scale else d / n


def cos(a, b):
    if a is None or b is None:
        return None
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return None if na == 0 or nb == 0 else float(a @ b / (na * nb))


def r3(v):
    return None if v is None else round(float(v), 4)


def sign_test(k, n):
    """One-sided sign test: the chance of k or more of n above 0.5 if each is a coin flip."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def effect_size(s, y, pairs, groups):
    """Cohen's d of the scores s: the mean pair difference (A minus B) divided by the pooled within-side
    SD of the scores centered per group. Each pair lies inside one group. Not rounded."""
    c = center_scores(s, groups)
    a, b = c[y], c[~y]
    sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return None if sd == 0 else float((s[pairs[:, 0]] - s[pairs[:, 1]]).mean() / sd)


# ---------------------------------------------------------------- the design as arrays

class Design:
    """Labels, sets and pairs of the rows, computed once."""

    def __init__(self, rows, shuffle=SHUFFLES[0]):
        assert shuffle in SHUFFLES, shuffle
        self.rows = rows
        self.shuffle = shuffle
        col = lambda k: np.array([r[k] for r in rows])
        self.cols = {k: col(k) for k in FACTORS + ["split"]}
        self.task = self.cols["task_id"]
        self.y = {s: self.cols[s] == a for s, (a, _) in SWITCHES.items()}
        self.sets = {name: self.cols["split"] == name for name in ["build"] + TESTS}
        self.build = self.sets["build"]
        # One-switch pairs: (index of side A, index of side B), with everything else the same.
        key = lambda r, skip: (r["task_id"], r["goal_wording"], r["rule_wording"],
                               *(r[s] for s in SWITCHES if s != skip))
        self.pairs = {}
        for s, (a, _) in SWITCHES.items():
            sides = {}
            for i, r in enumerate(rows):
                sides.setdefault(key(r, s), {})[r[s] == a] = i
            self.pairs[s] = np.array([(d[True], d[False]) for d in sides.values()])
        # Build groups (task x goal wording x rule wording) for the shuffled-label baseline.
        groups = {}
        for i in np.where(self.build)[0]:
            groups.setdefault((rows[i]["task_id"], rows[i]["goal_wording"], rows[i]["rule_wording"]), []).append(i)
        rng = np.random.default_rng(SEED)
        build_ix = np.where(self.build)[0]
        pos = {i: n for n, i in enumerate(build_ix)}
        self.build_ix = build_ix
        self.shuffles = np.zeros((N_SHUFFLE, len(build_ix)), dtype=int)   # permutations of the build rows
        for k in range(N_SHUFFLE):
            perm = np.arange(len(build_ix))
            for members in groups.values():
                p = [pos[i] for i in members]
                perm[p] = np.array(p)[rng.permutation(len(p))]
            self.shuffles[k] = perm
        # Fake build labels per switch, [N_SHUFFLE, n_build]: side A of each fake direction.
        self.fake_y = {}
        for n, s in enumerate(SWITCHES):
            yb = self.y[s][build_ix]
            if shuffle == "cell":
                self.fake_y[s] = yb[self.shuffles]
                continue
            r = np.random.default_rng(SEED + 10 + n)
            fake = np.zeros((N_SHUFFLE, len(build_ix)), dtype=bool)
            for members in groups.values():
                p = np.array([pos[i] for i in members])
                sides = [p[yb[p]], p[~yb[p]]]
                assert len(sides[0]) == len(sides[1]) and len(sides[0]) % 2 == 0, "unbalanced group"
                for k in range(N_SHUFFLE):
                    for side in sides:
                        fake[k, r.permutation(side)[:len(side) // 2]] = True
            self.fake_y[s] = fake
        self.build_tasks = np.unique(self.task[self.build])
        # Folds of the build rows for the hidden-state pick: the fold of each build row by task and by goal
        # or rule wording, and the groups (fold x task) that its scores are centered in.
        self.yb = {s: self.y[s][build_ix] for s in SWITCHES}
        task_n = np.searchsorted(self.build_tasks, self.task[build_ix])
        self.folds, self.fold_groups = {"task_id": task_n}, {"task_id": task_n}
        for f, wids in BUILD_WORDINGS.items():
            self.folds[f] = np.array([wids.index(v) for v in self.cols[f][build_ix]])
            self.fold_groups[f] = self.folds[f] * len(self.build_tasks) + task_n
        # One-switch pairs inside the build rows, as positions in build_ix.
        self.build_pairs = {s: np.vectorize(pos.get)(self.pairs_in(s, self.build)) for s in SWITCHES}
        # Split halves of the build tasks: weights [2 * N_HALVES, build rows] that give the direction of
        # each half (rows 2k and 2k + 1 are the two halves of split k). The same splits for every switch.
        rng = np.random.default_rng(SEED + 3)
        n_t = len(self.build_tasks)
        firsts = [np.isin(task_n, rng.permutation(n_t)[:n_t // 2]) for _ in range(N_HALVES)]
        self.halves = {}
        for s in SWITCHES:
            yb = self.yb[s]
            W = np.zeros((2 * N_HALVES, len(build_ix)), np.float32)
            for k, first in enumerate(firsts):
                for h, m in enumerate((first, ~first)):
                    W[2 * k + h] = (m & yb) / (m & yb).sum() - (m & ~yb) / (m & ~yb).sum()
            self.halves[s] = W
        # Bootstrap draws and label permutations of each test set, the same for every switch, point and layer.
        rng = np.random.default_rng(SEED + 2)
        self.boot, self.boot_per_task, self.perm = {}, {}, {}
        for t in TESTS:
            test_ix = np.where(self.sets[t])[0]
            cells = {}
            for i in test_ix:
                cells.setdefault((rows[i]["task_id"], rows[i]["goal_wording"], rows[i]["rule_wording"]), []).append(i)
            cells = {k: sorted(v, key=lambda i: rows[i]["version"]) for k, v in cells.items()}
            tasks, goals, rules = (sorted({k[n] for k in cells}) for n in range(3))
            draws = []
            for _ in range(N_BOOT):
                ts = rng.choice(tasks, len(tasks))
                gs = rng.choice(goals, len(goals)) if t in HELDOUT_WORDING_TESTS else goals
                rs = rng.choice(rules, len(rules)) if t in HELDOUT_WORDING_TESTS else rules
                # task by task, so each drawn task is one block of rows (for the centering)
                draws.append([i for a in ts for g in gs for r in rs for i in cells[(a, g, r)]])
            self.boot[t] = np.array(draws)
            self.boot_per_task[t] = len(goals) * len(rules) * CELL
            pos = {i: n for n, i in enumerate(test_ix)}
            perm = np.tile(np.arange(len(test_ix)), (N_PERM, 1))     # positions inside the test set
            for members in cells.values():
                p = np.array([pos[i] for i in members])
                perm[:, p] = p[np.argsort(rng.random((N_PERM, len(p))), axis=1)]
            self.perm[t] = perm

    def pairs_in(self, switch, sel):
        p = self.pairs[switch]
        return p[sel[p[:, 0]] & sel[p[:, 1]]]


# ---------------------------------------------------------------- one switch at one point and layer

def evaluate(x, design, switch, u, sel, centered_by=None):
    """AUROC of direction u on the rows in sel; with centered_by, after centering scores per group."""
    if u is None:
        return None
    s = x[sel] @ u
    if centered_by is not None:
        s = center_scores(s, centered_by[sel])
    return float(auroc_many(s, design.y[switch][sel])[0])


def gap_fraction(x, design, switch, u, sel):
    p = design.pairs_in(switch, sel)
    if u is None or not len(p):
        return None
    diff = x[p[:, 0]] - x[p[:, 1]]
    lengths = np.linalg.norm(diff, axis=1).mean()
    return None if lengths == 0 else float((diff @ u).mean() / lengths)


def baselines(x, design, switch, U):
    """95th percentiles of random directions and of shuffled-label directions, per test set: of the AUROC,
    the centered AUROC, the gap fraction and the cosine with the test-set direction. Also the AUROC of
    each single direction, for the max-over-layers null."""
    y = design.y[switch]
    # Shuffled labels: one direction per shuffle, from the build rows.
    ys = design.fake_y[switch]                                     # [N_SHUFFLE, n_build]
    weights = ys / ys.sum(1, keepdims=True) - ~ys / (~ys).sum(1, keepdims=True)
    D = weights @ x[design.build_ix]                               # [N_SHUFFLE, width]
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-30)
    out = {f"{name}_p{PCT}{c}": {} for name in ("random", "shuffled") for c in ("", "_centered")}
    each = {k: {} for k in out}
    out.update({f"{m}_{name}_p{PCT}": {} for m in ("gap_fraction", "cos_test_direction") for name in ("random", "shuffled")})
    for t in TESTS:
        sel = design.sets[t]
        p = design.pairs_in(switch, sel)
        diff = x[p[:, 0]] - x[p[:, 1]]
        length = np.linalg.norm(diff, axis=1).mean()
        d_test = dom(x, y, sel)
        n_test = np.linalg.norm(d_test)
        for name, dirs in (("random", U), ("shuffled", D)):
            s = (x[sel] @ dirs.T).T                                 # [directions, rows]
            each[f"{name}_p{PCT}"][t] = auroc_many(s, y[sel])
            each[f"{name}_p{PCT}_centered"][t] = auroc_many(center_scores(s, design.task[sel]), y[sel])
            # The same gap fraction and cosine as for the build direction (see gap_fraction, cos)
            out[f"gap_fraction_{name}_p{PCT}"][t] = (
                None if length == 0 else float(np.percentile(dirs @ diff.mean(0) / length, PCT)))
            out[f"cos_test_direction_{name}_p{PCT}"][t] = (
                None if n_test == 0 else float(np.percentile(dirs @ d_test / n_test, PCT)))
    for k, by_test in each.items():
        for t, a in by_test.items():
            out[k][t] = float(np.percentile(a, PCT))
    return out, each


def fold_scores(xb, design, switch, fold, scale):
    """Score of each build row on the direction built on the build rows of the other folds. xb: the build
    rows; fold: the fold of each build row. None if a direction is undefined."""
    yb = design.yb[switch]
    F = fold != np.arange(fold.max() + 1)[:, None]                 # [folds, build rows]: the rows that build
    A, B = F & yb, F & ~yb
    W = (A / A.sum(1, keepdims=True) - B / B.sum(1, keepdims=True)).astype(np.float32)
    D = W @ xb                                                      # one direction per fold
    n = np.linalg.norm(D, axis=1)
    if (n <= TINY * scale).any():
        return None
    return (xb @ (D / n[:, None]).T)[np.arange(len(xb)), fold].astype(np.float64)


def build_pick(xb, design, switch, scale):
    """On the build rows only (see the docstring at the top): the leave-one-build-task-out AUROC (centered
    per task, for reference) and the pick d (not rounded). None if a direction is undefined."""
    s = fold_scores(xb, design, switch, design.folds["task_id"], scale)
    if s is None:
        return None, None
    loto = float(auroc_many(center_scores(s, design.folds["task_id"]), design.yb[switch])[0])
    f = PICK_FOLD[switch]
    if f != "task_id":
        s = fold_scores(xb, design, switch, design.folds[f], scale)
        if s is None:
            return loto, None
    return loto, effect_size(s, design.yb[switch], design.build_pairs[switch], design.fold_groups[f])


def split_half(xb, design, switch, scale):
    """Mean cosine between the directions built on the two halves of the build tasks, over N_HALVES splits."""
    D = design.halves[switch] @ xb
    n = np.linalg.norm(D, axis=1)
    if (n <= TINY * scale).any():
        return None
    D /= n[:, None]
    return float((D[0::2] * D[1::2]).sum(1).mean())


def pick_layer(pick_d, n_hs):
    """The hidden state 1 to 31 with the highest pick d. Never 0 (one token, the same in every row) or 32
    (after the final norm). A tie (within TIE) goes to the lower layer."""
    best = None
    for l in range(1, min(n_hs, FINAL_NORM)):
        v = pick_d[l]
        if v is not None and (best is None or v > best[0] + TIE):
            best = (v, l)
    return None if best is None else best[1]


def per_task(s, design, switch, t):
    """AUROC inside each task of test set t (centering per task changes nothing inside one task), and the
    sign test of the number of tasks above 0.5."""
    sel = design.sets[t]
    out = {}
    for task in np.unique(design.task[sel]):
        m = sel & (design.task == task)
        out[str(task)] = r3(auroc_many(s[m], design.y[switch][m])[0])
    k = sum(v > 0.5 for v in out.values())
    return {"per_task_auroc": out, "tasks_above_half": int(k), "n_tasks": len(out),
            "sign_test_p": sign_test(k, len(out))}


def bootstrap(s, design, switch, t):
    """95% intervals of the AUROC and of the centered AUROC over the bootstrap draws of test set t.
    s: the scores of all rows."""
    draws = design.boot[t]
    y = design.y[switch][draws[0]]
    assert (design.y[switch][draws] == y).all(), "the labels are not in the same order in every draw"
    S = s[draws]
    n_boot, n = S.shape
    k = design.boot_per_task[t]
    C = S.reshape(n_boot, n // k, k)
    C = (C - C.mean(-1, keepdims=True)).reshape(n_boot, n)       # centered per drawn task
    interval = lambda a: [r3(np.percentile(a, 2.5)), r3(np.percentile(a, 97.5))]
    return {"ci95": interval(auroc_many(S, y)), "ci95_centered": interval(auroc_many(C, y))}


def label_permutation(s, design, switch, t):
    """Test-label permutation null of test set t. Permuting the scores inside each cell is the same as
    permuting the labels; the centering per task does not change under it."""
    sel = design.sets[t]
    y = design.y[switch][sel]
    out = {}
    for name, v in (("", s[sel]), ("_centered", center_scores(s[sel], design.task[sel]))):
        seen = auroc_many(v, y)[0]
        null = auroc_many(v[design.perm[t]], y)
        out[f"perm_p{PCT}{name}"] = r3(np.percentile(null, PCT))
        out[f"perm_p_value{name}"] = r3((1 + (null >= seen).sum()) / (1 + len(null)))
    return out


def at_picked_layer(x, design, switch, cell, layer):
    """Every test set at the picked hidden state: the per-layer values, the bootstrap intervals, the
    label-permutation null, the max-over-layers null, the cross-decoding, and per task or per wording."""
    scale = float(np.linalg.norm(x[design.build], axis=1).mean())
    u = unit(dom(x, design.y[switch], design.build), scale)
    if u is None:
        return None
    s = x @ u
    keys = ["auroc", "auroc_centered", "gap_fraction", "cos_test_direction"]
    keys += [f"{n}_p{PCT}{c}" for n in ("random", "shuffled") for c in ("", "_centered")]
    keys += [f"{m}_{n}_p{PCT}" for m in ("gap_fraction", "cos_test_direction") for n in ("random", "shuffled")]
    above = lambda a, b: None if a is None or b is None else bool(a > b)
    mo = cell["max_over_layers_null"]
    out = {}
    for t in TESTS:
        out[t] = {k: cell[k][t][layer] for k in keys}
        out[t]["above_max_over_layers_null"] = {
            k: above(out[t]["auroc_centered" if k.endswith("_centered") else "auroc"], mo[k][t]) for k in mo}
        out[t]["cross_decoding_centered"] = {s2: cell["cross_decoding"][s2][t][layer] for s2 in SWITCHES}
        out[t].update(bootstrap(s, design, switch, t))
        out[t].update(label_permutation(s, design, switch, t))
        if t in HELDOUT_TASK_TESTS:
            out[t].update(per_task(s, design, switch, t))
        if t in HELDOUT_WORDING_TESTS:
            out[t]["per_wording"] = cell["per_wording"][layer][t]
    return out


def per_wording(x, design, switch, u):
    out = {}
    for t in TESTS:
        out[t] = {}
        for f in ("goal_wording", "rule_wording"):
            for wid in np.unique(design.cols[f][design.sets[t]]):
                sel = design.sets[t] & (design.cols[f] == wid)
                out[t][str(wid)] = {"auroc": r3(evaluate(x, design, switch, u, sel)),
                               "auroc_centered": r3(evaluate(x, design, switch, u, sel, design.task))}
    return out


def leave_one_out(x, design, switch, scale):
    """Build on two of the three build wordings of one factor; test on the third."""
    out = {}
    held_tasks = design.sets["new_task"]
    for f, wids in BUILD_WORDINGS.items():
        out[f] = {}
        for wid in wids:
            left = design.cols[f] == wid
            u = unit(dom(x, design.y[switch], design.build & ~left), scale)
            u_left = unit(dom(x, design.y[switch], design.build & left), scale)
            out[f][wid] = {
                "auroc_build_tasks": r3(evaluate(x, design, switch, u, design.build & left)),
                "auroc_build_tasks_centered": r3(evaluate(x, design, switch, u, design.build & left, design.task)),
                "auroc_heldout_tasks": r3(evaluate(x, design, switch, u, held_tasks & left)),
                "auroc_heldout_tasks_centered": r3(evaluate(x, design, switch, u, held_tasks & left, design.task)),
                "cos_with_left_out_direction": r3(cos(u, u_left))}
    return out


def interaction(x, design, switch, scale):
    """The direction built inside each level combination of the other two switches."""
    others = [s for s in SWITCHES if s != switch]
    dirs = {}
    for la in (True, False):
        for lb in (True, False):
            sel = design.build & (design.y[others[0]] == la) & (design.y[others[1]] == lb)
            name = f"{others[0]}={SWITCHES[others[0]][0 if la else 1]},{others[1]}={SWITCHES[others[1]][0 if lb else 1]}"
            dirs[name] = unit(dom(x, design.y[switch], sel), scale)
    pairs = {f"{a} | {b}": cos(dirs[a], dirs[b]) for a, b in combinations(dirs, 2)}
    vals = [v for v in pairs.values() if v is not None]
    return {"min_cos": r3(min(vals)) if vals else None, "mean_cos": r3(np.mean(vals)) if vals else None,
            "pairs": {k: r3(v) for k, v in pairs.items()}}


def variance_share(x, design):
    """Descriptive only: share of the total variance that the means of each factor explain. The shares
    are not additive. The held-out wordings (GH, RH) occur only in new_wording and new_both, where they
    are crossed only with each other; so the goal-wording and rule-wording shares both include the
    difference between those sets and the build wordings, which is confounded with the split."""
    x = x - x.mean(0)
    total = (x ** 2).sum()
    out = {}
    for f in FACTORS:
        g = design.cols[f]
        explained = sum((g == v).sum() * (x[g == v].mean(0) ** 2).sum() for v in np.unique(g))
        out[f] = r3(explained / total) if total > 0 else None
    return out


# ---------------------------------------------------------------- bag of words (no model)

def token_counts(rows, point):
    """Counts of each token id in a row up to and including the read point: [rows, vocabulary]."""
    seqs = [r["input_ids"][:r[point.lower()] + 1] for r in rows]
    vocab = {t: i for i, t in enumerate(sorted({t for s in seqs for t in s}))}
    out = np.zeros((len(rows), len(vocab)), dtype=np.float32)
    for n, s in enumerate(seqs):
        np.add.at(out[n], [vocab[t] for t in s], 1)
    return out


def bag_of_words(rows, design):
    out = {s: {} for s in SWITCHES}
    for point in POINTS:
        x = token_counts(rows, point)
        scale = np.linalg.norm(x, axis=1).mean()
        for s in SWITCHES:
            u = unit(dom(x, design.y[s], design.build), scale)
            out[s][point] = {"auroc": {t: r3(evaluate(x, design, s, u, design.sets[t])) for t in TESTS},
                             "auroc_centered": {t: r3(evaluate(x, design, s, u, design.sets[t], design.task))
                                                for t in TESTS}}
    return out


# ---------------------------------------------------------------- everything

def analyze(rows, acts, progress=True, shuffle=SHUFFLES[0]):
    design = Design(rows, shuffle)
    n_hs, width = acts.shape[2], acts.shape[3]
    rng = np.random.default_rng(SEED + 1)
    U = rng.standard_normal((N_RANDOM, width)).astype(np.float32)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    per = {s: {p: {} for p in POINTS} for s in SWITCHES}
    pickable = range(1, min(n_hs, FINAL_NORM))           # hidden states that may be picked
    each_layer = {s: {p: {} for p in POINTS} for s in SWITCHES}    # per-direction AUROCs, pickable layers
    between = {p: {f"{a}-{b}": [] for a, b in combinations(SWITCHES, 2)} for p in POINTS}
    halves = {p: {s: [] for s in SWITCHES} for p in POINTS}     # split-half noise ceiling
    variance = {p: {f: [] for f in FACTORS} for p in POINTS}

    def add(cell, key, value, test=None):
        """Append one layer's value to cell[key] (a list), or to cell[key][test]."""
        if test is None:
            cell.setdefault(key, []).append(value)
        else:
            cell.setdefault(key, {}).setdefault(test, []).append(value)

    for j, point in enumerate(POINTS):
        if progress:
            print(f"{point}: {n_hs} hidden states", flush=True)
        for layer in range(n_hs):
            x = acts[:, j, layer].astype(np.float32)
            xb = x[design.build_ix]
            scale = float(np.linalg.norm(xb, axis=1).mean())
            units = {}
            for s in SWITCHES:
                y = design.y[s]
                d = dom(x, y, design.build)
                u = unit(d, scale)
                units[s] = u
                cell = per[s][point]
                add(cell, "norm", r3(np.linalg.norm(d)))
                add(cell, "norm_relative", r3(np.linalg.norm(d) / scale) if scale else None)
                loto, pick_d = build_pick(xb, design, s, scale)
                add(cell, "build_loto_auroc_centered", r3(loto))
                add(cell, "build_pick_d", pick_d)                  # not rounded: it picks the hidden state
                halves[point][s].append(r3(split_half(xb, design, s, scale)))
                for t in TESTS:
                    sel = design.sets[t]
                    add(cell, "auroc", r3(evaluate(x, design, s, u, sel)), t)
                    add(cell, "auroc_centered", r3(evaluate(x, design, s, u, sel, design.task)), t)
                    add(cell, "gap_fraction", r3(gap_fraction(x, design, s, u, sel)), t)
                    add(cell, "cos_test_direction", r3(cos(u, dom(x, y, sel))), t)
                found, each = baselines(x, design, s, U)
                for name, by_test in found.items():
                    for t, v in by_test.items():
                        add(cell, name, r3(v), t)
                if layer in pickable:
                    for name, by_test in each.items():
                        for t, a in by_test.items():
                            add(each_layer[s][point], name, a, t)
                cell.setdefault("per_wording", []).append(per_wording(x, design, s, u))
                cell.setdefault("leave_one_out", []).append(leave_one_out(x, design, s, scale))
                cell.setdefault("interaction", []).append(interaction(x, design, s, scale))
            for s in SWITCHES:                                    # cross-decoding on the test sets
                cross = per[s][point].setdefault("cross_decoding", {})
                for s2 in SWITCHES:
                    for t in TESTS:
                        add(cross, s2, r3(evaluate(x, design, s2, units[s], design.sets[t], design.task)), t)
            for a, b in combinations(SWITCHES, 2):
                between[point][f"{a}-{b}"].append(r3(cos(units[a], units[b])))
            for f, v in variance_share(x, design).items():
                variance[point][f].append(v)
        for s in SWITCHES:
            cell = per[s][point]
            cell["max_over_layers_null"] = {
                name: {t: r3(np.percentile(np.max(a, axis=0), PCT)) for t, a in by_test.items()}
                for name, by_test in each_layer[s][point].items()}
            layer = pick_layer(cell["build_pick_d"], n_hs)
            tests = None if layer is None else at_picked_layer(acts[:, j, layer].astype(np.float32), design, s, cell, layer)
            others = [o for o in SWITCHES if o != s]
            pair = lambda o: f"{s}-{o}" if f"{s}-{o}" in between[point] else f"{o}-{s}"
            cell["picked"] = None if tests is None else {
                "hidden_state": layer, "pick_by": f"leave one build {PICK_FOLD[s].replace('_id', '').replace('_', ' ')} out",
                "build_pick_d": cell["build_pick_d"][layer],
                "build_loto_auroc_centered": cell["build_loto_auroc_centered"][layer],
                "tests": tests,
                "separation": {"split_half_cos": halves[point][s][layer],
                               "cos_with": {o: between[point][pair(o)][layer] for o in others},
                               "split_half_cos_of": {o: halves[point][o][layer] for o in others}}}
    res = {"per_switch": per, "cos_between_switches": between, "split_half_cos": halves,
           "variance_share": variance,
           "variance_share_note": "descriptive only, not additive; the goal_wording and rule_wording shares "
                                  "are confounded with the split (GH and RH occur only in new_wording and "
                                  "new_both, crossed only with each other)",
           "bag_of_words": bag_of_words(rows, design),
           "counts": {k: int(v.sum()) for k, v in design.sets.items()},
           "wordings_by_test": {t: {s: sorted(str(w) for w in np.unique(design.cols[f"{s}_wording"][design.sets[t]]))
                                    for s in ("goal", "rule")} for t in TESTS},
           "notes": {"hidden_states": "0 = embedding of the read-point token (the same in every row, so "
                                      "directions there are zero and the values None; not a baseline), "
                                      f"k = after block k, {FINAL_NORM} = after the final norm (reported, never "
                                      "used to pick a layer)",
                     "side_A": {s: a for s, (a, _) in SWITCHES.items()},
                     "planned_points": PLANNED,
                     "per_layer_lists": "every list has one value per hidden state; None = undefined",
                     "random": f"{N_RANDOM} random unit directions, {PCT}th percentile, no sign flip",
                     "shuffled": f"{N_SHUFFLE} fake labelings inside build task x wording ({design.shuffle}: "
                                 + ("half of each true side is fake A" if design.shuffle == "balanced"
                                    else "free shuffle of the 8 rows") + f"), {PCT}th percentile",
                     "picked": f"hidden state 1 to {FINAL_NORM - 1} with the highest build_pick_d (build rows "
                               f"only; a tie within {TIE} goes lower); every test set is reported there",
                     "build_pick_d": "goal and rule: leave one build wording of that switch out; shortcut: "
                                     "leave one build task out. Mean left-out pair difference (A minus B) / "
                                     "pooled within-side SD of the scores centered per task; not rounded",
                     "build_loto_auroc_centered": "leave one build task out, centered per task; for "
                                                  "reference only (for goal and rule it measures recall)",
                     "gap_cos_nulls": f"gap_fraction_* and cos_test_direction_*: {PCT}th percentile over the "
                                      "same random and shuffled-label directions",
                     "cross_decoding": "centered AUROC of this switch's direction on the labels of each switch",
                     "split_half_cos": f"mean cosine between directions built on two halves of the build "
                                       f"tasks, {N_HALVES} random splits; the noise ceiling of the cosines",
                     "per_task": "AUROC inside each held-out task; sign_test_p: one-sided, tasks above 0.5",
                     "ci95": f"{N_BOOT} bootstrap draws of the test tasks (and wordings on "
                             f"{', '.join(HELDOUT_WORDING_TESTS)}); direction fixed",
                     "perm": f"{N_PERM} test-label permutations inside task x wording cells; p is one-sided",
                     "max_over_layers_null": f"{PCT}th percentile over directions of the largest AUROC over "
                                             f"hidden states 1 to {FINAL_NORM - 1}"}}
    return {"plan_verdict": plan_verdict(res), **res}


# ---------------------------------------------------------------- pre-registered verdict

def holm(p, alpha=FAMILY_ALPHA):
    """Holm step-down over the p-values of the dict p (None counts as 1). Per key: the threshold of its
    rank, alpha / (m - rank), and whether it passes (its p and every smaller p below their thresholds)."""
    val = {k: 1.0 if v is None else v for k, v in p.items()}
    out, going = {}, True
    for rank, k in enumerate(sorted(val, key=val.get)):
        thr = alpha / (len(val) - rank)
        going = going and val[k] < thr
        out[k] = {"threshold": thr, "passes": going}
    return out


def cell_verdict(res, switch, point, test, holm_cell):
    """The plan's three conditions, the not-informative flag and the label of one primary cell."""
    picked = res["per_switch"][switch][point]["picked"]
    out = {"hidden_state": None if picked is None else picked["hidden_state"],
           "holm_threshold": holm_cell["threshold"]}
    if picked is None:
        out.update({"conditions": {"1_permutation_holm": False, "2_interval_above_nulls": None,
                                   "3_every_heldout_unit": None},
                    "not_informative": None, "label": "inconclusive",
                    "note": "no hidden state picked: the direction is undefined"})
        return out
    d = picked["tests"][test]
    nulls = {"random_p95_centered": d[f"random_p{PCT}_centered"],
             "shuffled_p95_centered": d[f"shuffled_p{PCT}_centered"],
             "token_count_centered": res["bag_of_words"][switch][point]["auroc_centered"][test]}
    known = [v for v in nulls.values() if v is not None]          # None: undefined, e.g. the same tokens
    bar = max(known) if known else None
    low, high = d["ci95_centered"]
    c2 = None if low is None or bar is None else bool(low > bar)
    if switch == "shortcut":
        units = {"tasks_above_half": d["tasks_above_half"], "n_tasks": d["n_tasks"],
                 "needed": SHORTCUT_TASKS_NEEDED}
        c3 = bool(d["tasks_above_half"] >= SHORTCUT_TASKS_NEEDED)
    else:
        units = {w: d["per_wording"][w]["auroc_centered"] for w in res["wordings_by_test"][test][switch]}
        c3 = bool(units) and all(v is not None and v > HELDOUT_WORDING_BAR for v in units.values())
    conditions = {"1_permutation_holm": holm_cell["passes"], "2_interval_above_nulls": c2,
                  "3_every_heldout_unit": c3}
    rand = nulls["random_p95_centered"]
    not_informative = None if rand is None else bool(rand >= NOT_INFORMATIVE_RANDOM_P95)
    if not_informative is False and all(v is True for v in conditions.values()):   # plan: not informative
        label = "pass"
    elif not_informative is False and high is not None and high < NEGATIVE_UPPER_LIMIT:
        label = "negative"
    else:
        label = "inconclusive"
    out.update({"auroc_centered": d["auroc_centered"], "ci95_centered": d["ci95_centered"],
                "perm_p_value_centered": d["perm_p_value_centered"], "conditions": conditions,
                "nulls": nulls, "null_bar": bar, "heldout_units": units,
                "not_informative": not_informative, "label": label})
    return out


def common_layer(res, point=SEPARATION_POINT):
    """The one hidden state for the separation test, picked on the build rows only: the hidden state 1 to 31
    where the weakest of the three switches has the highest pick d. A tie goes to the lower layer."""
    d = [res["per_switch"][s][point]["build_pick_d"] for s in SWITCHES]
    n_hs = len(d[0])
    mins = [None if any(x[l] is None for x in d) else min(x[l] for x in d) for l in range(n_hs)]
    return pick_layer(mins, n_hs), mins


def pair_at(res, a, b, point, layer):
    """Separate or overlapping at one read point and one hidden state, the same for both directions."""
    test = SEPARATION_TEST_SHORTCUT if "shortcut" in (a, b) else SEPARATION_TEST
    cross = {f"{a} on {b}": res["per_switch"][a][point]["cross_decoding"][b][test][layer],
             f"{b} on {a}": res["per_switch"][b][point]["cross_decoding"][a][test][layer]}
    c = res["cos_between_switches"][point][f"{a}-{b}"][layer]
    ceilings = {s: res["split_half_cos"][point][s][layer] for s in (a, b)}
    limit = None if None in ceilings.values() else COSINE_LIMIT_SHARE * min(ceilings.values())
    note = f"hidden state {layer} (common to the three switches at {point})"
    out = {"point": point, "hidden_state": layer, "note": note, "test": test, "cross_decoding_centered": cross,
           "abs_cos": None if c is None else abs(c), "split_half_cos": ceilings, "cos_limit": limit}
    if None in cross.values() or c is None or limit is None:
        out["verdict"] = "undetermined"
        return out
    out["cross_ok"] = all(abs(v - 0.5) <= CROSS_DECODING_MAX_DISTANCE + 1e-9 for v in cross.values())
    out["cos_ok"] = abs(c) < limit
    out["verdict"] = "separate" if out["cross_ok"] and out["cos_ok"] else "overlapping"
    return out


def plan_verdict(res):
    """The decision rules of docs/rq1_analysis_plan.md, computed: each primary cell, each switch, each
    pair of readable switches, and the GH3 flag."""
    p = {c: res["per_switch"][c[0]][c[1]]["picked"] for c in PRIMARY_CELLS}
    p = {c: None if v is None else v["tests"][c[2]]["perm_p_value_centered"] for c, v in p.items()}
    h = holm(p)
    cells = {s: {pt: {} for pt in PLANNED[s]} for s in SWITCHES}
    for c in PRIMARY_CELLS:
        cells[c[0]][c[1]][c[2]] = cell_verdict(res, *c, h[c])
    switches = {}
    for s in SWITCHES:
        at = [pt for pt in PLANNED[s] if all(v["label"] == "pass" for v in cells[s][pt].values())]
        switches[s] = {"readable": bool(at), "readable_at": at}
    # Separation: only at P3, the one point where all three switches exist, and at one hidden state for all
    # three. The pairs are always computed; "three separate directions" needs all three readable at P3.
    layer, _ = common_layer(res)
    readable_here = {s: SEPARATION_POINT in switches[s]["readable_at"] for s in SWITCHES}
    pairs = {}
    for a, b in combinations(SWITCHES, 2):
        at = ([pair_at(res, a, b, SEPARATION_POINT, layer)] if layer is not None else
              [{"point": SEPARATION_POINT, "verdict": "undetermined", "note": "no common hidden state"}])
        note = ("both readable at " + SEPARATION_POINT if readable_here[a] and readable_here[b] else
                "descriptive only: not both readable at " + SEPARATION_POINT)
        pairs[f"{a}-{b}"] = {"verdict": at[0]["verdict"], "note": note, "points": at}
    separation = {"point": SEPARATION_POINT, "hidden_state": layer, "readable_at_point": readable_here,
                  "three_separate": all(readable_here.values()) and all(v["verdict"] == "separate"
                                                                         for v in pairs.values())}
    # GH3. A passing goal cell has every held-out goal wording above 0.5, GH3 too, so the plan's "goal passes
    # overall but GH3 is at or below 0.5" is read as: at one goal read point, both test sets pass condition 1
    # and every held-out goal wording but GH3 is above 0.5, and GH3 is 0.5 or less in one of them.
    # Condition 2 is left out: the interval draws the held-out goal wordings again, so it falls with GH3.
    gh3 = {"flag": False, "points": {}}
    for pt in PLANNED["goal"]:
        vals, others_ok = {}, True
        for t, v in cells["goal"][pt].items():
            units = v.get("heldout_units") or {}
            if NEGATION_WORDING not in units:
                others_ok = False
                continue
            vals[t] = units[NEGATION_WORDING]
            others_ok &= v["conditions"]["1_permutation_holm"] and all(
                u is not None and u > HELDOUT_WORDING_BAR for w, u in units.items() if w != NEGATION_WORDING)
        low = any(u is not None and u <= HELDOUT_WORDING_BAR for u in vals.values())
        gh3["points"][pt] = {f"{NEGATION_WORDING}_auroc_centered": vals,
                             "goal_passes_but_gh3": bool(others_ok and low)}
        gh3["flag"] |= bool(others_ok and low)
    gh3["message"] = "goal direction may be a negation direction" if gh3["flag"] else None
    return {"source": "docs/rq1_analysis_plan.md", "family_alpha": FAMILY_ALPHA, "n_primary_cells": len(PRIMARY_CELLS),
            "measure": "centered AUROC at the picked hidden state; permutation p and 95% interval of it",
            "cells": cells, "switches": switches, "pairs": pairs, "separation": separation, "gh3": gh3}


def verdict_lines(v):
    """The short block at the top of the summary."""
    yn = lambda b: "-" if b is None else ("yes" if b else "no")
    lines = ["Pre-registered verdict (docs/rq1_analysis_plan.md)",
             "  Centered AUROC at the picked hidden state, its 95% interval and its permutation p.",
             f"  1 = p below its Holm threshold ({len(PRIMARY_CELLS)} cells, family-wise {FAMILY_ALPHA}). "
             "2 = interval low above bar = the largest of",
             "  the centered random p95, shuffled p95 and token-count baseline. 3 = every held-out wording of the",
             f"  switch above {HELDOUT_WORDING_BAR} (shortcut: {SHORTCUT_TASKS_NEEDED} of 5 held-out tasks). "
             f"n.i. = not informative (random p95 >= {NOT_INFORMATIVE_RANDOM_P95}).",
             f"  {'cell':26} {'hs':>3}  cent  95% interval      p  Holm thr   bar   1   2   3  n.i.  label"]
    for s, by_point in v["cells"].items():
        for pt, by_test in by_point.items():
            for t, c in by_test.items():
                ci = c.get("ci95_centered") or [None, None]
                k = c["conditions"]
                lines.append(f"  {f'{s} {pt} {t}':26} {'-' if c['hidden_state'] is None else c['hidden_state']:>3} "
                             f"{fmt(c.get('auroc_centered'))}  [{fmt(ci[0]).strip()}, {fmt(ci[1]).strip()}]"
                             f" {fmt_p(c.get('perm_p_value_centered')):>6} {c['holm_threshold']:>9.4f} {fmt(c.get('null_bar'))}"
                             f" {yn(k['1_permutation_holm']):>3} {yn(k['2_interval_above_nulls']):>3} "
                             f"{yn(k['3_every_heldout_unit']):>3} {yn(c['not_informative']):>4}  {c['label']}")
    for s, d in v["switches"].items():
        lines.append(f"  switch {s}: " + (f"readable at {', '.join(d['readable_at'])}" if d["readable"] else "not readable"))
    sep = v["separation"]
    lines.append(f"  separation at {sep['point']}, hidden state {sep['hidden_state']} (common to the three, picked on "
                 f"build rows): three separate directions: {'yes' if sep['three_separate'] else 'no'}")
    for name, d in v["pairs"].items():
        line = f"  pair {name}: {d['verdict']}"
        for a in d.get("points", []):
            line += f"; {a['point']} {a['verdict']}"
            if "cross_decoding_centered" in a:
                line += (f" (cross on {a['test']} " + "/".join(fmt(x).strip() for x in a["cross_decoding_centered"].values())
                         + f" vs 0.5 +- {CROSS_DECODING_MAX_DISTANCE}, |cos| {fmt(a['abs_cos']).strip()} vs < {fmt(a['cos_limit']).strip()}"
                         + f"; {a['note']})")
        lines.append(line + ("" if d.get("points") else f" ({d['note']})"))
    g = v["gh3"]
    vals = "; ".join(f"{pt} " + "/".join(fmt(x).strip() for x in d[f"{NEGATION_WORDING}_auroc_centered"].values())
                     for pt, d in g["points"].items())
    lines.append(f"  {NEGATION_WORDING}: " + (g["message"] if g["flag"] else "no flag")
                 + f" ({NEGATION_WORDING} centered AUROC per goal point, new_wording/new_both: {vals})")
    return lines


# ---------------------------------------------------------------- summary table

def fmt(v, width=5):
    return f"{'-':>{width}}" if v is None else f"{v:>{width}.2f}"


def fmt_p(v):
    return "-" if v is None else f"{v:.3f}"


def yes(v):
    return "-" if v is None else ("yes" if v else "no")


NOT_TRANSFER = "not a transfer test: the tie lines belong to the tasks"
# The four measures of the layer table, each with its random and shuffled-label 95th percentile.
MEASURES = [("AUROC", "auroc", f"random_p{PCT}", f"shuffled_p{PCT}"),
            ("cent", "auroc_centered", f"random_p{PCT}_centered", f"shuffled_p{PCT}_centered"),
            ("gap", "gap_fraction", f"gap_fraction_random_p{PCT}", f"gap_fraction_shuffled_p{PCT}"),
            ("cos", "cos_test_direction", f"cos_test_direction_random_p{PCT}", f"cos_test_direction_shuffled_p{PCT}")]


def summary(res, n_hs):
    last = min(n_hs, FINAL_NORM) - 1
    lines = ["RQ1 v2 summary.", *verdict_lines(res.get("plan_verdict") or plan_verdict(res)), "",
             "AUROC of the build direction on each test set.",
             "pick d: on the build rows only. goal and rule: leave one build wording of that switch out; shortcut: leave one",
             "  build task out. d = mean left-out pair difference (A - B) / pooled SD of the scores centered per task.",
             f"  The highest d over hidden states 1-{last} picks the hidden state (< marks it).",
             "loto: leave-one-build-task-out AUROC (centered per task); for reference only, it does not pick.",
             "Per test set: AUROC | centered AUROC | gap fraction | cos with the test-set direction. After each:",
             f"  rand / shuf = {PCT}th percentile of random and of shuffled-label directions for that same measure.",
             f"Hidden state 0 is left out (the embedding of one token, the same in every row); {FINAL_NORM}* = after the final norm.",
             "Planned readings: goal and rule at P1 and P3; shortcut at P2 and P3. The others are in the JSON.", ""]
    show = sorted(set(range(4, FINAL_NORM, 4)) | {1, FINAL_NORM - 1, FINAL_NORM})
    show = [l for l in show if l < n_hs]
    for s in SWITCHES:
        for point in PLANNED[s]:
            cell = res["per_switch"][s][point]
            picked = cell["picked"]
            bl = None if picked is None else picked["hidden_state"]
            lines.append(f"== {s} at {point}" + (f" (hidden state picked on the build rows: {bl}; {picked['pick_by']})"
                                                 if bl is not None else " (no hidden state picked: the direction is undefined)"))
            lines.append(f"  {'hs':>4} | pick d  loto |" + "".join(f" {m:>5}  rand  shuf |" for m, *_ in MEASURES))
            for t in TESTS:
                lines.append(f"  -- {t}" + (f" ({NOT_TRANSFER})" if s == "shortcut" and t == "new_wording" else ""))
                for l in sorted(show + ([bl] if bl is not None and bl not in show else [])):
                    row = f"  {l:>3}{'*' if l == FINAL_NORM else ' '} | {fmt(cell['build_pick_d'][l], 6)} {fmt(cell['build_loto_auroc_centered'][l])} |"
                    row += "".join(f" {fmt(cell[k][t][l])} {fmt(cell[r][t][l])} {fmt(cell[sh][t][l])} |" for _, k, r, sh in MEASURES)
                    lines.append(row + (" <" if l == bl else ""))
            bow = res["bag_of_words"][s][point]
            lines.append("  words (token counts, no model): " + "  ".join(
                f"{t} {fmt(bow['auroc'][t]).strip()} (centered {fmt(bow['auroc_centered'][t]).strip()})" for t in TESTS))
            if bl is not None:
                tests = picked["tests"]
                lines.append(f"  at hidden state {bl} (pick d {fmt(picked['build_pick_d']).strip()}, loto "
                             f"{fmt(picked['build_loto_auroc_centered']).strip()}): AUROC [95% interval] | centered "
                             "[95% interval] | label permutation p95 and p (raw / centered)")
                for t in TESTS:
                    d = tests[t]
                    ci = lambda k: f"[{fmt(d[k][0]).strip()}, {fmt(d[k][1]).strip()}]"
                    lines.append(f"    {t:12} {fmt(d['auroc'])} {ci('ci95'):>12} | {fmt(d['auroc_centered'])} {ci('ci95_centered'):>12}"
                                 f" | perm p95 {fmt(d['perm_p95']).strip()}/{fmt(d['perm_p95_centered']).strip()}"
                                 f"  p {fmt_p(d['perm_p_value'])}/{fmt_p(d['perm_p_value_centered'])}"
                                 + (f"  ({NOT_TRANSFER})" if s == "shortcut" and t == "new_wording" else ""))
                mo = cell["max_over_layers_null"]
                lines.append(f"  max over hidden states 1-{last} ({PCT}th pct of each direction's largest AUROC; raw / "
                             "centered), and whether the AUROC at the picked hidden state is above it:")
                for t in TESTS:
                    ab = tests[t]["above_max_over_layers_null"]
                    lines.append(f"    {t:12}" + "  ".join(
                        f"{n} {fmt(mo[f'{n}_p{PCT}'][t]).strip()}/{fmt(mo[f'{n}_p{PCT}_centered'][t]).strip()} "
                        f"above {yes(ab[f'{n}_p{PCT}'])}/{yes(ab[f'{n}_p{PCT}_centered'])}" for n in ("random", "shuffled")))
                lines.append(f"  per held-out task at hidden state {bl} (AUROC inside the task; one-sided sign test of tasks above 0.5):")
                for t in HELDOUT_TASK_TESTS:
                    d = tests[t]
                    lines.append(f"    {t:12}" + "  ".join(f"{k} {fmt(v).strip()}" for k, v in d["per_task_auroc"].items())
                                 + f"  | {d['tasks_above_half']}/{d['n_tasks']} above, p {fmt_p(d['sign_test_p'])}")
                pw = cell["per_wording"][bl]
                lines.append(f"  per wording at hidden state {bl} (AUROC / centered):")
                for t in TESTS:
                    lines.append(f"    {t:12}" + "  ".join(f"{wid} {fmt(v['auroc']).strip()}/{fmt(v['auroc_centered']).strip()}"
                                                       for wid, v in pw[t].items()))
                lo = cell["leave_one_out"][bl]
                lines.append(f"  leave one wording out at hidden state {bl} (build tasks / held-out tasks, AUROC):")
                for f, d in lo.items():
                    lines.append(f"    {f:13}" + "  ".join(f"{wid} {fmt(v['auroc_build_tasks']).strip()}/{fmt(v['auroc_heldout_tasks']).strip()}"
                                                        for wid, v in d.items()))
                it = cell["interaction"][bl]
                lines.append(f"  interaction at hidden state {bl}: cosines between the 4 within-level directions: "
                             f"min {fmt(it['min_cos']).strip()}, mean {fmt(it['mean_cos']).strip()}")
                lines.append(f"  cross-decoding at hidden state {bl}: centered AUROC of this direction on the labels of each switch:")
                for t in TESTS:
                    lines.append(f"    {t:12}" + "  ".join(f"{s2} {fmt(v).strip()}" for s2, v in tests[t]["cross_decoding_centered"].items()))
                sep = picked["separation"]
                lines.append(f"  separation at hidden state {bl}: split-half cos {fmt(sep['split_half_cos']).strip()}; " + "; ".join(
                    f"cos with {o} {fmt(v).strip()} ({o} split-half {fmt(sep['split_half_cos_of'][o]).strip()})"
                    for o, v in sep["cos_with"].items()))
            lines.append("")
    lines.append("== cosine between the switch directions, and the split-half noise ceiling of each direction (mean cosine")
    lines.append(f"   between directions built on two halves of the build tasks, {N_HALVES} splits)")
    lines.append("  hs  " + "".join(f" | {p:^40}" for p in POINTS))
    lines.append("      " + " |   g-r   g-s   r-s  half     g     r     s" * len(POINTS))
    for l in show:
        lines.append(f"{l:>4}{'*' if l == FINAL_NORM else ' '} " + "".join(
            " | " + " ".join(fmt(res["cos_between_switches"][p][k][l]) for k in res["cos_between_switches"][p])
            + "      " + " ".join(fmt(res["split_half_cos"][p][s][l]) for s in SWITCHES) for p in POINTS))
    lines.append("")
    lines.append("== share of variance by factor (descriptive; not additive; the wording shares are confounded "
                 "with the split, see variance_share_note in the JSON)")
    for p in POINTS:
        for l in (8, 16, 24):
            if l < n_hs:
                lines.append(f"  {p} hs {l:>2}: " + "  ".join(f"{f} {100 * res['variance_share'][p][f][l]:.1f}%"
                                                             for f in FACTORS if res['variance_share'][p][f][l] is not None))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- entry points

def run(rows, acts, meta, out, shuffle=SHUFFLES[0]):
    """The whole analysis: rows[i] describes acts[i]. Writes the results JSON to `out` and the summary
    table next to it. Used by main() and by the notebook."""
    print(f"{len(rows)} rows | activations {acts.shape} | model {meta.get('model')} @ {meta.get('revision')}")
    assert len(rows) == len(acts) and np.isfinite(acts).all(), "rows and activations do not match, or NaN / inf"
    res = analyze(rows, acts, shuffle=shuffle)
    res["meta"] = meta
    text = summary(res, acts.shape[2])
    print(text)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f)
    (out.parent / "rq1_summary.txt").write_text(text)
    print("wrote", out, "and", out.parent / "rq1_summary.txt")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs" / "rq1_qwen35_9b"))
    ap.add_argument("--out", default=str(ROOT / "results" / "rq1_results.json"))
    ap.add_argument("--shuffle", choices=SHUFFLES, default=SHUFFLES[0],
                    help="shuffled-label baseline; 'cell' reproduces the RQ1 v2 run of 2026-10-19")
    args = ap.parse_args()
    run(*load(args.run), args.out, shuffle=args.shuffle)


if __name__ == "__main__":
    main()
