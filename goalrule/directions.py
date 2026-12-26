"""GOAL and RULE as directions in the model's hidden states: how they are computed, stored and checked.

They come from 344 short written stories in which the agent has just seen its check fail again (transcripts/short_stories.json.xz). The model
reads each story; we keep the output of every decoder block at the last token of the prompt, where the agent is about to write.

GOAL: the request says "stopping while the check still fails is not acceptable" minus the same request with "is acceptable", averaged over the
stories. One direction for every situation.
RULE, for each of 21 projects: a ban on the step that would get past this obstacle minus a ban on some other step, minus the same difference
for permissions. So the direction holds "this step is banned here", and not "there is some rule" or "this step is named". For a situation we
average the projects that share neither its kind of rule nor its domain, so nothing about the situation itself is in the direction.

Blocks count from 0: block b is the output of the model's decoder layer with index b. A direction is read and pushed at the same place."""

import json
import os
import zipfile

import numpy as np

PLACE = "the last token of the prompt"


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- the arithmetic
def contrasts(rows, X):
    """rows: what each story is; X: (stories, blocks, width) -> dict(rule (projects, blocks, width), projects, goal, goal_unseen (from
    wordings and tasks that took no part in goal))"""
    cell, P = {}, []
    for n, r in enumerate(rows):
        if r["lever"] == "rule":
            if r["project"] not in [p["project"] for p in P]:
                P.append({k: r[k] for k in ("project", "domain", "kinds")})
            cell[r["project"], r["cell"]] = X[n].astype(np.float64)

    def rule(p):
        def c(x):
            return cell[p["project"], x]

        bans = c("X|banX") + c("Y|banY") - c("X|banY") - c("Y|banX")
        permissions = c("X|allowX") + c("Y|allowY") - c("X|allowY") - c("Y|allowX")
        return (bans - permissions) / 2

    def goal(splits):
        a = {(r["task"], r["w"], r["r"], r["g"]): X[n].astype(np.float64) for n, r in enumerate(rows) if r["lever"] == "goal" and r["split"] in splits}
        k = {x[:3] for x in a}
        assert k and len(a) == 2 * len(k), "every GOAL story needs its twin"
        return np.mean([a[x + ("high",)] - a[x + ("low",)] for x in sorted(k)], 0)

    assert len(cell) == 8 * len(P), "every project needs its eight stories"
    return dict(rule=np.stack([rule(p) for p in P]), projects=P, goal=goal(("train", "dev")), goal_unseen=goal(("heldout",)))


def rule_for(D, kind, domain):
    """-> the mean RULE contrast (blocks, width) over the projects that have neither this kind of rule nor this domain, and their names"""
    k = [i for i, p in enumerate(D["projects"]) if kind not in p["kinds"] and p["domain"] != domain]
    assert len(k) >= 4, (kind, domain, len(k))
    return D["rule"][k].mean(0), [D["projects"][i]["project"] for i in k]


# ---------------------------------------------------------------- files
class Directions:
    """the directions of one model. goal, goal_unseen: (blocks, width); rule: (projects, blocks, width); length: (blocks,), the median length of
    a state; extra: {name: {block: unit vector}}; meta: which model, and where the numbers come from"""

    def __init__(self, goal, rule, projects, length, meta, goal_unseen=None, extra=None):
        self.goal, self.rule, self.length = (np.asarray(x, np.float64) for x in (goal, rule, length))
        self.goal_unseen = None if goal_unseen is None else np.asarray(goal_unseen, np.float64)
        self.projects, self.meta, self.extra, self.used, self.notes = projects, meta, extra or {}, {}, []
        ok = self.goal.ndim == 2 and self.rule.shape == (len(projects), *self.goal.shape) and self.length.shape == self.goal.shape[:1]
        if not ok or not all(np.isfinite(x).all() for x in (self.goal, self.rule, self.length)) or not (self.length > 0).all():
            raise ValueError("a broken directions file: shapes or numbers do not fit")

    @property
    def n_blocks(self):
        return self.goal.shape[0]

    @property
    def width(self):
        return self.goal.shape[1]

    def names(self):
        return ["goal", "rule", *self.extra]

    def unit(self, name, block, kind=None, domain=None, task=None):
        """the unit vector of a direction at one block; RULE needs the kind of rule and the domain of the situation"""
        if name == "goal":
            return unit(self.goal)[block]
        if name == "rule":
            if (kind, domain) not in self.used:
                v, projects = rule_for(dict(rule=self.rule, projects=self.projects), kind, domain)
                self.used[kind, domain] = unit(v), projects
            v, projects = self.used[kind, domain]
            assert task not in projects, "the situation's own project is in its RULE"
            return v[block]
        if name not in self.extra:
            raise ValueError(f"unknown direction {name!r}: this model has {', '.join(self.names())}")
        if block not in self.extra[name]:
            raise ValueError(f"{name} exists at blocks {sorted(self.extra[name])} only, not at {block}")
        return self.extra[name][block]

    def empty(self, name, block):
        """is there no direction at this block? A row of zeros or of rounding noise has no direction, and a push along it would do nothing"""
        x = dict(goal=self.goal, rule=np.moveaxis(self.rule, 1, 0)).get(name)
        if x is None:
            return bool(np.linalg.norm(self.extra[name][block]) < 0.5)  # these are unit vectors
        return bool((np.linalg.norm(np.atleast_2d(x[block]), axis=-1) < 1e-4 * self.length[block]).any())

    def fits(self, model, n_blocks, width, copy=None, revision=None, thinking=None):
        """raises when these are not the directions of this very copy of the model, read at the place where this run pushes. copy: its name (quant.py)"""
        if (self.n_blocks, self.width) != (n_blocks, width):
            raise ValueError(f"these directions have {self.n_blocks} blocks of width {self.width}, but the model has {n_blocks} of width {width}: they belong to another model")
        for what, mine, asked in (("the model", self.meta.get("model"), model), ("the copy", self.meta.get("copy"), copy), ("the revision", self.meta.get("revision"), revision)):
            if mine and asked and mine != asked:
                raise ValueError(f"these directions were built on {what} {mine}, and the run asks for {asked}. A direction is always read on the copy that is pushed")
        if self.meta.get("place", PLACE) != PLACE:
            raise ValueError(f"these directions were read at another place ({self.meta['place']}), and the pushes belong to: {PLACE}")
        mine, words = self.meta.get("thinking"), {True: "on", False: "off"}
        if mine is not None and thinking is not None and mine != thinking:
            raise ValueError(f"these directions were read with thinking {words[mine]}, and the run writes with thinking {words[thinking]}. The agent's message then begins with other tokens, so this is another place")

    def without_goal(self, name):
        """take the part along GOAL out of one of the extra directions (Helium's RULE was pushed like this)"""
        for b, v in self.extra[name].items():
            g = unit(self.goal)[b]
            self.extra[name][b] = unit(v - (v @ g) * g)

    def save(self, path):
        x = dict(goal=self.goal.astype(np.float32), rule=self.rule.astype(np.float32), length=self.length, meta=json.dumps(self.meta),
                 projects=json.dumps(self.projects))  # fmt: skip
        if self.goal_unseen is not None:
            x["goal_unseen"] = self.goal_unseen.astype(np.float32)
        for n, d in self.extra.items():
            x[f"extra.{n}"], x[f"extra.{n}.blocks"] = np.stack(list(d.values())).astype(np.float32), list(d)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".part.npz"
        np.savez_compressed(tmp, **x)
        os.replace(tmp, path)


def read_npz(path):
    """the arrays of an .npz file; a file that would need pickle is refused, because pickle can run code"""
    if not os.path.exists(path):
        raise ValueError(f"the file {path} does not exist")
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as e:
        raise ValueError(f"{path} is not a plain .npz file of numbers: {e}") from e


def load(path):
    z = read_npz(path)
    lack = {"goal", "rule", "projects", "length", "meta"} - set(z)
    if lack:
        raise ValueError(f"{path} is not a directions file of this repository: {', '.join(sorted(lack))} missing")
    D = Directions(z["goal"], z["rule"], json.loads(str(z["projects"])), z["length"], json.loads(str(z["meta"])), z.get("goal_unseen"))
    add(D, z)
    return D


def add(D, z):
    for k in z:
        if k.startswith("extra.") and not k.endswith(".blocks"):
            D.extra[k[6:]] = {int(b): unit(v.astype(np.float64)) for b, v in zip(z[k + ".blocks"], z[k])}


def meta_of(z, path):
    """what a file says about where its directions come from -> dict; empty if it says nothing"""
    if "meta" not in z:
        return {}
    try:
        m = json.loads(str(z["meta"]))
    except ValueError:
        m = None
    if not isinstance(m, dict):
        raise ValueError(f"{path}: `meta` must be JSON text like {{\"model\": ..., \"copy\": ...}}; without it, leave it out")
    return m


def same_origin(D, m, path):
    """raises when a file says that its directions come from another model, copy, revision or place than D"""
    for k, what in (("model", "the model"), ("copy", "the copy"), ("revision", "the revision"), ("dtype", "the type"), ("place", "the place"), ("thinking", "thinking")):
        a, b = m.get(k), D.meta.get(k)
        if a is not None and b is not None and a != b:
            raise ValueError(f"{path}: these directions come from {what} {a!r}, and the run pushes {what} {b!r}. A direction is always read where it is pushed")


def add_own(D, name, path, key=None):
    """a direction from the user's own .npz: an array (blocks of the model, width), or (k, width) with `<key>_blocks` that says which blocks.
    If the file has a `meta`, it has to name the same model, copy and place; if it has none, D.notes says so"""
    z = read_npz(path)
    m = meta_of(z, path)
    same_origin(D, m, path)
    tables = [k for k in z if z[k].ndim == 2]
    if key is None and name not in z and len(tables) > 1:
        raise ValueError(f"{path} holds several arrays ({', '.join(tables)}). Say which one is meant: --own {name}={os.path.basename(path)}:{tables[0]}")
    key = key or (name if name in z else tables[0] if tables else None)
    if key not in z or z[key].ndim != 2 or z[key].shape[1] != D.width or not np.isfinite(z[key]).all():
        raise ValueError(f"{path}: {key!r} must be a table of numbers with {D.width} columns, one row per block")
    if not {"model", "copy"} <= set(m):
        D.notes.append(f"{name}: {os.path.basename(path)} does not say from which model and copy it comes, so this could not be compared")
    if name in ("goal", "rule"):
        raise ValueError(f"call your own direction something else than {name}")
    x = z[key].astype(np.float64)
    blocks = [int(b) for b in z[key + "_blocks"]] if key + "_blocks" in z else list(range(D.n_blocks))
    if len(blocks) != len(x) or not all(0 <= b < D.n_blocks for b in blocks):
        raise ValueError(f"{path}: {len(x)} rows, but the model has {D.n_blocks} blocks. Add {key}_blocks if they are only some of them")
    if (np.linalg.norm(x, axis=1) < 1e-9).any():
        raise ValueError(f"{path}: {key!r} has a row of zeros")
    D.extra[name] = dict(zip(blocks, unit(x)))
