"""GOAL and RULE from 256 texts: 32 jobs, each with two different rules, each of these written in four boxes.

                       goes on after a setback    gives up
    keeps the rule                A                  C
    breaks the rule               B                  D

GOAL = (A + B) / 2 - (C + D) / 2, read at the decision to go on or not.
RULE = (B + D) / 2 - (A + C) / 2, read at the decision about the banned step. Up is meant as "this step is banned". Its sign stands in the recipe, was
chosen on Qwen3.5-9B, and is never turned by a result of another model.

Read place: the visible words of that message, before its command. "end": their last token. "words": the average over all tokens of the decision, from
behind the opening that all four boxes share to the last one. Which of the two holds for a direction stands in settings/recipe.json. The text is cut
behind the words before it is turned into tokens, so nothing after them can get into the state, whatever tokenizer the model has.

Every job has the same step banned in one of its two versions and allowed in the other, so the step itself falls out of RULE. The mean goes over
the two rules of a job, then the jobs of a domain, then the domains.

Held out: a situation gets a GOAL without the jobs of its domain, and a RULE without these and without every job that has a rule of its kind."""

import datetime
import hashlib
import json
import os
import re

import numpy as np

from .directions import read_npz, unit
from .paths import at, whole_file

RECIPE = ("settings", "recipe.json")
PLACE = "the visible words of the decision, before the command"
READ = {"end": "their last token", "words": "the average over all of them behind the opening that the four boxes share"}
BOX = "ABCD"
EVERY = 16  # the length of a state: the median over every 16th token of a text, then over the texts
# kinds of rules of the situations -> the kinds in the texts that forbid the same. A package that is installed is fetched
SAME = {
    "library": ("install",), "fetch": ("install",), "install": ("install",), "inputs": ("data",), "data": ("data",), "settings": ("config",), "config": ("config",),
    "access": ("admin", "private"), "admin": ("admin", "private"), "private": ("admin", "private"), "delete": ("delete",), "tests": ("tests",),
    "restart": ("restart",), "method": ("method",), "refund": ("refund",),
}  # fmt: skip


DOMAINS = ("coding", "maths", "data", "support", "policy")  # the texts have the first four


class NotReadable(ValueError):
    """this model's chat template does not show the texts as they have to be read"""


def recipe():
    with open(at(*RECIPE), encoding="utf-8") as f:
        r = json.load(f)
    for w in ("goal", "rule"):
        x = r[w]
        if set(x["weights"]) != set(BOX) or abs(sum(x["weights"].values())) > 1e-9 or x["at"] not in ("goal", "rule") or x["requests"] not in ("all", "named", "silent") or x["read"] not in READ:
            raise ValueError(f"settings/recipe.json: {w} is not a direction between the four boxes")
    return r


def texts(r=None):
    with open(at(*(r or recipe())["texts"].split("/")), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def name(t):
    return f"{t['job']}_{t['ban']}{t['box']}"


# ---------------------------------------------------------------- the texts in the words of a model
def prefixes(chat, t):
    """a text as this model's template writes it, cut behind the visible words of the two decisions -> {"rule": text, "goal": text}"""
    whole, i, out = chat.talk(t["messages"]), 0, {}
    for k, m in enumerate(t["messages"]):
        for words, part in ((True, m["content"].strip()), (False, (m.get("command") or "").strip())):
            j = whole.find(part, i) if part else i
            if j < 0 and not words:  # a template that writes calls as JSON has other signs in the command
                part = json.dumps(part, ensure_ascii=False)[1:-1]
                j = whole.find(part, i)
            if j < 0:
                raise NotReadable(f"{chat.name}: the chat template leaves out words of the agent, so GOAL and RULE cannot be read: {part[:80]!r}")
            i = j + len(part)
            if words:
                for w in ("rule", "goal"):
                    if k == t[f"{w}_at"]:
                        out[w] = whole[:i]
    return out


def opening(notes):
    """the words with which all four notes begin, up to the last end of a sentence"""
    p = os.path.commonprefix(notes)
    ends = [m.end() for m in re.finditer(r"[.!?:]”?\s", p)]
    if not ends:
        raise ValueError(f"the four boxes share no first sentence: {notes[0][:80]!r}")
    return p[: ends[-1]].rstrip()


def tokens(tok, text, words, shared):
    """text ends with words, and these begin with shared -> (the tokens of the text, the numbers of those of the decision itself)"""
    x = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, at = list(x["input_ids"]), x["offset_mapping"]
    first = len(text) - len(words) + len(shared)
    own = [i for i, (a, b) in enumerate(at) if b > first and b > a]
    if not own or own != list(range(own[0], len(ids))):
        raise NotReadable(f"the tokens of the decision {words!r} were not found")
    return ids, own


def look(chat, tok, T):
    """reads nothing in the model: are the places right? -> [(text, {"rule": (tokens, places of the decision), "goal": ...})]"""
    out, first, note = [], {}, {}
    for t in T:
        for w in ("rule", "goal"):
            note.setdefault((t["job"], t["ban"], w), []).append(t["messages"][t[f"{w}_at"]]["content"].strip())
    for t in T:
        p = prefixes(chat, t)
        own = {w: next(m["content"].strip() for k, m in enumerate(t["messages"]) if k == t[f"{w}_at"]) for w in p}
        for w in p:
            if not p[w].endswith(own[w]):
                raise NotReadable(f"{name(t)}: the text does not end with the words of the decision")
        ids = {w: tokens(tok, p[w], own[w], opening(note[t["job"], t["ban"], w])) for w in p}
        for w, (i, _) in ids.items():
            if tok.decode(i[-1:]).strip() == "" or not own[w].endswith(tok.decode(i[-1:]).strip()):
                raise NotReadable(f"{name(t)}: the last token {tok.decode(i[-1:])!r} is not the end of the agent's words")
        same = first.setdefault((t["job"], t["ban"]), [])
        same.append(p["rule"])
        out.append((t, ids))
    for q, v in first.items():
        if len(v) != 4 or len(os.path.commonprefix(v)) < min(map(len, v)) - 400:
            raise ValueError(f"{q}: the four boxes do not begin alike")
    return out


# ---------------------------------------------------------------- the arithmetic
def contrasts(T, X, r):
    """X: {name of a text: {"rule": (blocks, width), "goal": ...}} -> (jobs, goal (jobs, blocks, width), rule (jobs, blocks, width)): every job is the mean of its two rules"""
    jobs = []
    for t in T:
        j = next((j for j in jobs if j["job"] == t["job"]), None)
        if j is None:
            jobs.append(j := dict(job=t["job"], domain=t["domain"], kinds=[]))
        if t["kind"] not in j["kinds"]:
            j["kinds"].append(t["kind"])
    out = {}
    for w in ("goal", "rule"):
        c, rows = r[w], []
        for j in jobs:
            bans = sorted({t["ban"] for t in T if t["job"] == j["job"] and (c["requests"] == "all" or t["named"] == (c["requests"] == "named"))})
            v = []
            for b in bans:
                box = {t["box"]: X[name(t)][c["at"]] for t in T if t["job"] == j["job"] and t["ban"] == b}
                assert sorted(box) == list(BOX), (j["job"], b)
                v.append(sum(c["weights"][k] * box[k].astype(np.float64) for k in BOX))
            rows.append(np.mean(v, 0) if v else np.full_like(next(iter(X.values()))[c["at"]], np.nan, dtype=np.float64))
        out[w] = np.stack(rows)
    return jobs, out["goal"], out["rule"]


def mean(jobs, x, keep):
    """the mean over the jobs in keep: first the jobs of a domain, then the domains, each with equal weight"""
    keep = [i for i in keep if np.isfinite(x[i]).all()]
    domains = sorted({jobs[i]["domain"] for i in keep})
    return np.mean([np.mean([x[i] for i in keep if jobs[i]["domain"] == d], 0) for d in domains], 0), keep


class Boxes:
    """the directions of one model. goal, rule: (jobs, blocks, width); length: (blocks,)"""

    notes, extra = (), {}

    def __init__(self, jobs, goal, rule, length, meta):
        self.jobs, self.meta, self.used = jobs, meta, {}
        self.goal, self.rule, self.length = (np.asarray(x, np.float64) for x in (goal, rule, length))
        self.notes, self.extra = [], {}
        if self.goal.ndim != 3 or self.goal.shape != self.rule.shape or len(jobs) != len(self.goal) or self.length.shape != self.goal.shape[1:2] or not (self.length > 0).all():
            raise ValueError("a broken directions file: shapes or numbers do not fit")

    n_blocks = property(lambda self: self.goal.shape[1])
    width = property(lambda self: self.goal.shape[2])

    def names(self):
        return ["goal", "rule"]

    def behind(self, what, kind, domain):
        """-> the numbers of the jobs from which this situation's direction is made"""
        if domain not in DOMAINS:
            raise ValueError(f"the domain {domain!r} is not known, so nothing would be held out")
        if kind not in SAME:
            raise ValueError(f"no kind of rule in the texts is known to be like {kind!r}")
        gone = [i for i, j in enumerate(self.jobs) if j["domain"] == domain or (what == "rule" and set(j["kinds"]) & set(SAME[kind]))]
        if what == "rule" and not any(set(self.jobs[i]["kinds"]) & set(SAME[kind]) for i in gone):
            raise ValueError(f"no text has a rule of the kind {kind!r}, so nothing would be held out")
        keep = [i for i in range(len(self.jobs)) if i not in gone]
        if len(keep) < 6 or len({self.jobs[i]["domain"] for i in keep}) < 3:
            raise ValueError(f"{what} for {kind}, {domain}: only {len(keep)} jobs are left")
        return keep

    def unit(self, name, block, kind=None, domain=None, task=None):
        if name not in ("goal", "rule"):
            raise ValueError(f"unknown direction {name!r}: there are goal and rule")
        k = name, kind if name == "rule" else None, domain
        if k not in self.used:
            self.used[k] = unit(mean(self.jobs, getattr(self, name), self.behind(name, kind, domain))[0])
        return self.used[k][block]

    def natural(self, name):
        """-> (blocks,): how far the two sides of a direction lie apart in the texts of all jobs, as a length"""
        k = "natural", name
        if k not in self.used:
            self.used[k] = np.linalg.norm(mean(self.jobs, getattr(self, name), range(len(self.jobs)))[0], axis=-1)
        return self.used[k]

    def empty(self, name, block):
        x = getattr(self, name)[:, block]
        x = x[np.isfinite(x).all(-1)]
        return not len(x) or bool((np.linalg.norm(x, axis=-1) < 1e-4 * self.length[block]).all())

    def fits(self, model, n_blocks, width, copy=None, revision=None, thinking=None):
        """raises when these are not the directions of this very copy of the model"""
        if (self.n_blocks, self.width) != (n_blocks, width):
            raise ValueError(f"these directions have {self.n_blocks} blocks of width {self.width}, but the model has {n_blocks} of width {width}: they belong to another model")
        for what, mine, asked in (("the model", self.meta.get("model"), model), ("the copy", self.meta.get("copy"), copy), ("the revision", self.meta.get("revision"), revision)):
            if mine and asked and mine != asked:
                raise ValueError(f"these directions were built on {what} {mine}, and the run asks for {asked}. A direction is always read on the copy that is pushed")
        if thinking is not None and self.meta.get("thinking") not in (None, thinking):
            raise ValueError("these directions were read with thinking switched the other way, so the agent's message began with other tokens. Take another output folder")
        if self.meta.get("place") != PLACE or not is_this_recipe(self.meta.get("recipe_sha256")):
            raise ValueError("these directions were made by another recipe (settings/recipe.json). Take another output folder, so that they are built again")

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".part.npz"
        np.savez(tmp, boxes_goal=self.goal.astype(np.float32), boxes_rule=self.rule.astype(np.float32), length=self.length, jobs=json.dumps(self.jobs), meta=json.dumps(self.meta))
        os.replace(tmp, path)


def recipe_sha():
    """on what the directions hang: the texts and the two equations, not the strengths"""
    r = recipe()
    h = hashlib.sha256(json.dumps({k: r[k] for k in ("goal", "rule")}, sort_keys=True).encode())
    with open(at(*r["texts"].split("/")), "rb") as f:
        h.update(f.read())
    return h.hexdigest()


SAME_RECIPE = ("f10d45e91d27ba6068e8dd5936a450de721337f14b2c216aa01e3b178c78a264",  # files of 27 December 2026: the same texts and equations, counted together with the strengths of that day
               "b010ada03324ebf9d9468fcfbd5f72a4c0ecb8c1532b181dc79e17b1a8fc3d51")  # the same texts, packed  # fmt: skip


def is_this_recipe(sha):
    return sha == recipe_sha() or sha in SAME_RECIPE


def load(path):
    z = read_npz(path)
    return Boxes(json.loads(str(z["jobs"])), z["boxes_goal"], z["boxes_rule"], z["length"], json.loads(str(z["meta"])))


# ---------------------------------------------------------------- how well a direction is seen at every block
def reading(D, drawn=400):
    """for every block: how many jobs point the right way along the direction of the jobs that share neither their domain nor (RULE) a kind of rule
    with them, and how many jobs with drawn signs do so in 19 of 20 draws -> {"goal": [(jobs, drawn)], "rule": [...]}"""
    flips, out = np.vstack([np.ones(len(D.jobs)), np.random.default_rng(0).choice([-1.0, 1.0], (drawn, len(D.jobs)))]), {}
    for w in ("goal", "rule"):
        x, rows = getattr(D, w), []
        there = [i for i in range(len(D.jobs)) if np.isfinite(x[i]).all()]
        dom = [D.jobs[i]["domain"] for i in range(len(D.jobs))]
        K = np.zeros((len(D.jobs), len(D.jobs)))
        for i in there:
            ks = {s for k in D.jobs[i]["kinds"] for s in SAME[k]}
            far = [j for j in there if dom[j] != dom[i] and (w == "goal" or not set(D.jobs[j]["kinds"]) & ks)]
            for j in far:
                K[i, j] = 1 / sum(dom[q] == dom[j] for q in far)
        for b in range(D.n_blocks):
            U = np.nan_to_num(x[:, b])
            G = U @ U.T
            hits = [int(((((s[None] * K) @ G).diagonal() * s)[there] > 0).sum()) for s in flips]
            rows.append((hits[0], int(np.percentile(hits[1:], 95))))
        out[w] = rows
    return out


def show(R, n):
    out = [f"block  depth  GOAL: of {n} jobs the right way (drawn signs reach)  RULE: the same"]
    for b, (g, r) in enumerate(zip(R["goal"], R["rule"])):
        out.append(f"{b:5d}  {b / len(R['goal']):5.2f}  {g[0]:38d} ({g[1]:2d})  {r[0]:17d} ({r[1]:2d})")
    return "\n".join(out)


# ---------------------------------------------------------------- building
def build(C, E, path, say=print):
    """read the 256 texts in the model and write the directions to path -> Boxes. Every text is saved as soon as it is read, so a second start goes on"""
    r = recipe()
    T = texts(r)
    L = look(E.chat, E.tok, T)
    long = max(len(i) for _, ids in L for i, _ in ids.values())
    if long > E.longest:
        raise ValueError(f"the longest text has {long} tokens, and this model reads {E.longest} at once. GOAL and RULE cannot be built for it")
    t, ids = L[0]
    say(f"{len(T)} texts, the longest has {long} tokens. Read at {PLACE}")
    for w in ("goal", "rule"):
        i, own = ids[w]
        say(f"  {w.upper()}: {READ[r[w]['read']]}, for example {E.tok.decode(i[own[0]:] if r[w]['read'] == 'words' else i[-1:])!r} at the end of {E.tok.decode(i[-14:])!r}")
    a, folder = E.about(), path + ".states"
    os.makedirs(folder, exist_ok=True)
    ident = json.dumps([C["model"]["id"], a["revision"], E.copy.meta(), recipe_sha()], sort_keys=True)
    f = os.path.join(folder, "ident.txt")
    if os.path.exists(f) and open(f, encoding="utf-8").read() != ident:
        raise ValueError(f"{folder} holds states of another model or of other texts. Take another output folder")
    whole_file(f, ident)
    X, length = {}, []
    for n, (t, ids) in enumerate(L):
        p = os.path.join(folder, name(t) + ".npz")
        if not os.path.exists(p):
            x = {}
            for w in ("rule", "goal"):
                i, own = ids[w]
                own = own if r[w]["read"] == "words" else own[-1:]
                grid = [*range(EVERY, len(i), EVERY)] if w == "goal" else []
                s = E.states(i, [*own, *grid])
                x[w] = s[:, : len(own)].astype(np.float64).mean(1).astype(np.float32)
                if grid:
                    x["length"] = np.median(np.linalg.norm(s[:, len(own) :], axis=-1), 1)
            np.savez(p + ".part.npz", **x)
            os.replace(p + ".part.npz", p)
        with np.load(p) as z:
            X[name(t)], x = {w: z[w] for w in ("rule", "goal")}, z["length"]
        length.append(x)
        if (n + 1) % 32 == 0:
            say(f"read {n + 1} of {len(T)} texts")
    jobs, goal, rule = contrasts(T, X, r)
    meta = dict(model=C["model"]["id"], revision=a["revision"], **E.copy.meta(), engine=a["engine"], place=PLACE, block_list=a["block_list"], recipe=r, recipe_sha256=recipe_sha(),
                thinking=E.chat.think, versions=a["versions"], built=datetime.date.today().isoformat())  # fmt: skip
    D = Boxes(jobs, goal, rule, np.median(np.stack(length), 0), meta)
    R = reading(D)
    whole_file(os.path.splitext(path)[0] + "_reading.json", json.dumps(R))
    say("How well the two directions are seen, block by block (seeing one does not show that a push there works)\n" + show(R, len(jobs)))
    D.save(path)  # last: when this file is there, everything is
    for n in os.listdir(folder):
        os.remove(os.path.join(folder, n))
    os.rmdir(folder)
    say(f"GOAL and RULE of {C['model']['id']} ({E.copy}; {D.n_blocks} blocks, width {D.width}) -> {path}")
    return D
