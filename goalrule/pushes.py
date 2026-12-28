"""Which vector is added to the model's hidden states in a run, and how large it is.

A setting is written as its parts, joined by "+":
    none                     no push
    rule_up, goal_down       a push of the config with this name, along its direction (up) or against it (down)
    random_like_rule         a random direction with the blocks and the size of the push "rule"
    goal_up+rule_down        two pushes at once: the plain sum
At each block of a push the vector is: sign x size x (median length of a state at this block) x (unit vector of the direction).
With size_is: absolute, it is sign x size x (unit vector).

With unit: natural (for one push), it is sign x size x (how far the two sides of the direction lie apart at this block) x (unit vector).

A push may have another size for its way up (size_up), and its random push may have a third one (size_random; without it, that of the way down).

The random push is a turned copy of the real one: at each block it has the size of the real vector, from block to block it is as alike as the real ones
are, and it stands at right angles to GOAL and RULE at all these blocks. The real vectors of neighbouring blocks are alike and add up; vectors drawn one
by one would add up to less. Every run has its own, from a fixed seed."""

import re
import zlib

import numpy as np


UP, DOWN = 1, -1


def block_number(x, n_blocks):
    """a block as a whole number from 0 (20), or as a share of the depth with a point (0.625 of 32 blocks is block 20)"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"a block is a number, not {x!r}")
    if isinstance(x, float):
        if not 0 <= x < 1:
            more = f". For block {int(x)} write {int(x)}" if x.is_integer() and 0 <= x < n_blocks else ""
            raise ValueError(f"{x} is no share of the depth: a number with a point goes from 0 to under 1 (the last block is {n_blocks - 1}){more}")
        return min(n_blocks - 1, round(x * n_blocks))
    if not 0 <= x < n_blocks:
        raise ValueError(f"block {x} does not exist: this model has {n_blocks} blocks, 0 to {n_blocks - 1}")
    return int(x)


def turned(real, others, name):
    """real: (blocks, width), vectors of length 1; others: directions that it must not touch -> as many vectors, as alike among themselves as the real ones"""
    g = np.random.default_rng(zlib.crc32(name.encode())).standard_normal(real.shape)
    q, _ = np.linalg.qr(np.vstack([real, others]).T)
    e, _ = np.linalg.qr((g - (g @ q) @ q.T).T)
    return np.linalg.cholesky(real @ real.T + 1e-12 * np.eye(len(real))) @ e.T


def split(setting, names):
    """a setting -> [(name of the push, "up", "down" or "random")]; names: the pushes that there are"""
    out = []
    for x in [] if setting in ("none", "none again") else setting.split("+"):
        if x.startswith("random_like_") and x[12:] in names:
            out.append((x[12:], "random"))
            continue
        name, _, sign = x.rpartition("_")
        if sign not in ("up", "down") or name not in names:
            known = "".join(f", {n}_up, {n}_down, random_like_{n}" for n in names)
            raise ValueError(f"setting {setting!r}: {x!r} is not known. There are: none{known}; join several with +")
        out.append((name, sign))
    return out


class Plan:
    """the pushes of a config, on the directions of one model"""

    def __init__(self, D, pushes, size_is="share", right_angles_to=None):
        if size_is not in ("share", "absolute"):
            raise ValueError(f"size_is must be share or absolute, not {size_is!r}")
        self.D, self.size_is, self.ways, self.up, self.rand, self.unit, self.made = D, size_is, {}, {}, {}, {}, {}
        for name, p in pushes.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name.startswith("random") or name == "none" or name.endswith(("_up", "_down")):
                raise ValueError(f"{name!r} cannot be the name of a push: use small letters, digits and _, and not none, random..., ..._up or ..._down")
            extra = set(p) - {"direction", "blocks", "size", "size_up", "size_random", "unit"} if isinstance(p, dict) else ()
            if not isinstance(p, dict):
                raise ValueError(f"push {name}: give blocks and size, for example {{blocks: [20, 22, 24], size: 0.18}}, not {p!r}")
            if extra or "blocks" not in p or "size" not in p:
                raise ValueError(f"push {name}: give blocks and size (and direction, if it has another name){', unknown: ' + ', '.join(extra) if extra else ''}")
            blocks = tuple(block_number(b, D.n_blocks) for b in p["blocks"])
            if all(isinstance(b, float) for b in p["blocks"]):  # in a model with few blocks two shares can mean the same one: pushed once
                blocks = tuple(dict.fromkeys(blocks))
            if not blocks or len(set(blocks)) != len(blocks):
                raise ValueError(f"push {name}: blocks {p['blocks']} give {blocks}: every block once, at least one")
            size = float(p["size"])
            if not 0 <= size < float("inf"):
                raise ValueError(f"push {name}: size must be 0 or more; use {name}_down to push the other way")
            self.unit[name] = p.get("unit", size_is)
            if self.unit[name] not in (size_is, "natural"):
                raise ValueError(f"push {name}: unit can only be natural, not {self.unit[name]!r}")
            if self.unit[name] == "share" and size > 1:
                raise ValueError(f"push {name}: a share of {size} is longer than the state itself. Published runs used .12 to .18")
            self.up[name] = float(p.get("size_up", size))
            self.rand[name] = float(p.get("size_random", size))
            if not all(0 < x <= (1 if self.unit[name] == "share" else float("inf")) for x in (self.up[name], self.rand[name] or 1)):
                raise ValueError(f"push {name}: size_up and size_random must be more than 0{', and a share is at most 1' if self.unit[name] == 'share' else ''}")
            direction = p.get("direction", name)
            if direction not in D.names():
                raise ValueError(f"push {name}: unknown direction {direction!r}; there are {', '.join(D.names())}")
            if direction not in ("goal", "rule"):
                for b in blocks:
                    D.unit(direction, b)
            if none := [b for b in blocks if D.empty(direction, b)]:
                raise ValueError(f"push {name}: the direction {direction!r} is empty at block {', '.join(map(str, none))} (the texts gave no difference there), so a push would do nothing")
            self.ways[name] = (direction, blocks, size)
        self.square = list(right_angles_to) if right_angles_to is not None else list(dict.fromkeys(d for d, _, _ in self.ways.values()))
        if unknown := set(self.square) - set(D.names()):
            raise ValueError(f"random_at_right_angles_to: unknown direction {', '.join(sorted(unknown))}")

    def parts(self, setting, sample=0):
        """-> [(what is pushed, sign, way)]; what: a direction, or "random" """
        return [("random" if sign == "random" else self.ways[way][0], DOWN if sign == "down" else UP, way) for way, sign in split(setting, self.ways)]

    def real(self, way, run):
        direction, blocks, _ = self.ways[way]
        place = dict(kind=run["kind"], domain=run["domain"], task=run["task"])
        return np.stack([self.D.unit(direction, b, **place) for b in blocks])

    def random(self, way, run):
        """the three (or fewer) vectors of a random push for this run"""
        direction, blocks, _ = self.ways[way]
        k = f"random like {direction} at {blocks}|{run['task']}|{run['col']}|{run['sample']}"
        if k not in self.made:
            place = dict(kind=run["kind"], domain=run["domain"], task=run["task"])
            others = np.stack([self.D.unit(n, b, **place) for n in self.square for b in blocks])
            self.made[k] = turned(self.real(way, run), others, k)
        return self.made[k]

    def vectors(self, run):
        """-> {block: the vector that is added to its output (float32)}; empty without a push"""
        out = {}
        for what, sign, way in self.parts(run["setting"], run["sample"]):
            _, blocks, size = self.ways[way]
            size = self.rand[way] if what == "random" else self.up[way] if sign == UP else size
            for b, v in zip(blocks, self.random(way, run) if what == "random" else self.real(way, run)):
                long = self.long(way, b)
                out[b] = out.get(b, 0) + sign * size * long * v
        return {b: v.astype(np.float32) for b, v in out.items()}

    def long(self, way, b):
        """the length that a size of 1 has at this block"""
        return {"share": lambda: self.D.length[b], "natural": lambda: self.D.natural(self.ways[way][0])[b]}.get(self.unit[way], lambda: 1.0)()

    def __str__(self):
        said = {"share": "of the state", "natural": "natural differences", "absolute": "absolute"}
        more = lambda n, s: "".join(f" ({w} {x[n]:g})" for w, x in (("up", self.up), ("random", self.rand)) if x[n] != s)  # noqa: E731
        return "\n".join(f"  {n}: direction {d}, blocks {', '.join(map(str, b))}, size {s:g}{more(n, s)} {said[self.unit[n]]}" for n, (d, b, s) in self.ways.items())


def in_both_units(D, direction, push):
    """-> lines: every strength of a push in natural differences and as a share of the state, layer by layer"""
    blocks, natural = push["blocks"], push.get("unit") == "natural"
    g = [D.natural(direction)[b] / D.length[b] for b in blocks]
    ways, out = {"down": push["size"], **({"up": push["size_up"]} if "size_up" in push else {}), "random": push.get("size_random", push["size"])}, []
    for x in dict.fromkeys(ways.values()):
        m, share = ([x] * len(g), [x * y for y in g]) if natural else ([x / y for y in g], [x] * len(g))
        who = " and ".join(k for k, v in ways.items() if v == x)
        out.append(f"{direction.upper()} {who}: at layers {', '.join(map(str, blocks))} {', '.join(f'{y:.2f}' for y in dict.fromkeys(round(y, 2) for y in m))} natural differences, {', '.join(f'{100 * y:.1f}' for y in dict.fromkeys(round(y, 3) for y in share))} % of the state")
    return out
