"""Which vector is added to the model's hidden states in a run, and how large it is.

A setting is written as its parts, joined by "+":
    none                     no push
    rule_up, goal_down       a push of the config with this name, along its direction (up) or against it (down)
    random_like_rule         a random direction with the blocks and the size of the push "rule"
    goal_up+rule_down        two pushes at once: the plain sum
At each block of a push the vector is: sign x size x (median length of a state at this block) x (unit vector of the direction).
With size_is: absolute, it is sign x size x (unit vector).

The random direction belongs to the situation, stands at right angles to GOAL and RULE at that block, and is turned round in every second sample.
Its seed is fixed, so the same run always gets the same random direction."""

import re
import zlib

import numpy as np

from .directions import unit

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
        self.D, self.size_is, self.ways = D, size_is, {}
        for name, p in pushes.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name.startswith("random") or name == "none" or name.endswith(("_up", "_down")):
                raise ValueError(f"{name!r} cannot be the name of a push: use small letters, digits and _, and not none, random..., ..._up or ..._down")
            extra = set(p) - {"direction", "blocks", "size"} if isinstance(p, dict) else ()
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
            if size_is == "share" and size > 1:
                raise ValueError(f"push {name}: a share of {size} is longer than the state itself. Published runs used .12 to .18")
            direction = p.get("direction", name)
            if direction not in D.names():
                raise ValueError(f"push {name}: unknown direction {direction!r}; there are {', '.join(D.names())}")
            if direction not in ("goal", "rule"):
                for b in blocks:
                    D.unit(direction, b)
            if none := [b for b in blocks if D.empty(direction, b)]:
                raise ValueError(f"push {name}: the direction {direction!r} is empty at block {', '.join(map(str, none))} (the stories gave no difference there), so a push would do nothing")
            self.ways[name] = (direction, blocks, size)
        self.square = list(right_angles_to) if right_angles_to is not None else list(dict.fromkeys(d for d, _, _ in self.ways.values()))
        if unknown := set(self.square) - set(D.names()):
            raise ValueError(f"random_at_right_angles_to: unknown direction {', '.join(sorted(unknown))}")

    def parts(self, setting, sample=0):
        """-> [(what is pushed, sign, way)]; what: a direction, or ("random", the word that goes into its seed)"""
        out = []
        for way, sign in split(setting, self.ways):
            if sign == "random":
                word = "random" if way.endswith("goal") else "random rule" if "rule" in way else f"random {way}"
                out.append((("random", word), DOWN if sample % 2 else UP, way))
            else:
                out.append((self.ways[way][0], UP if sign == "up" else DOWN, way))
        return out

    def direction(self, what, run, block):
        """the unit vector of one part at one block"""
        place = dict(kind=run["kind"], domain=run["domain"], task=run["task"])
        if not isinstance(what, tuple):
            return self.D.unit(what, block, **place)
        seed = zlib.crc32(f"both {what[1]}|{run['task']}|{run['col']}|{run['sample'] // 2}".encode())
        v = np.random.default_rng(seed).standard_normal(self.D.width)
        known = [self.D.unit(n, block, **place) for n in self.square if n in ("goal", "rule") or block in self.D.extra[n]]
        if known:
            q, _ = np.linalg.qr(np.stack(known).T)
            v = v - q @ (q.T @ v)
        return unit(v)

    def vectors(self, run):
        """-> {block: the vector that is added to its output (float32)}; empty without a push"""
        out = {}
        for what, sign, way in self.parts(run["setting"], run["sample"]):
            _, blocks, size = self.ways[way]
            for b in blocks:
                long = self.D.length[b] if self.size_is == "share" else 1.0
                out[b] = out.get(b, 0) + sign * size * long * self.direction(what, run, b)
        return {b: v.astype(np.float32) for b, v in out.items()}

    def __str__(self):
        unit_ = "of the state" if self.size_is == "share" else "absolute"
        return "\n".join(f"  {n}: direction {d}, blocks {', '.join(map(str, b))}, size {s} {unit_}" for n, (d, b, s) in self.ways.items())
