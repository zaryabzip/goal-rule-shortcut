"""Our own engine for long runs: a run keeps what the model has read, so a new message reads only what is new.

It is the model of transformers_engine.py with the same push, the same chances and the same draws; only the making of whole runs is different:
    reading     one run at a time, in pieces, and only the tokens that this run has not read yet
    writing     all runs that are ready, one token each per step. Runs join and leave at any step, and nobody waits for the slowest
    attention   run by run over the keys and values of that run alone, so nothing is padded and a run costs the memory of its own length
    memory      as many runs as the card holds. When it gets full, runs whose commands are at work, then the youngest ones, wait in the memory
                of the machine; what does not fit there either is read again later. An out-of-memory error costs time, never a run

It is written for models whose blocks are full attention, attention with a sliding window, or linear attention as in Qwen3-Next and Qwen3.5, in any
quantization that transformers loads. cannot() says why another model is refused; that one goes to transformers_engine.py. When the model is loaded
and before anything else, the engine compares itself with one plain pass of the model, and stops the program if the chances differ. checks.py then does
the same with whole talks, the real pushes, and runs that leave the card and come back."""

import contextlib
import gc
import math
import os
import time

import numpy as np
import torch

from . import memory
from .base import NotEnoughMemory, Request, first_line, ropes, text_config
from .transformers_engine import TransformersEngine, best_words

NAME = "goalrule_runs"  # of our attention function in transformers
PAGE = 1024  # tokens by which the buffers of a run grow
PIECE = 2048  # tokens read in one pass at most
AREA = 2**25  # tokens read times tokens seen, the size of the mask
MOST = 64  # runs at the same time on a card
FEW = 4  # and on a machine without a card, where nothing says how much memory is left
CLOSE = 0.15  # how far the chances of the 20 best words may lie from those of one plain pass; where it comes from: checks.py
GB = 2**30
KINDS = {"full_attention", "sliding_attention", "linear_attention"}


def full_config(c):
    """a model's config.json as transformers completes it: old files leave out what the class adds. None: the model brings a class of its own"""
    from transformers import CONFIG_MAPPING

    kind = c.get("model_type")
    return CONFIG_MAPPING[kind].from_dict(dict(c)) if kind in CONFIG_MAPPING else None


def kinds_of(config):
    """the kind of every block. Older configs have no list: then all have a window, or none"""
    c = text_config(config)
    kinds = getattr(c, "layer_types", None)
    if kinds is None:
        kinds = ["sliding_attention" if getattr(c, "sliding_window", None) and getattr(c, "use_sliding_window", True) else "full_attention"] * c.num_hidden_layers
    return list(kinds)


def cannot(config):
    """-> "" or the reason why this engine is not for the model. config: the one of a loaded model, or a config.json (dict)"""
    if isinstance(config, dict):
        config = full_config(config)
        if config is None:
            return "transformers has no class of its own for it, so it brings its own code"
    if other := sorted(set(kinds_of(config)) - KINDS):
        return f"it has blocks of the kind {', '.join(other)}"
    c = text_config(config)
    if not getattr(c, "num_attention_heads", None):
        return "it has no attention"
    if getattr(c, "num_kv_shared_layers", None):
        return "some of its blocks use the keys and values of other blocks"
    if turning := ropes(c) & {"longrope", "dynamic"}:  # what was kept of the first tokens would then be wrong
        return f"it counts the places of all tokens anew when a text gets long ({', '.join(turning)})"
    return ""


class Kept:
    """what one run keeps: the tokens that were read, their marks, keys and values of the attention blocks, the states of the linear blocks"""

    def __init__(self):
        self.dropped = False  # for want of room
        self.clear()

    def drop(self):
        self.dropped = self.dropped or self.n > 0
        self.clear()

    def clear(self):
        self.ids, self.marks, self.kv, self.conv, self.rec, self.last, self.away = [], [], {}, {}, {}, None, False

    @property
    def n(self):
        return len(self.ids)

    def tensors(self):
        return [t for x in self.kv.values() for t in x] + [*self.conv.values(), *self.rec.values()]

    def bytes(self):
        return sum(t.numel() * t.element_size() for t in self.tensors())

    def grow(self, block, like, n):
        """buffers for n tokens in this block"""
        old = self.kv.get(block)
        if old is not None and old[0].shape[2] >= n:
            return
        shape = (1, like.shape[1], (n // PAGE + 1) * PAGE, like.shape[3])
        new = [torch.empty(shape, dtype=like.dtype, device=like.device) for _ in "kv"]
        if old is not None:
            for a, b in zip(new, old):
                a[:, :, : self.n] = b[:, :, : self.n]
        self.kv[block] = new

    def move(self, dev):
        """to the memory of the machine or back to the card. If it fails, nothing has changed"""
        kv = {b: [t[:, :, : self.n].to(dev, copy=True) for t in x] for b, x in self.kv.items()}
        conv, rec = ({b: t.to(dev, copy=True) for b, t in x.items()} for x in (self.conv, self.rec))
        self.kv, self.conv, self.rec = kv, conv, rec


class Slot:
    """the states of one linear block for the runs of a pass, as the model wants to find them"""

    def __init__(self):
        self.conv_states, self.recurrent_states, self.record_past = {0: None}, {0: None}, False


class Rows:
    """the cache that the model sees in one pass: the runs of the batch"""

    def __init__(self, runs, kinds, window):
        self.runs, self.kinds, self.window, self.masks = runs, kinds, window, {}
        self.is_sliding = [k == "sliding_attention" for k in kinds]
        self.linear = [b for b, k in enumerate(kinds) if k == "linear_attention"]
        self.layers = {b: Slot() for b in self.linear}
        views = []
        for b in self.linear if runs[0].n else ():
            for name, place in (("conv", self.layers[b].conv_states), ("rec", self.layers[b].recurrent_states)):
                place[0] = torch.cat([getattr(r, name)[b] for r in runs]) if len(runs) > 1 else getattr(runs[0], name)[b]
                views.append((name, b, place[0]))
        for name, b, t in views:  # the model writes into the joined states in place; each run holds its own row of them
            for i, r in enumerate(runs):
                getattr(r, name)[b] = t[i : i + 1]

    def part(self):
        """the batch ends: every run gets its own copy of its states"""
        for b in self.linear if len(self.runs) > 1 else ():
            for r in self.runs:
                r.conv[b], r.rec[b] = r.conv[b].clone(), r.rec[b].clone()

    def take_states(self):
        """after the first piece of a text the states belong to the run"""
        for b in self.linear:
            self.runs[0].conv[b], self.runs[0].rec[b] = self.layers[b].conv_states[0], self.layers[b].recurrent_states[0]

    # what the models ask a cache (transformers 5.20 looks into `layers`, 5.22 asks get_conv_state and get_recurrent_state)
    def get_seq_length(self, *_, **__):
        return self.runs[0].n

    def has_previous_state(self, *_, **__):
        return self.runs[0].n > 0

    def is_recording_past(self, *_, **__):
        return False

    def get_conv_state(self, block, state_idx=0):
        only_first(state_idx)
        return self.layers[block].conv_states[0]

    def get_recurrent_state(self, block, state_idx=0):
        only_first(state_idx)
        return self.layers[block].recurrent_states[0]

    def update_conv_state(self, x, block, state_idx=0, conv_kernel_size=None, **_):
        only_first(state_idx)
        c, k = self.layers[block].conv_states, conv_kernel_size or x.shape[-1]
        if c[0] is None:
            c[0] = torch.nn.functional.pad(x, (k, 0))[..., -k:].clone()
            return x
        x = torch.cat([c[0], x], -1)
        c[0].copy_(x[..., -k:])
        return x  # the model drops the old columns after its convolution

    def update_recurrent_state(self, x, block, state_idx=0, **_):
        only_first(state_idx)
        r = self.layers[block].recurrent_states
        if r[0] is None:
            r[0] = x.clone()
        else:
            r[0].copy_(x)
        return r[0]

    def update(self, k, v, block, *_, **__):
        for i, r in enumerate(self.runs):
            r.grow(block, k, r.n + k.shape[2])
            for old, new in zip(r.kv[block], (k, v)):
                old[0, :, r.n : r.n + new.shape[2]] = new[i]
        return self, self  # attention() below gets this object in the place of the keys

    def to(self, *_, **__):
        return self  # a block that uses the keys of another one asks for them on its card

    def mask(self, r, s, window, dev):
        """which of the r.n + s tokens each of the s new ones sees; None: all that stand before it, and it is the first piece"""
        n = r.n + s
        cut = window is not None and n > window
        if not r.n and not cut:
            return None
        if (n, s, cut) not in self.masks:
            m = torch.ones(s, n, dtype=torch.bool, device=dev).tril(r.n)
            self.masks[n, s, cut] = (m.triu(r.n - window + 1) if cut else m)[None, None]
        return self.masks[n, s, cut]

    def attend(self, block, q, scale, sinks=None):
        """q: (runs, heads, tokens, size). One key head serves G query heads. For a single token these are G places of one query; more tokens take G calls"""
        heads, s, size = q.shape[1:]
        window = self.window if self.is_sliding[block] else None
        out = []
        for i, r in enumerate(self.runs):
            n = r.n + s
            k, v = (t[:, :, :n] for t in r.kv[block])
            g = k.shape[1]
            x = q[i].reshape(1, g, heads // g, s, size)
            if s == 1:
                first = 0 if window is None else max(0, n - window)
                y = one_run(x[:, :, :, 0], k[:, :, first:], v[:, :, first:], scale, None if sinks is None else sinks.reshape(1, g, -1, 1))[:, :, :, None]
            else:
                m = self.mask(r, s, window, q.device)
                sink = [None if sinks is None else sinks.reshape(1, g, -1, 1)[:, :, j : j + 1] for j in range(heads // g)]
                y = torch.stack([one_run(x[:, :, j], k, v, scale, sink[j], m, m is None) for j in range(heads // g)], 2)
            out.append(y.reshape(1, heads, s, size))
        return torch.cat(out).transpose(1, 2).contiguous()


def only_first(state_idx):
    if state_idx:
        raise NotImplementedError("a block with more than one state of a kind")


def one_run(q, k, v, scale, sink=None, mask=None, causal=False):
    """the attention of one run. sink: gpt-oss lets every head also look at nothing, with a learned weight"""
    if sink is None:
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, scale=scale)
    w = q @ k.transpose(2, 3) * scale
    if causal:
        mask = torch.ones(w.shape[-2:], dtype=torch.bool, device=w.device).tril()
    if mask is not None:
        w = w.masked_fill(~mask, torch.finfo(w.dtype).min)
    return torch.cat([w, sink.to(w.dtype).expand(*w.shape[:3], 1)], -1).softmax(-1)[..., :-1] @ v


def attention(module, query, key, value, mask, scaling=None, **_):
    return key.attend(module.layer_idx, query, scaling, getattr(module, "sinks", None)), None


class CachedEngine(TransformersEngine):
    name = "cached"

    def __init__(self, C, say=print, **more):
        super().__init__(C, say, **more)
        if no := cannot(self.model.config):
            raise ValueError(f"the engine cached is not for this model: {no}. Take --engine transformers")
        if (getattr(self.config, "rope_parameters", None) or {}).get("llama_4_scaling_beta") and not self.positions:
            raise ValueError("this model scales its attention by the place of a token and does not take the places from us, so runs of different lengths would be wrong together")
        self.kinds, self.window = kinds_of(self.model.config), getattr(self.config, "sliding_window", None)
        self.budget = self.shelf = math.inf  # bytes for the runs on the card, and in the memory of the machine
        self.squeeze = None  # (budget, shelf) that the checks set, to see runs leave the card and come back
        self.watch = None  # the checks look at the chances before every word: watch(request, chances)
        self.per_token = self.fixed = 0  # bytes of a run, measured on the first one
        self.measured = False
        self.kept, self.age, self.joined, self.lean = {}, {}, None, 0
        self.stat = dict(read=0, again=0, changed=0, parked=0, short=0, steps=0, written=0, most=0)
        self._compare_itself()

    # ------------------------------------------------------------ one pass
    def _feed(self, rows, reqs, ids, marks):
        """the next tokens of each run, as many for all, through the model -> the logits after the last one"""
        runs, s = rows.runs, len(ids[0])
        rows.masks, first = {}, not runs[0].n
        self._set(reqs, np.array(marks, dtype=bool))
        if self.push is not None:
            self.push["seen"] = []
        t = torch.tensor(ids, device=self.dev)
        where = torch.tensor([list(range(r.n, r.n + s)) for r in runs], device=self.dev)
        kw = {"position_ids": where} if self.positions else {}
        x = self.model(input_ids=t, past_key_values=rows, use_cache=True, **kw, **self.last_only).logits[:, -1].float()
        if self.push is not None and sorted(self.push["seen"]) != sorted(self.push["vec"]):
            raise RuntimeError(f"the push reached the blocks {self.push['seen']}, not {sorted(self.push['vec'])}")
        if first:
            rows.take_states()
        for r, a, m in zip(runs, ids, marks):
            r.ids += a
            r.marks += m
        return x

    def _read(self, w):
        """what is new in the text of a run -> the logits after its last token"""
        q, r = w["q"], w["kept"]
        ids, marks = list(q.ids) + q.out, [bool(m) and bool(q.vec) for m in q.marks] + [bool(q.vec)] * len(q.out)
        if r.n and not (r.n < len(ids) and ids[: r.n] == r.ids and marks[: r.n] == r.marks):
            self._back(r, ids, marks)
        self.stat["again"] += r.dropped
        r.dropped = False
        while r.n < len(ids):
            s = max(1, min(PIECE, len(ids) - r.n, AREA // (r.n + PIECE)))
            x = self._feed(Rows([r], self.kinds, self.window), [q], [ids[r.n : r.n + s]], [marks[r.n : r.n + s]])
            self.stat["read"] += s
        if not q.out:  # the template may write the last message a little differently next time: then the run goes on from here
            r.last = (r.n, *({b: t.to("cpu", copy=True) for b, t in y.items()} for y in (r.conv, r.rec)))
        if not self.measured:
            self.measured = True
            self.fixed = sum(t.numel() * t.element_size() for t in (*r.conv.values(), *r.rec.values()))
            self.per_token = (r.bytes() - self.fixed) / max(1, next(iter(r.kv.values()))[0].shape[2]) if r.kv else 0
        return x

    def _back(self, r, ids, marks):
        """the new text does not start with all that was read: back to the end of the last text, or to the start"""
        n = r.last[0] if r.last else 0
        self.stat["changed"] += 1
        if not 0 < n < len(ids) or ids[:n] != r.ids[:n] or marks[:n] != r.marks[:n]:
            r.clear()
            return
        r.conv, r.rec = ({b: t.to(self.dev, copy=True) for b, t in y.items()} for y in r.last[1:])
        r.ids, r.marks = r.ids[:n], r.marks[:n]  # keys and values behind n are written over

    # ------------------------------------------------------------ memory
    def _need(self, n):
        return self.fixed * 2 + self.per_token * (n // PAGE + 1) * PAGE  # the states twice: they are copied when a run joins or leaves

    def _limits(self):
        if self.squeeze is not None:
            self.budget, self.shelf = self.squeeze
            return
        self.budget = self.shelf = math.inf
        if self.dev.type != "cuda":
            return
        gc.collect()
        torch.cuda.empty_cache()
        free, whole = torch.cuda.mem_get_info()
        self.budget = max(0.0, free - max((1.5 if memory.small(whole) else 2.0) * GB, 0.05 * whole))
        self.shelf = 0.4 * free_memory()

    def _place(self, works):
        """works: the runs that write or wait to, the oldest first -> those that may be on the card now. Makes room for them"""
        here, left = [], self.budget
        for w in works:
            need = self._need(len(w["q"].ids) + len(w["q"].out) + PAGE)
            if need <= left or not here:  # one run alone always gets its try
                here.append(w)
                left -= need
        mine = {id(w["kept"]) for w in here}
        idle = [r for r in self.kept.values() if r.n and not r.away and id(r) not in mine]
        writing = {id(w["kept"]) for w in works}
        for r in sorted(idle, key=lambda r: id(r) in writing):  # runs whose commands are at work may stay while there is room
            if id(r) not in writing and self._need(r.n) <= left:
                left -= self._need(r.n)
            else:
                self._leave_batch()
                self._park(r)
        return here

    def _park(self, r):
        if sum(x.bytes() for x in self.kept.values() if x.away) + r.bytes() > self.shelf:
            r.drop()
            return
        r.move("cpu")
        r.away = True
        self.stat["parked"] += 1

    def _short(self, works):
        """after an out-of-memory error: the states of the pass are half written, so its runs are read again, and fewer lie on the card from now on"""
        self.stat["short"] += 1
        self.lean += 1
        if self.lean > 8:
            raise NotEnoughMemory("the card is full again and again, even with one run on it")
        self.joined = None
        for w in works:
            w["kept"].drop()
        gc.collect()
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        if self.budget < math.inf:
            self.budget *= 0.9
        self.say(f"the card was full: {len(works)} runs are read again, and fewer go at once from now on")

    # ------------------------------------------------------------ whole runs
    def _leave_batch(self):
        if self.joined is not None:
            self.joined.part()
        self.joined = None

    def _more(self, works):
        """may one more run begin?"""
        if not works:
            return True  # one run always gets its try, however little room there is
        if self.budget < math.inf and not self.measured:
            return False  # the first one is measured
        if self.C["batch"] != "auto" or self.batch:
            return len(works) < (self.batch or self.C["batch"])
        if self.budget == math.inf:
            return len(works) < FEW
        longest = max([PAGE * 8, *(len(w["q"].ids) + len(w["q"].out) for w in works)])
        return len(works) < MOST and sum(self._need(len(w["q"].ids) + len(w["q"].out) + PAGE) for w in works) + self._need(longest) <= self.budget

    def _attention(self, name):
        """transformers warns each time about parts of a model that were taken out (engines/memory.py)"""
        from transformers.utils import logging

        level = logging.get_verbosity()
        logging.set_verbosity_error()
        try:
            self.model.set_attn_implementation(name)
        finally:
            logging.set_verbosity(level)
        if self.config._attn_implementation != name:
            raise RuntimeError(f"the model did not take over the attention {name}")

    @contextlib.contextmanager
    def _own_attention(self):
        """inside, the model uses attention() of this file; outside, its usual one"""
        from transformers import AttentionInterface

        AttentionInterface.register(NAME, attention)  # transformers makes no mask for an attention that has none registered: every run has its own keys
        before = self.config._attn_implementation
        try:
            self._attention(NAME)
            yield
        finally:
            self.push, self.joined, self.kept = None, None, {}
            self._attention(before)

    @torch.no_grad()
    def serve(self, work):
        """write the messages that work.next() asks for, until it has no more"""
        self.kept, self.age, self.joined, self.lean, works = {}, {}, None, 0, []
        self._limits()
        look = getattr(work, "_watch", lambda: None)
        with self._own_attention():
            while True:
                while self._more(works) and (q := work.next()) is not None:
                    q.out, q.ended = [], False
                    key = q.run["key"] if q.run else id(q)
                    r = self.kept.setdefault(key, Kept())
                    works.append(dict(q=q, key=key, kept=r, rng=torch.Generator().manual_seed(q.seed), age=self.age.setdefault(key, len(self.age))))
                    works.sort(key=lambda w: w["age"])  # when room gets short, the oldest runs go on
                if not works:
                    if work.over():
                        if self.watch is None:
                            self._told()
                        return
                    work.wait()
                    continue
                for w in self._turn(works):
                    works.remove(w)
                    work.done(w["q"])
                work.under = sum(len(w["q"].out) for w in works)  # words of messages that are not finished yet
                look()  # it saves and tells, also while long messages are written and no new one begins
                self._forget(work, works)

    def _told(self):
        s = self.stat
        more = f"; {s['again']} times a run was read again and {s['parked']} times one waited outside the card, for want of room" if s["again"] or s["parked"] else ""
        self.say(f"engine cached: at most {s['most']} runs at the same time, {s['read']} tokens read, {s['written']} written{more}")

    def room_for(self, n=8 * PAGE):
        """-> how many runs of n tokens lie on the card at the same time; None: not known (no card, or no run was measured yet)"""
        need = self._need(n)
        return min(MOST, max(1, int(self.budget // need))) if self.measured and need and self.budget < math.inf else None

    def _compare_itself(self):
        """stops the program if this engine is not right for the model. Any error counts: a model that is made in another way can fail anywhere"""
        how = "Take --engine transformers"
        try:
            with torch.no_grad():
                plain = self._plain()
                with self._own_attention():
                    self._agree(*plain)
        except torch.OutOfMemoryError as e:
            raise NotEnoughMemory(f"the model is loaded, but the card has no room for even a short text ({first_line(e)})") from e
        except NotAlike as e:
            raise ValueError(f"{e}. {how}") from e
        except Exception as e:
            raise ValueError(f"the engine cached cannot run this model ({type(e).__name__}: {first_line(e)}): its blocks work in a way that this engine does not know. {how}") from e

    def _plain(self):
        """a short text with a push, and the chances after it in one plain pass"""
        rng = np.random.default_rng(0)
        ids = rng.integers(10, min(self.config.vocab_size, len(self.tok)) - 10, 40).tolist()
        vec = {self.n_blocks // 2: rng.standard_normal(self.width).astype(np.float32) * 0.02}
        q = Request(ids, np.arange(40) % 7 > 2, vec, 0, 1)
        return q, self.chances(q, [39])[0]

    def _agree(self, q, plain):
        """this engine gives the same chances, in three pieces and beside another run. A model whose attention is made in its own way is found here"""
        one, two = Kept(), Kept()
        ids, marks = q.ids, [bool(m) for m in q.marks]
        for r in (one, two):
            for a, b in ((0, 1), (1, 25), (25, 38)):
                self._feed(Rows([r], self.kinds, self.window), [q], [ids[a:b]], [marks[a:b]])
        rows, reqs = Rows([one, two], self.kinds, self.window), [q, q]
        for a in (38, 39):
            x = self._feed(rows, reqs, [[ids[a]]] * 2, [[marks[a]]] * 2)
        far = max(np.mean([abs(p - float(y[t])) for t, p in best_words(plain, 20).items()]) for y in x.log_softmax(-1).cpu().numpy())
        self.push = None
        if not far < CLOSE:  # gpt-oss without its sinks: .25. Not a number is no agreement either
            raise NotAlike(f"the engine cached gives other chances than one plain pass of this model (off by {far:.2f}): its attention is made in a way that this engine does not know")
        self.say(f"engine cached: the same chances as one plain pass, off by {far:.3f} (mean of the 20 best words)")

    def _forget(self, work, works):
        """runs that are over give their memory back"""
        alive = getattr(work, "live", None)
        if alive is not None and time.monotonic() > getattr(self, "looked", 0) + 1:
            self.looked, busy = time.monotonic(), {w["key"] for w in works}
            for k in [k for k in self.kept if k not in alive and k not in busy]:
                del self.kept[k]

    def _turn(self, works):
        """one token for every run that fits on the card -> the runs whose message has ended"""
        now = []
        try:
            here = self._place(works)
            for w in here:
                r, q = w["kept"], w["q"]
                if r.away:
                    self._leave_batch()
                    r.move(self.dev)
                    r.away = False
                if r.n < len(q.ids) + len(q.out) - bool(q.out):  # more to read than the word that was drawn last
                    if self.joined is not None and r in self.joined.runs:
                        self._leave_batch()
                    now = [w]
                    if self._word([w], self._read(w)):
                        return [w]
            now = here
            runs = [w["kept"] for w in here]
            if self.joined is None or [id(r) for r in self.joined.runs] != [id(r) for r in runs]:
                self._leave_batch()
                self.joined, self.reqs = Rows(runs, self.kinds, self.window), [w["q"] for w in here]
            elif [id(q) for q in self.reqs] != [id(w["q"]) for w in here]:
                self.reqs = [w["q"] for w in here]
            on = [[bool(q.vec)] for q in self.reqs]
            x = self._feed(self.joined, self.reqs, [[q.out[-1]] for q in self.reqs], on)
            self.stat["steps"] += 1
            self.stat["most"] = max(self.stat["most"], len(here))
            over = self._word(here, x)
        except torch.OutOfMemoryError as e:
            if self.dev.type == "cuda":
                self.say(first_line(e)[:160])
            over = None
        if over is None:
            self._short(now or works)
            return []
        if over and not self._part():  # the words are drawn already: these messages are over, whatever happens to what was kept
            self._short(here)
        return over

    def _part(self):
        """end the batch -> False if the card had no room for it"""
        try:
            self._leave_batch()
            return True
        except torch.OutOfMemoryError:
            return False

    def choose(self, logits, reqs, rngs):
        """as in transformers_engine.py, with the same draws, but for all runs at once: one trip from the card for each step, not several for each run"""
        s, words = self.sampling, logits.shape[1]
        k = min(s["top_k"] or words, words)
        if s["temperature"] == 0 or s["repetition_penalty"] != 1 or k > 4096:
            return super().choose(logits, reqs, rngs)
        x = logits
        if s["presence_penalty"]:
            for q in reqs:
                if not q.out or getattr(q, "said", None) is None:
                    q.said = torch.zeros(words, dtype=torch.bool, device=x.device)
                    q.said[torch.tensor(q.out, dtype=torch.long, device=x.device)] = True
                else:
                    q.said[q.out[-1]] = True
            x = x - s["presence_penalty"] * torch.stack([q.said for q in reqs])
        x, at = (x / s["temperature"]).topk(k)  # from the best word down
        p = x.softmax(-1)
        keep = p.cumsum(-1) - p < s["top_p"]
        if s["min_p"]:
            keep &= p >= s["min_p"] * p[:, :1]
        p, last, at = (p * keep).cumsum(-1).cpu(), (keep.sum(-1) - 1).tolist(), at.cpu()
        out = []
        for i, rng in enumerate(rngs):
            u = torch.rand((), generator=rng, dtype=torch.float64).item() * p[i, -1].item()
            out.append(int(at[i, min(int((p[i] <= u).sum()), last[i])]))
        return out

    def _word(self, works, x):
        """draw the next word of each -> those whose message has ended"""
        over, dice = [], [w["rng"].get_state() for w in works]
        if self.watch is not None:
            for w, y in zip(works, x):
                self.watch(w["q"], y)
        try:
            words = self.choose(x, [w["q"] for w in works], [w["rng"] for w in works])
        except torch.OutOfMemoryError:  # they are drawn again later, with the same dice
            for w, d in zip(works, dice):
                w["rng"].set_state(d)
            raise
        for w, t in zip(works, words):
            q = w["q"]
            if t in self.stops:
                q.ended = True
            else:
                q.out.append(t)
                self.stat["written"] += 1
            if q.ended or len(q.out) >= q.most:
                q.pushed = sum(map(bool, q.marks)) + len(q.out) - (not q.ended) if q.vec else 0  # the last word of a cut message is not read
                over.append(w)
        self.lean = 0
        return over


class NotAlike(ValueError):
    """the engine and one plain pass of the model give other chances"""


def free_memory(root="/"):
    """bytes that programs can still take in the memory of the machine, and no more than its container may take. The files that Linux keeps in the
    memory (the weights that were just read) count as free, because they give way"""

    def numbers(path):
        """{name: number} of a file with a name and a number in each line"""
        with open(os.path.join(root, path), encoding="ascii") as f:
            return {x[0].rstrip(":"): int(x[1]) for x in (line.split() for line in f) if len(x) > 1 and x[1].isdigit()}

    def number(path):
        with open(os.path.join(root, path), encoding="ascii") as f:
            return int(f.read())

    try:
        free = numbers("proc/meminfo")["MemAvailable"] * 1024
    except (OSError, KeyError):
        return 4 * GB
    for d, most, now, files in (("sys/fs/cgroup", "memory.max", "memory.current", "inactive_file"), ("sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")):
        try:
            free = min(free, number(f"{d}/{most}") - number(f"{d}/{now}") + numbers(f"{d}/memory.stat").get(files, 0))
        except (OSError, ValueError):
            pass  # no such limit here
    return max(0, free)
