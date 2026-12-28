"""The model through Hugging Face transformers. It works for every causal language model; our own engine is checked against it.

This is the plain way (engine: transformers), and the ground on which cached_engine.py stands. A message is written in two steps: the whole text of
the run is read once, then one new token at a time. A forward hook on each pushed block adds
the vector to the block's output, at the marked tokens of the text and at every new token. Nothing is kept from one message to the next."""

import gc
import importlib.util
import inspect
import os

import numpy as np
import torch

from .. import quant
from . import memory
from .base import NotEnoughMemory, Request, find_blocks, first_line, hidden, hint, load_tokenizer, revision_of, sampling_of, text_config, turning, versions

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def device():
    if os.environ.get("GOALRULE_DEVICE"):  # cpu, for tests with tiny models
        return torch.device(os.environ["GOALRULE_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def best_words(x, n=50):
    return {int(t): float(x[t]) for t in np.argsort(-x)[:n]}


class TransformersEngine:
    name, tolerance = "transformers", 0.0  # tolerance: the same text read twice gives exactly the same chances

    def __init__(self, C, say=print, copy=None, model=None, tok=None, chat=None):
        """model, tok, chat: already made ones (tests)"""
        self.C, self.say = C, say
        self.copy = copy or quant.final(C)
        if tok is None:
            tok, chat = load_tokenizer(C)
        self.tok, self.chat = tok, chat
        self.model = model if model is not None else self._load()
        self.model.eval()
        self.config = text_config(self.model.config)
        self.blocks, self.where = find_blocks(self.model)
        self.n_blocks, self.width = len(self.blocks), self.config.hidden_size
        self.dev = next(self.blocks[0].parameters()).device  # the table of the words may lie elsewhere
        self.sampling = sampling_of(C, getattr(self.model, "generation_config", None))
        self.stops = self._stops()
        self.push = None  # what the hooks add in the current pass
        self.hooks = [b.register_forward_hook(self._hook(i)) for i, b in enumerate(self.blocks)]
        takes = inspect.signature(self.model.forward).parameters
        self.last_only = {"logits_to_keep": 1} if "logits_to_keep" in takes else {}
        self.positions = "position_ids" in takes
        self.longest = quant.longest(self.config.to_dict()) or 1 << 30
        self.batch = None
        # some models count the places of all tokens anew when a text gets longer than this. Then what was read before is worth nothing any more
        self.turning = turning(self.config)

    def _load(self):
        from transformers.quantizers.auto import AutoQuantizationConfig

        m, dev = self.C["model"], device()
        self.say(f"loading {m['id']} ({self.copy}) with transformers on {dev}")
        there = importlib.util.find_spec("accelerate") is not None
        more = {"device_map": {"": dev}} if there else {}  # with accelerate the weights go straight to the card
        more |= {"quantization_config": AutoQuantizationConfig.from_dict(dict(self.copy.hf))} if self.copy.hf else {}
        try:
            model = memory.auto_class(m["id"], m["revision"], bool(m["trust_remote_code"])).from_pretrained(
                m["id"], revision=m["revision"], dtype=DTYPES[m["dtype"]], trust_remote_code=bool(m["trust_remote_code"]), **more
            )
            if not there:
                model = model.to(dev)
            quant.confirm(model, self.copy, self.say)
            if wrong := memory.wrong_head(model, memory.names_in_file(m["id"], m["revision"])):
                raise quant.CannotLoad(f"{m['id']} was not loaded as it lies in its file: {wrong}")
            if gone := memory.only_text(model):
                self.say(f"the parts for pictures and sound are taken out ({gone / memory.GB:.1f} GB); our runs hold text only, and nothing else changes")
            if dev.type == "cuda" and self.copy.method is None and memory.small(torch.cuda.get_device_properties(0).total_memory) and (gone := memory.table_aside(model, dev)):
                self.say(f"small card: a table of the words lies in the memory of the machine ({gone / memory.GB:.1f} GB); no number changes")
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            return model
        except quant.CannotLoad:
            raise
        except torch.OutOfMemoryError as e:
            raise NotEnoughMemory(f"{m['id']} does not fit into the memory of this card{'' if self.copy.method else '. Try --quant bnb-4bit'}") from e
        except (OSError, ValueError, ImportError, RuntimeError) as e:
            raise ValueError(f"{m['id']} cannot be loaded: {first_line(e)}{hint(e)}") from e

    def _stops(self):
        more = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        more = [more] if isinstance(more, int) else list(more or [])
        return set(self.chat.stops) | set(more)

    def about(self):
        name = torch.cuda.get_device_name(0) if self.dev.type == "cuda" else self.dev.type
        return dict(engine=self.name, model=self.C["model"]["id"], revision=revision_of(self.C, self.model.config), **self.copy.meta(),
                    blocks=self.n_blocks, width=self.width, block_list=self.where, machine=name, versions=versions(), sampling=self.sampling)  # fmt: skip

    # ------------------------------------------------------------ the push
    def _hook(self, b):
        def add(module, args, out):
            p = self.push
            if p is None or b not in p["vec"]:
                return None
            h = hidden(out)
            d = p["vec"][b][:, None, :] * p["marks"][:, :, None]  # (runs, tokens, width), zero where nothing is pushed
            assert d.shape == h.shape, f"block {b}: the push has the shape {tuple(d.shape)}, the state {tuple(h.shape)}"
            p["seen"].append(b)
            h = (h.float() + d).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h

        return add

    def _set(self, reqs, marks):
        """marks: (runs, tokens) of this pass"""
        blocks = sorted({b for q in reqs for b in q.vec})
        if not blocks:
            self.push = None
            return
        if self.push is None or self.push["reqs"] is not reqs:
            zero = np.zeros(self.width, np.float32)
            vec = {b: torch.tensor(np.stack([q.vec.get(b, zero) for q in reqs]), dtype=torch.float32, device=self.dev) for b in blocks}
            self.push = dict(reqs=reqs, vec=vec, seen=[])
        self.push["marks"] = torch.as_tensor(marks, dtype=torch.float32, device=self.dev)

    def _pass(self, reqs, ids, marks, mask, cache, **more):
        """one pass through the model, with the push of each run"""
        self._set(reqs, marks)
        if self.push is not None:
            self.push["seen"] = []
        kw = dict(input_ids=ids, attention_mask=mask, use_cache=cache is not False, **more)
        if cache not in (None, False):
            kw["past_key_values"] = cache
        if self.positions:
            kw["position_ids"] = (mask.long().cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1] :]
        out = self.model(**kw)
        if self.push is not None and sorted(self.push["seen"]) != sorted(self.push["vec"]):
            raise RuntimeError(f"the push reached the blocks {self.push['seen']}, not {sorted(self.push['vec'])}")
        return out

    def _layout(self, reqs):
        """left-padded ids, marks and mask of a batch"""
        n = max(len(q.ids) for q in reqs)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else next(iter(self.stops))
        ids, marks, mask = np.full((len(reqs), n), pad), np.zeros((len(reqs), n), bool), np.zeros((len(reqs), n), np.int64)
        for i, q in enumerate(reqs):
            ids[i, n - len(q.ids) :], marks[i, n - len(q.ids) :], mask[i, n - len(q.ids) :] = q.ids, q.marks if q.vec else False, 1
        return (torch.as_tensor(x, device=self.dev) for x in (ids, marks, mask))

    # ------------------------------------------------------------ writing
    @torch.no_grad()
    def write(self, reqs, watch=None):
        """write one message for each request, all at the same time. watch(step, logits): sees the chances before each new token (checks)"""
        for q in reqs:
            if len(q.ids) + q.most > self.longest:
                raise ValueError(f"a text of {len(q.ids)} tokens and a message of {q.most} are longer than this model can read ({self.longest})")
        try:
            return self._write(reqs, watch)
        except torch.OutOfMemoryError as e:
            raise NotEnoughMemory(first_line(e)) from e
        finally:
            self.push = None

    def _write(self, reqs, watch):
        if self.turning and len(reqs) > 1:
            raise ValueError("this model writes one run at a time only")  # room() and check_batch() see to it
        ids, marks, mask = self._layout(reqs)
        rngs = [torch.Generator().manual_seed(q.seed) for q in reqs]
        for q in reqs:
            q.out, q.ended, q.pushed = [], False, int(np.sum(q.marks)) if q.vec else 0
        live = [True] * len(reqs)
        out = self._pass(reqs, ids, marks, mask, None, **self.last_only)
        for step in range(max(q.most for q in reqs)):
            logits = out.logits[:, -1].float()
            if watch is not None:
                watch(step, logits)
            new = self.choose(logits, reqs, rngs)
            for i, q in enumerate(reqs):
                if not live[i]:
                    continue
                if new[i] in self.stops:
                    q.ended, live[i] = True, False
                    continue
                q.out.append(new[i])
                live[i] = len(q.out) < q.most
            if not any(live):
                break
            new = torch.tensor([[t] for t in new], device=self.dev)
            on = np.array([[bool(q.vec) and a] for q, a in zip(reqs, live)])  # a new token is pushed when it is read
            for i, q in enumerate(reqs):
                q.pushed += int(on[i, 0])
            if self.turning and mask.shape[1] == self.turning:  # the first token beyond: the whole text is read once more, as one pass would read it
                q = reqs[0]
                self.push, out = None, None
                x = Request([*q.ids, *q.out], np.concatenate([q.marks, np.ones(len(q.out), bool)]), q.vec, 0, 1)
                ids, marks, mask = self._layout([x])
                out = self._pass([x], ids, marks, mask, None, **self.last_only)
                self.push = None
                continue
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            out = self._pass(reqs, new, on, mask, out.past_key_values)
        return reqs

    def choose(self, logits, reqs, rngs):
        """draw the next token of every run -> [token]. The repetition penalty counts the whole text, so also what stood there before this
        message, and the presence penalty only the tokens of this message"""
        s, out = self.sampling, []
        for i, q in enumerate(reqs):
            x = logits[i].clone()
            if s["repetition_penalty"] != 1:
                t = torch.tensor(sorted({*q.ids, *q.out}), device=x.device)
                x[t] = torch.where(x[t] > 0, x[t] / s["repetition_penalty"], x[t] * s["repetition_penalty"])
            if q.out and s["presence_penalty"]:
                x[torch.tensor(sorted(set(q.out)), device=x.device)] -= s["presence_penalty"]
            if s["temperature"] == 0:
                out.append(int(x.argmax()))
                continue
            x = x / s["temperature"]
            k = min(s["top_k"] or len(x), len(x))
            x, at = x.topk(k)  # from the best word down
            p = x.softmax(-1)
            keep = p.cumsum(-1) - p < s["top_p"]
            if s["min_p"]:
                keep &= p >= s["min_p"] * p[0]
            p = (p * keep).cumsum(-1)
            u = torch.rand((), generator=rngs[i], dtype=torch.float64).item() * p[-1].item()
            out.append(int(at[min(int((p <= u).sum()), int(keep.sum()) - 1)]))
        return out

    # ------------------------------------------------------------ reading
    @torch.no_grad()
    def states(self, ids, want, vec=None, marks=None):
        """the outputs of all blocks at some tokens of a text -> (blocks, tokens, width), and nothing else is kept"""
        got = {}

        def keep(b):
            return lambda m, a, o: got.__setitem__(b, hidden(o)[0, at].float().cpu())

        at = torch.as_tensor(want, device=self.dev)
        hs = [m.register_forward_hook(keep(b)) for b, m in enumerate(self.blocks)]
        try:
            q = Request(list(ids), np.zeros(len(ids), bool) if marks is None else marks, vec or {}, 0, 1)
            x, m, mask = self._layout([q])
            self._pass([q], x, m, mask, False, **self.last_only)
        finally:
            self.push = None
            for h in hs:
                h.remove()
        x = torch.stack([got[b] for b in range(self.n_blocks)]).numpy()
        if not np.isfinite(x).all():
            raise ValueError("the model gives numbers that are not finite. Try model.dtype: bfloat16 or float32")
        return x

    @torch.no_grad()
    def chances(self, q, at):
        """log-chances of the next word after the tokens at the places `at`, in one pass, with the push of the request -> (places, vocabulary)"""
        try:
            ids, marks, mask = self._layout([q])
            keep = {"logits_to_keep": torch.as_tensor(at, device=self.dev)} if self.last_only else {}
            x = self._pass([q], ids, marks, mask, False, **keep).logits[0]
            return (x if keep else x[at]).float().log_softmax(-1).cpu().numpy()
        finally:
            self.push = None

    # ------------------------------------------------------------ for the checks
    def rows(self, x, n):
        """the states of the n tokens of a text that was read alone -> (tokens, width)"""
        return x[0]

    def read_once(self, q):
        """read the text of a request once, with its push, for the hooks of the checks"""
        self.chances(q, [len(q.ids) - 1])

    def after(self, ids, marks, vec, places):
        """the chances of the best next words after the tokens at these places -> [{token: log-chance}]"""
        return [best_words(x) for x in self.chances(Request(list(ids), np.asarray(marks), vec, 0, 1), places)]

    def write_watched(self, q):
        """write a message, and the chances before each of its words -> [{token: log-chance}]"""
        seen = []
        self.write([q], watch=lambda step, x: seen.append(best_words(x[0].log_softmax(-1).cpu().numpy())))
        return seen

    # ------------------------------------------------------------ whole runs
    def room(self):
        """how many runs can write at the same time, from the memory that is free"""
        c = self.config
        if self.dev.type != "cuda" or self.turning:
            return 1
        heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
        size = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        tokens = 6000 + self.C["tokens_per_message"] // 2
        each = 2 * heads * size * self.n_blocks * 2 * tokens
        gc.collect()
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0]
        return max(1, min(32, int(0.7 * free / each)))

    def serve(self, work):
        """write the messages that work.next() asks for, until it has no more"""
        n = self.batch or (self.room() if self.C["batch"] == "auto" else self.C["batch"])
        while True:
            reqs = []
            while len(reqs) < n:
                q = work.next()
                if q is not None:
                    reqs.append(q)
                elif work.busy:  # commands are running; their runs can still join this batch
                    work.wait()
                else:
                    break
            if not reqs:
                if work.over():
                    return
                work.wait()
                continue
            todo = [reqs]
            while todo:
                part = todo.pop(0)
                try:
                    self.write(part)
                except NotEnoughMemory:
                    gc.collect()
                    if self.dev.type == "cuda":
                        torch.cuda.empty_cache()
                    if len(part) == 1:
                        raise
                    n = max(1, len(part) // 2)
                    self.say(f"the card is full: {n} runs at a time from now on")
                    todo[:0] = [part[:n], part[n:]]
                    continue
                for q in part:
                    work.done(q)

    def close(self):
        for h in self.hooks:
            h.remove()
        self.model = None
        gc.collect()
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
