"""The model through vLLM: many runs write at the same time, each with a push of its own. This is the engine of the published runs, with the same
two parts: Pushes finds, in every step, which row belongs to which run and adds that run's vector; VllmEngine hands messages in and takes them out.

- vLLM runs inside this process and step by step as plain Python (enforce_eager), so that forward hooks work.
- In every step each row (one token of one request) gets the vector of its run if the token is marked: in the prompt by the marks of the request,
  behind the prompt always. That also holds for tokens that vLLM reads a second time after it had thrown their states away.
- vLLM keeps what it has read. What it keeps holds the push, so every message has a cache of its own (cache_salt) and is read from the start.
- The rows are found through vLLM's own bookkeeping, which changes between versions. So the version is fixed, the places are compared with those
  that the model gets, and no run starts before the check against transformers has passed (checks.py)."""

import os
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np  # noqa: E402

from .. import quant  # noqa: E402
from .base import NotEnoughMemory, Request, find_blocks, first_line, hidden, hint, load_tokenizer, revision_of, sampling_of, text_config, versions  # noqa: E402

VERSION = quant.VLLM
WIDTH = 32  # requests at the same time
FILL = 0.85  # how much of the cache the runs may plan for
STEP = 8192  # tokens that are read in one step
BEST = 50  # words whose chances the checks look at


class Pushes:
    """which vector each row of a step gets. tables: {block: (lines, width)}, line 0 is zero; every request with a push has a line"""

    def __init__(self, blocks, width, dev, runner, most):
        import torch

        self.torch, self.runner, self.dev, self.width, self.most = torch, runner, dev, width, 2 * most + 16
        self.asks, self.alias, self.line, self.free, self.tables = {}, {}, {}, list(range(1, self.most + 1)), {}
        self.step, self.made, self.rows, self.batch, self.hooked = 0, -1, None, None, 0
        old = runner.prepare_inputs

        def prepare(*a, **k):
            self.batch = old(*a, **k)
            self.step += 1
            return self.batch

        runner.prepare_inputs = prepare
        for b, m in enumerate(blocks):
            m.register_forward_hook(self.hook(b))

    def join(self, name, q):
        """called between two steps"""
        self.asks[name] = q
        if q.vec:
            i = self.line[name] = self.free.pop(0)
            for b, v in q.vec.items():
                t = self.tables.setdefault(b, self.torch.zeros(self.most + 1, self.width, device=self.dev))
                t[i] = self.torch.as_tensor(np.asarray(v, np.float32), device=self.dev)

    def leave(self, name):
        if name in self.line:
            i = self.line.pop(name)
            for t in self.tables.values():
                t[i].zero_()
            self.free.append(i)
        self.asks.pop(name, None)
        self.alias = {k: v for k, v in self.alias.items() if v != name}

    def find(self, n_rows):
        """the rows of this step -> the line of the table for each"""
        x = self.batch
        n = x.num_reqs
        q, total = x.query_start_loc_np[: n + 1].astype(np.int64), int(x.num_tokens)
        if int(q[n]) != total or n_rows != int(x.num_tokens_after_padding):
            raise RuntimeError(f"the rows do not fit the step: {int(q[n])}, {total}, {x.num_tokens_after_padding}, {n_rows}")
        out, at = np.zeros(n_rows, np.int64), np.zeros(total, np.int64)
        for i, (name, start) in enumerate(zip(x.req_ids, x.num_computed_tokens_np[:n].astype(np.int64))):
            known = self.alias.get(name, name)
            known = known if known in self.asks else name.rsplit("-", 1)[0]  # vLLM may add a suffix of its own
            k, start = int(q[i + 1] - q[i]), int(start)
            at[q[i] : q[i + 1]] = np.arange(start, start + k)
            a = self.asks.get(known)
            if a is None:  # a message that is over; one more of its tokens was on its way
                continue
            marks = np.ones(k, bool)
            inside = max(0, min(k, len(a.ids) - start))
            marks[:inside] = a.marks[start : start + inside]
            line = self.line.get(known, 0)
            if a.vec and not line:
                raise RuntimeError(f"{name}: a run with a push has no line in the tables")
            if line:
                out[q[i] : q[i + 1]] = np.where(marks, line, 0)
                a.pushed += int(marks.sum())
        p = x.positions if x.positions.dim() == 1 else x.positions[0]
        if self.step % 20 == 1 and not np.array_equal(p[:total].cpu().numpy().astype(np.int64), at):
            raise RuntimeError("the places of the step are not those of the model")
        return self.torch.from_numpy(out).to(self.dev, non_blocking=True) if out.any() else None

    def hook(self, b):
        def add(module, args, out):
            self.hooked += b == 0
            h = hidden(out)
            if self.batch is None or not self.asks:
                return None
            if self.made != self.step:
                self.rows, self.made = self.find(h.shape[0]), self.step
            t = self.tables.get(b)
            if t is None or self.rows is None:
                return None
            h = (h.float() + t[self.rows]).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h

        return add


def _search(obj, wanted, depth=9, seen=None):
    """the first object under obj for which wanted(object) gives something"""
    seen = seen if seen is not None else set()
    if depth < 0 or id(obj) in seen or isinstance(obj, (int, float, str, bool, bytes, type(None), dict, list, tuple)):
        return None
    seen.add(id(obj))
    got = wanted(obj)
    if got is not None:
        return got
    if hasattr(obj, "named_modules"):
        return None
    for k in dir(obj):
        if k.startswith("__"):
            continue
        try:
            v = getattr(obj, k)
        except Exception:
            continue
        if callable(v) and not hasattr(v, "named_modules") and not hasattr(v, "prepare_inputs"):
            continue
        got = _search(v, wanted, depth - 1, seen)
        if got is not None:
            return got
    return None


class VllmEngine:
    name, tolerance = "vllm", 0.05  # tolerance: how far the chances of the same text may differ between two readings

    def __init__(self, C, say=print, copy=None, width=WIDTH):
        self.C, self.say = C, say
        self.copy = copy or quant.final(C)
        try:
            import torch
            import vllm
        except ImportError as e:
            raise ValueError("engine: vllm needs the package vllm (requirements-vllm.txt). engine: transformers works without it") from e
        if vllm.__version__ != VERSION:
            raise ValueError(f"the push is written for vLLM {VERSION}, and {vllm.__version__} is installed. Install that version, or use engine: transformers")
        if not torch.cuda.is_available():
            raise ValueError("engine: vllm needs an NVIDIA card; use engine: transformers")
        self.torch, m = torch, C["model"]
        self.tok, self.chat = load_tokenizer(C)
        self.width_ = width if C["batch"] == "auto" else min(width, C["batch"])
        total = C["tokens_per_run"]
        self.longest = quant.longest(self.copy.config) or 1 << 30
        card = torch.cuda.get_device_properties(0).total_memory / 1e9
        share = 0.92 if card > 30 else 0.96  # an L4 has no room for one full run at .92
        say(f"loading {m['id']} ({self.copy}) with vLLM on {torch.cuda.get_device_name(0)}")
        more = dict(self.copy.vllm or {})
        if any(k in self.copy.config for k in ("vision_config", "audio_config")):
            more.setdefault("limit_mm_per_prompt", {"image": 0, "video": 0})  # no memory for pictures
        try:
            self.llm = vllm.LLM(
                model=m["id"], revision=m["revision"], tokenizer_revision=m["revision"], dtype=m["dtype"], trust_remote_code=bool(m["trust_remote_code"]),
                max_model_len=min(total + 64, self.longest), gpu_memory_utilization=share, enforce_eager=True, enable_prefix_caching=True, enable_chunked_prefill=True,
                max_num_batched_tokens=STEP, max_num_seqs=self.width_, max_logprobs=60, seed=2026, **more,
            )  # fmt: skip
        except (torch.OutOfMemoryError, ValueError, RuntimeError) as e:
            t = str(e).lower()
            if "max_model_len" in t and ("derived" in t or "greater than" in t):
                raise ValueError(f"vLLM says that {m['id']} reads fewer than {total} tokens: {first_line(e)}. Lower --tokens-per-run") from e
            if "memory" in t or "cache" in t or "max_model_len" in t or "max seq len" in t:
                raise NotEnoughMemory(f"{m['id']} and one run of {total} tokens do not fit on this card ({card:.0f} GB): {first_line(e)}. Lower tokens_per_run") from e
            raise ValueError(f"vLLM cannot load {m['id']}: {first_line(e)}{hint(e)}. engine: transformers works for more models") from e
        self.eng = self.llm.llm_engine
        runner = _search(self.eng, lambda o: o if hasattr(o, "prepare_inputs") and hasattr(o, "model") else None)
        if runner is None:
            raise ValueError("the runner of vLLM was not found; use engine: transformers")
        self.config = text_config(getattr(runner.model, "config", None) or self.eng.vllm_config.model_config.hf_config)
        self.blocks, self.where = find_blocks(runner.model, self.config)
        self.n_blocks, self.width = len(self.blocks), self.config.hidden_size
        self.push = Pushes(self.blocks, self.width, next(self.blocks[0].parameters()).device, runner, self.width_)
        cache = self.eng.vllm_config.cache_config
        if not (self.eng.vllm_config.model_config.enforce_eager and cache.enable_prefix_caching):
            raise RuntimeError("vLLM did not take the settings that the push needs")
        self.tokens = int(getattr(cache, "kv_cache_size_tokens", None) or cache.num_gpu_blocks * cache.block_size)
        self.sampling = sampling_of(C, self._generation_config())
        self.stops = set(self.chat.stops) | self._more_stops()
        self.k, self.live, self.stat = 0, {}, dict(read=0, written=0, steps=0, widest=0, seconds=0.0)
        say(f"room for {self.tokens} tokens, {self.width_} runs at the same time")

    def _generation_config(self):
        from transformers import GenerationConfig

        try:
            return GenerationConfig.from_pretrained(self.C["model"]["id"], revision=self.C["model"]["revision"])
        except OSError:
            return None

    def _more_stops(self):
        e = getattr(self._generation_config(), "eos_token_id", None)
        return {e} if isinstance(e, int) else set(e or [])

    def about(self):
        return dict(engine=self.name, model=self.C["model"]["id"], revision=revision_of(self.C, self.config), **self.copy.meta(), blocks=self.n_blocks,
                    width=self.width, block_list=self.where, machine=self.torch.cuda.get_device_name(0), versions=versions(), sampling=self.sampling)  # fmt: skip

    def params(self, most, seed, **more):
        import vllm

        s = self.sampling
        return vllm.SamplingParams(temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"] or -1, min_p=s["min_p"], presence_penalty=s["presence_penalty"],
                                   repetition_penalty=s["repetition_penalty"], seed=seed, max_tokens=most, stop_token_ids=sorted(self.stops), detokenize=False, **more)  # fmt: skip

    # ------------------------------------------------------------ messages
    def size(self, q):
        """room that a message will need: the text, and what it may still write"""
        return min(self.C["tokens_per_run"], int(max(len(q.ids) + 2048, 4096) * 1.25) + 2048)

    def fits(self, q):
        here = [x for x, _ in self.live.values()]
        return len(here) < self.width_ and (not here or sum(map(self.size, [*here, q])) <= FILL * self.tokens)

    def add(self, q, **more):
        if len(q.ids) + q.most > self.C["tokens_per_run"]:
            raise ValueError(f"a text of {len(q.ids)} tokens and a message of {q.most} are longer than tokens_per_run ({self.C['tokens_per_run']})")
        self.k += 1
        name = f"m{self.k}"
        q.out, q.ended, q.pushed = [], False, 0
        self.push.join(name, q)
        prompt = dict(prompt_token_ids=list(map(int, q.ids)), cache_salt=f"{name}_{time.monotonic_ns()}")
        got = self.eng.add_request(name, prompt, self.params(q.most, q.seed, **more))
        if isinstance(got, str) and got != name:
            self.push.alias[got] = name
        self.live[name] = [q, 0]
        self.stat["read"] += len(q.ids)
        self.stat["widest"] = max(self.stat["widest"], len(self.live))

    def turn(self):
        """one step -> [(request, vLLM's last output for it)] of the messages that are over"""
        t, over = time.monotonic(), []
        for o in self.eng.step():
            if o.request_id not in self.live:
                continue
            q, seen = self.live[o.request_id]
            p = o.outputs[0]
            ids = list(p.token_ids)
            self.live[o.request_id][1] = len(ids)
            self.stat["written"] += len(ids) - seen
            for x in ids[seen:]:
                if x in self.stops:
                    q.ended = True
                    break
                q.out.append(x)
                if len(q.out) >= q.most:
                    break
            if o.finished and p.finish_reason == "stop":
                q.ended = True
            elif o.finished and p.finish_reason not in ("length", None):
                raise RuntimeError(f"vLLM ended a message by itself: {p.finish_reason}, {len(q.out)} of {q.most} tokens")
            if q.ended or o.finished or len(q.out) >= q.most:
                if not o.finished:
                    self.eng.abort_request([o.request_id])
                del self.live[o.request_id]
                self.push.leave(o.request_id)
                over.append((q, p))
        self.stat["steps"] += 1
        self.stat["seconds"] += time.monotonic() - t
        return over

    def _finished(self, q):
        """every token that had to be pushed was pushed"""
        want = int(np.sum(q.marks)) + len(q.out) - 1 if q.vec else 0
        if q.pushed < want:
            raise RuntimeError(f"{q.run['key'] if q.run else 'a message'}: {q.pushed} tokens were pushed, {want} should be")

    def write(self, reqs, **more):
        """write one message for each request"""
        todo, last = list(reqs), {}
        while todo or self.live:
            while todo and self.fits(todo[0]):
                self.add(todo.pop(0), **more)
            for q, p in self.turn():
                self._finished(q)
                last[id(q)] = p
        self.last = [last[id(q)] for q in reqs]
        return reqs

    def serve(self, work):
        """write the messages that work.next() asks for, until it has no more. A new message starts as soon as another one is over"""
        waiting = None
        while True:
            while waiting is not None or (waiting := work.next()) is not None:
                if not self.fits(waiting):
                    break
                self.add(waiting)
                waiting = None
            if not self.live:
                if work.over():
                    return
                work.wait()
                continue
            for q, _ in self.turn():
                self._finished(q)
                work.done(q)

    def best(self, qs):
        """the chances of the BEST next words after the text of each request -> [{token: log-chance}]"""
        for q in qs:
            q.most = 1
        self.write(qs, logprobs=BEST)
        return [{t: x.logprob for t, x in p.logprobs[0].items()} for p in self.last]

    # ------------------------------------------------------------ for the checks, and for reading directions
    def rows(self, x, n):
        """the states of the n tokens of a text that was read alone -> (tokens, width); vLLM may add empty rows at the end"""
        if x.shape[0] < n or self.push.batch.num_reqs != 1:
            raise RuntimeError(f"a text of {n} tokens was not read alone and in one step: {x.shape[0]} rows of {self.push.batch.num_reqs} requests")
        return x[:n]

    def read_once(self, q):
        if len(q.ids) > STEP:
            raise ValueError(f"a text of {len(q.ids)} tokens is not read in one step ({STEP})")
        self.write([Request(list(q.ids), np.asarray(q.marks), q.vec, 0, 1)])

    def after(self, ids, marks, vec, places):
        return self.best([Request(list(ids)[: p + 1], np.asarray(marks)[: p + 1], vec, 5, 1) for p in places])

    def write_watched(self, q):
        self.write([q], logprobs=BEST)
        return [{t: x.logprob for t, x in p.items()} for p in self.last[0].logprobs]

    def states(self, ids, want, vec=None, marks=None):
        """the outputs of all blocks at some tokens of a text -> (blocks, tokens, width)"""
        got, n, torch = {}, len(ids), self.torch
        at = torch.as_tensor(np.asarray(want), device=self.push.dev)

        def keep(b):
            def f(m, a, o):
                if b in got:  # the step of the first new word
                    return
                x = hidden(o)
                if isinstance(o, tuple) and len(o) > 1 and isinstance(o[1], torch.Tensor) and o[1].shape == x.shape:
                    x = x.float() + o[1].float()  # many blocks of vLLM hand on the state in two parts, to be added up
                got[b] = self.rows(x, n)[at].float().cpu()

            return f

        hs = [m.register_forward_hook(keep(b)) for b, m in enumerate(self.blocks)]
        try:
            self.read_once(Request(list(ids), np.zeros(n, bool) if marks is None else marks, vec or {}, 0, 1))
        finally:
            for h in hs:
                h.remove()
        x = torch.stack([got[b] for b in range(self.n_blocks)]).numpy()
        if not np.isfinite(x).all():
            raise ValueError("the model gives numbers that are not finite. Try model.dtype: bfloat16")
        return x

    def close(self):
        sys.stdout.flush()
