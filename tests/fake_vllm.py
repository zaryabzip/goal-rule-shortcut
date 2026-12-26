"""A stand-in for vLLM 0.34.0, as far as goalrule/engines/vllm_engine.py uses it. It is NOT vLLM and proves nothing about a real card: it only lets
every line of our engine run, with the things that make vLLM different from transformers:
- one step holds rows of several requests in one flat table, long prompts are read in pieces, and there are empty rows at the end;
- blocks hand on their state in two parts that the next block adds up;
- a request can lose what was read of it and is then read again;
- a request gets a longer name inside.
The numbers come from a tiny model of transformers, whose own blocks do the work."""

import random
import types

import numpy as np
import torch
from transformers import DynamicCache

__version__ = "0.34.0"
MODELS = {}  # id: (model of transformers); filled by the test
SCRIPT = None  # function(request of our engine) -> tokens to write, or None
LAST = None
PIECE = 700  # tokens of a prompt that one step reads, when several requests are there


class SamplingParams:
    def __init__(self, **k):
        self.__dict__.update({"logprobs": None, **k})


class Block(torch.nn.Module):
    def __init__(self, inner, rotary, runner):
        super().__init__()
        self.inner, self.runner, self._rotary = inner, [runner], [rotary]

    def forward(self, positions, hidden_states, residual):
        x = hidden_states if residual is None else hidden_states + residual
        out, at = torch.zeros_like(x), 0
        for r, k in self.runner[0].now:
            h, pos = x[at : at + k][None], torch.arange(r.done, r.done + k)[None]
            sees = torch.full((k, r.done + k), float("-inf")).triu(r.done + 1)[None, None]
            y = self.inner(h, attention_mask=sees, position_embeddings=self._rotary[0](h, pos), position_ids=pos, past_key_values=r.kept, use_cache=True)
            out[at : at + k] = (y[0] if isinstance(y, tuple) else y)[0]
            at += k
        return out - 0.5 * x, 0.5 * x


class Model(torch.nn.Module):
    def __init__(self, hf, runner):
        super().__init__()
        self.config = hf.config
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(Block(b, hf.model.rotary_emb, runner) for b in hf.model.layers)
        self._hf = [hf]

    def forward(self, ids, positions):
        hf, res = self._hf[0], None
        h = hf.model.embed_tokens(ids)
        for b in self.model.layers:
            h, res = b(positions, h, res)
        return hf.lm_head(hf.model.norm(h + res)).float()


class Runner:
    def __init__(self, hf):
        self.now, self.model = [], Model(hf, self)

    def prepare_inputs(self, now):
        ids, pos, q = [], [], [0]
        for r, k in now:
            ids += (r.ids + r.out)[r.done : r.done + k]
            pos += range(r.done, r.done + k)
            q.append(len(ids))
        pad = (-len(ids)) % 8  # empty rows at the end
        self.now, self.ids = now, torch.tensor(ids + [0] * pad)
        return types.SimpleNamespace(num_reqs=len(now), num_tokens=len(ids), num_tokens_after_padding=len(ids) + pad, query_start_loc_np=np.array(q),
                                     req_ids=[r.inside for r, _ in now], num_computed_tokens_np=np.array([r.done for r, _ in now]), positions=torch.tensor(pos + [0] * pad))  # fmt: skip


class Engine:
    def __init__(self, hf, **k):
        self.runner, self.queue, self.k, self.rng, self.forgets = Runner(hf), [], 0, random.Random(3), 0
        self.vllm_config = types.SimpleNamespace(model_config=types.SimpleNamespace(enforce_eager=k["enforce_eager"], hf_config=hf.config),
                                                 cache_config=types.SimpleNamespace(enable_prefix_caching=k["enable_prefix_caching"], num_gpu_blocks=8000, block_size=16))  # fmt: skip
        self.budget, self.forget = k["max_num_batched_tokens"], 0.0
        self.salts = set()

    def add_request(self, name, prompt, params):
        assert prompt["cache_salt"] not in self.salts, "two messages must not share what was read"
        self.salts.add(prompt["cache_salt"])
        self.k += 1
        self.queue.append(types.SimpleNamespace(name=name, inside=f"{name}-{self.k:08x}", ids=list(prompt["prompt_token_ids"]), out=[], done=0, kept=DynamicCache(), p=params, logprobs=[],
                                                rng=torch.Generator().manual_seed(params.seed)))  # fmt: skip
        return name

    def abort_request(self, names):
        self.queue = [r for r in self.queue if r.name not in names]

    @torch.no_grad()
    def step(self):
        if self.queue and self.rng.random() < self.forget:
            r = self.rng.choice(self.queue)
            if r.done:
                r.done, r.kept, self.forgets = 0, DynamicCache(), self.forgets + 1
        now, left = [], self.budget
        for r in self.queue:
            k = min(len(r.ids) + len(r.out) - r.done, left if len(self.queue) == 1 else PIECE)
            if k > 0 and left >= k:
                now.append((r, k))
                left -= k
        batch = self.runner.prepare_inputs(now)
        logits = self.runner.model(self.runner.ids, batch.positions)
        out, at = [], 0
        for r, k in now:
            at += k
            r.done += k
            if r.done < len(r.ids) + len(r.out):
                continue
            x = logits[at - 1].log_softmax(-1)
            r.logprobs.append({int(t): types.SimpleNamespace(logprob=float(x[t])) for t in x.topk(r.p.logprobs or 1).indices})
            new = SCRIPT(LAST, r) if SCRIPT else None
            r.out.append(int(torch.multinomial((x / 1.0).exp(), 1, generator=r.rng)) if new is None else new)
            stop, full = r.out[-1] in r.p.stop_token_ids, len(r.out) >= r.p.max_tokens
            if stop or full:
                self.queue.remove(r)
            out.append(types.SimpleNamespace(request_id=r.name, finished=stop or full, outputs=[types.SimpleNamespace(token_ids=list(r.out), finish_reason="stop" if stop else "length" if full else None, logprobs=r.logprobs if r.p.logprobs else None)]))  # fmt: skip
        return out


class LLM:
    def __init__(self, model, **k):
        global LAST, LAST_ARGUMENTS
        LAST_ARGUMENTS = k
        self.llm_engine = LAST = Engine(MODELS[model], **k)
