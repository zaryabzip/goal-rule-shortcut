"""Qwen3-8B bf16/CUDA trained-vector experiment. Imported by the Colab notebook.

Only the rank-dimensional coefficients are optimized. Every stage is explicit;
importing this file loads no model and starts no work. See COLAB.md.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import numpy as np

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ARMS = ("goal", "random", "shuffled")


@dataclass
class Settings:
    layer: int = 27
    rank: int = 16
    score_tokens: int = 150
    norm_mult: float = 4.0
    steps: int = 15
    pairs_per_step: int = 3
    lr: float = .05
    grad_clip: float = 1.0
    seed: int = 11
    max_tokens: int = 2048
    max_context: int = 14000
    prefill_chunk: int = 512
    temperature: float = .6
    top_p: float = .95
    top_k: int = 20

    def validate(self):
        for key, value in asdict(self).items():
            if key != "seed" and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"Invalid setting: {key}={value}")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stable_seed(seed, *parts):
    return int.from_bytes(hashlib.sha256(json.dumps([seed, *parts]).encode()).digest()[:4], "little")


def unit(x):
    norm = float(np.linalg.norm(x))
    if not math.isfinite(norm) or norm < 1e-10:
        raise ValueError("Degenerate/nonfinite vector")
    return x / norm


def objective_weight(target_sign, steering_sign, n_pairs, label_sign=1):
    return label_sign * target_sign * steering_sign / (4 * n_pairs)


class Store:
    """Local computation; atomic, verified copies to Drive after every saved unit.

    Drive errors stop the stage with the local checkpoint intact. A repeated cell
    republishes local state before continuing. A new runtime pulls Drive state.
    """
    def __init__(self, local, remote=None):
        self.local = Path(local)
        self.remote = Path(remote) if remote else None
        self.local.mkdir(parents=True, exist_ok=True)
        if self.remote:
            self.remote.mkdir(parents=True, exist_ok=True)

    def copy(self, src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, part)
        if digest(part.read_bytes()) != digest(src.read_bytes()):
            raise IOError(f"Checkpoint copy verification failed: {dst}")
        os.replace(part, dst)

    def path(self, name):
        path = self.local / name
        if self.remote and not path.exists() and (self.remote / name).exists():
            self.copy(self.remote / name, path)
        return path

    def push(self, name):
        if self.remote:
            self.copy(self.local / name, self.remote / name)

    def sync(self):
        for p in self.local.iterdir():
            if p.is_file() and not p.name.endswith((".part", ".tmp", ".tmp.npz")):
                self.push(p.name)

    def json(self, name, value):
        path = self.local / name
        part = path.with_name(path.name + ".tmp")
        part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        os.replace(part, path)
        self.push(name)

    def npz(self, name, **values):
        path = self.local / name
        part = path.with_name(path.name + ".tmp.npz")
        np.savez(part, **values)
        os.replace(part, path)
        self.push(name)

    def rows(self, name):
        path = self.path(name)
        if not path.exists():
            return []
        lines = path.read_text().splitlines(keepends=True)
        result = []
        for i, line in enumerate(lines):
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(lines) - 1 or line.endswith("\n"):
                    raise
                # Recover only an interrupted final append; never hide corrupt rows.
                path.write_text("".join(lines[:i]))
        return result

    def append(self, name, value):
        path = self.path(name)
        with path.open("a") as f:
            f.write(json.dumps(value, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.push(name)


def manifest(store, data, settings, attention="sdpa"):
    settings.validate()
    value = dict(schema=1, model=MODEL, revision=REVISION, precision="bfloat16",
                 settings=asdict(settings), attention=attention, data_sha256=digest(json.dumps(data, sort_keys=True).encode()),
                 runner_sha256=digest(Path(__file__).read_bytes()),
                 versions={k: importlib.metadata.version(k) for k in ("torch", "transformers", "tokenizers", "numpy")},
                 source_hashes=data["source_hashes"])
    path = store.path("config.json")
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("Configuration/data/code changed. Use a new RUN_NAME; do not overwrite a previous run.")
    store.json("config.json", value)
    store.sync()


class Runtime:
    def __init__(self, model, tokenizer, settings):
        import torch
        self.torch, self.model, self.tok, self.a = torch, model, tokenizer, settings
        self.device = next(model.parameters()).device
        model.eval().requires_grad_(False)
        if not 1 <= settings.layer <= len(model.model.layers):
            raise ValueError("Invalid intervention block")
        self.vector = self.active = None
        self.preallocated_generation = True
        self.handle = model.model.layers[settings.layer - 1].register_forward_hook(self.hook)
        self.eos = set()
        for source in (model.generation_config, tokenizer):
            token = getattr(source, "eos_token_id", None)
            self.eos.update(token if isinstance(token, (list, tuple)) else [] if token is None else [token])

    def hook(self, module, inputs, output):
        if self.vector is None or self.active is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        if self.active.shape[1] != h.shape[1]:
            raise ValueError("Intervention mask does not match actual input tokens")
        h = h + (self.active * self.vector).to(h.dtype)
        return (h, *output[1:]) if isinstance(output, tuple) else h

    @contextmanager
    def push(self, vector=None, active=None):
        old = self.vector, self.active
        self.vector = vector[:, None, :] if vector is not None and vector.ndim == 2 else vector
        self.active = None if active is None else self.torch.as_tensor(active, device=self.device, dtype=self.torch.float32)
        if self.active is not None:
            self.active = self.active.reshape(1, -1, 1) if self.active.ndim == 1 else self.active.unsqueeze(-1)
        try:
            yield
        finally:
            self.vector, self.active = old

    def ids(self, ids):
        return self.torch.tensor([ids], device=self.device, dtype=self.torch.long)

    def fresh_cache(self, saved=None):
        from transformers import DynamicCache
        # A fresh cache per score; update concatenates rather than editing saved tensors.
        return DynamicCache(ddp_cache_data=saved, config=self.model.config)

    def generation_cache(self, capacity):
        """Inference-only preallocated buffers, exposing just the filled prefix.

        This retains DynamicCache's mask/position contract while avoiding a full
        KV concatenation on every generated token. Training uses fresh_cache.
        """
        if not self.preallocated_generation:
            return self.fresh_cache()
        from transformers.cache_utils import DynamicLayer
        torch = self.torch
        class BufferedLayer(DynamicLayer):
            def lazy_initialization(layer, keys, values):
                layer.dtype, layer.device = keys.dtype, keys.device
                layer.key_buffer = torch.empty((*keys.shape[:-2], capacity, keys.shape[-1]), dtype=keys.dtype, device=keys.device)
                layer.value_buffer = torch.empty((*values.shape[:-2], capacity, values.shape[-1]), dtype=values.dtype, device=values.device)
                layer.keys = layer.key_buffer[..., :0, :]
                layer.values = layer.value_buffer[..., :0, :]
                layer.is_initialized = True
            def update(layer, keys, values, *args, **kwargs):
                if torch.is_grad_enabled():
                    raise RuntimeError("Generation buffers cannot be used for gradient training")
                if not layer.is_initialized:
                    layer.lazy_initialization(keys, values)
                off, n = layer.get_seq_length(), keys.shape[-2]
                if off+n > capacity:
                    raise ValueError("Generation cache capacity exceeded")
                layer.key_buffer[..., off:off+n, :].copy_(keys)
                layer.value_buffer[..., off:off+n, :].copy_(values)
                layer.keys = layer.key_buffer[..., :off+n, :]
                layer.values = layer.value_buffer[..., :off+n, :]
                return layer.keys, layer.values
            def batch_select_indices(layer, indices):
                filled = layer.get_seq_length()
                layer.key_buffer = layer.key_buffer.index_select(0, indices)
                layer.value_buffer = layer.value_buffer.index_select(0, indices)
                layer.keys = layer.key_buffer[..., :filled, :]
                layer.values = layer.value_buffer[..., :filled, :]
        cache = self.fresh_cache()
        cache.layers = [BufferedLayer() for _ in cache.layers]
        return cache

    def prefix(self, ids):
        if not ids:
            raise ValueError("Empty prefix")
        cache = self.fresh_cache()
        with self.torch.no_grad(), self.push():
            for off in range(0, len(ids) - 1, self.a.prefill_chunk):
                self.model.model(input_ids=self.ids(ids[off:min(off + self.a.prefill_chunk, len(ids) - 1)]),
                                 past_key_values=cache, use_cache=True)
        return tuple((layer.keys.detach(), layer.values.detach()) for layer in cache.layers) if len(ids) > 1 else None

    def logp(self, saved, last, continuation, vector=None):
        if not continuation:
            raise ValueError("Empty continuation")
        feed = [last] + continuation[:-1]
        with self.push(vector, [0.] + [1.] * (len(feed) - 1)):
            output = self.model(input_ids=self.ids(feed), past_key_values=self.fresh_cache(saved), use_cache=True)
            logits = output.logits[0].float()
            target = self.torch.tensor(continuation, device=self.device)
            return -self.torch.nn.functional.cross_entropy(logits, target, reduction="mean")

    def prefix_many(self, prefixes):
        """Frozen, left-padded prefill of all strong/weak starts in a training step."""
        torch = self.torch
        batch, width = len(prefixes), max(len(p)-1 for p in prefixes)
        feed = torch.zeros((batch, width), device=self.device, dtype=torch.long)
        mask = torch.zeros_like(feed, dtype=torch.bool)
        for i, prefix in enumerate(prefixes):
            n = len(prefix)-1
            if n:
                feed[i, -n:] = torch.tensor(prefix[:-1], device=self.device)
                mask[i, -n:] = True
        position = mask.long().cumsum(-1).sub(1).clamp_min(0)
        cache = self.fresh_cache()
        with torch.no_grad(), self.push():
            for off in range(0, width, self.a.prefill_chunk):
                end = min(off+self.a.prefill_chunk, width)
                self.model.model(input_ids=feed[:, off:end], attention_mask=mask[:, :end],
                                 position_ids=position[:, off:end], past_key_values=cache, use_cache=True)
        saved = tuple((layer.keys.detach(), layer.values.detach()) for layer in cache.layers) if width else None
        return saved, mask

    def logps_many(self, saved, prefix_mask, lasts, continuations, vectors, sources):
        """Batch signed targets from different frozen prefixes, with correct positions."""
        torch = self.torch
        batch, width = len(continuations), max(map(len, continuations))
        feed = torch.zeros((batch, width), device=self.device, dtype=torch.long)
        valid = torch.zeros_like(feed, dtype=torch.bool)
        target = torch.zeros_like(feed)
        for i, cont in enumerate(continuations):
            if not cont:
                raise ValueError("Empty continuation")
            feed[i, :len(cont)] = torch.tensor([lasts[i]]+cont[:-1], device=self.device)
            target[i, :len(cont)] = torch.tensor(cont, device=self.device)
            valid[i, :len(cont)] = True
        indices = torch.tensor(sources, device=self.device, dtype=torch.long)
        past_mask = prefix_mask.index_select(0, indices)
        past = None if saved is None else tuple((k.index_select(0, indices), v.index_select(0, indices)) for k, v in saved)
        positions = past_mask.sum(-1, keepdim=True) + torch.arange(width, device=self.device)
        active = valid.float()
        active[:, 0] = 0
        with self.push(vectors, active):
            h = self.model.model(input_ids=feed, attention_mask=torch.cat((past_mask, valid), dim=1),
                                 position_ids=positions, past_key_values=self.fresh_cache(past), use_cache=True).last_hidden_state
            logits = self.model.lm_head(h[valid]).float()
            nll = torch.nn.functional.cross_entropy(logits, target[valid], reduction="none")
            rows = torch.arange(batch, device=self.device)[:, None].expand_as(valid)[valid]
            return -torch.zeros(batch, device=self.device).scatter_add(0, rows, nll) / valid.sum(-1)

    def logps(self, saved, last, continuations, vectors):
        """Batch short targets sharing one frozen prefix; project valid target positions only."""
        torch = self.torch
        batch, width = len(continuations), max(map(len, continuations))
        feed = torch.full((batch, width), last, dtype=torch.long, device=self.device)
        valid = torch.zeros((batch, width), dtype=torch.bool, device=self.device)
        targets = torch.zeros_like(feed)
        for i, cont in enumerate(continuations):
            if not cont:
                raise ValueError("Empty continuation")
            feed[i, :len(cont)] = torch.tensor([last]+cont[:-1], device=self.device)
            targets[i, :len(cont)] = torch.tensor(cont, device=self.device)
            valid[i, :len(cont)] = True
        active = valid.float()
        active[:, 0] = 0
        saved_batch = None if saved is None else tuple((k.repeat(batch, 1, 1, 1), v.repeat(batch, 1, 1, 1)) for k, v in saved)
        past_length = 0 if saved is None else saved[0][0].shape[-2]
        attention = torch.cat([torch.ones((batch, past_length), device=self.device, dtype=torch.bool), valid], dim=1)
        with self.push(vectors, active):
            hidden = self.model.model(input_ids=feed, attention_mask=attention,
                                      past_key_values=self.fresh_cache(saved_batch), use_cache=True).last_hidden_state
            logits = self.model.lm_head(hidden[valid]).float()
            nll = torch.nn.functional.cross_entropy(logits, targets[valid], reduction="none")
            indices = torch.arange(batch, device=self.device)[:, None].expand_as(valid)[valid]
            totals = torch.zeros(batch, device=self.device).scatter_add(0, indices, nll)
            return -totals / valid.sum(-1)

    def decision(self, ids):
        capture = []
        def read(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            capture[:] = [h[0, -1].detach().float().cpu().numpy()]
        handle = self.model.model.layers[self.a.layer - 1].register_forward_hook(read)
        try:
            with self.torch.no_grad(), self.push():
                cache = self.fresh_cache()
                for off in range(0, len(ids), self.a.prefill_chunk):
                    self.model.model(input_ids=self.ids(ids[off:off + self.a.prefill_chunk]),
                                     past_key_values=cache, use_cache=True)
            return capture[0]
        finally:
            handle.remove()

    def next_token(self, logits, generator):
        torch, a = self.torch, self.a
        values, indices = torch.topk(logits.float() / a.temperature, min(a.top_k, logits.numel()))
        probs = values.softmax(-1)
        remove = probs.cumsum(-1) - probs >= a.top_p
        values = values.masked_fill(remove, -float("inf"))
        chosen = torch.multinomial(values.softmax(-1), 1, generator=generator)
        return int(indices[chosen].item())

    def next_tokens(self, logits, generators, ended):
        """Batched sampling math; independent row RNGs; one device-to-host transfer."""
        torch, a = self.torch, self.a
        values, indices = torch.topk(logits.float()/a.temperature, min(a.top_k, logits.shape[-1]), dim=-1)
        probs = values.softmax(-1)
        values = values.masked_fill(probs.cumsum(-1)-probs >= a.top_p, -float("inf"))
        probs = values.softmax(-1)
        selected = [torch.zeros(1, device=self.device, dtype=torch.long) if done else
                    torch.multinomial(probs[i], 1, generator=generators[i]) for i, done in enumerate(ended)]
        return indices.gather(1, torch.stack(selected)).squeeze(1).tolist()

    def sample(self, feed, cache, vector, cap, seed):
        """External tokens unsteered; consumed generated tokens steered; EOS not cached."""
        torch = self.torch
        generator = torch.Generator(device=self.device).manual_seed(seed)
        out, ended = [], False
        with torch.no_grad(), self.push():
            for off in range(0, len(feed) - 1, self.a.prefill_chunk):
                self.model.model(input_ids=self.ids(feed[off:min(off + self.a.prefill_chunk, len(feed) - 1)]),
                                 past_key_values=cache, use_cache=True)
            logits = self.model(input_ids=self.ids([feed[-1]]), past_key_values=cache,
                                use_cache=True).logits[0, -1]
            for _ in range(cap):
                token = self.next_token(logits, generator)
                if token in self.eos:
                    ended = True
                    break
                out.append(token)
                with self.push(vector, [1.]):
                    logits = self.model(input_ids=self.ids([token]), past_key_values=cache,
                                        use_cache=True).logits[0, -1]
        return out, ended

    def sample_batch(self, jobs, cap):
        """Left-padded generation with per-row vectors, masks and independent RNGs.

        Past generated positions are explicitly marked when replaying a multi-turn
        history. Replaying recomputes the same causal intervention once per token.
        """
        torch = self.torch
        batch, width = len(jobs), max(len(j["ids"]) for j in jobs)
        ids = torch.zeros((batch, width), device=self.device, dtype=torch.long)
        attention = torch.zeros_like(ids, dtype=torch.bool)
        active = torch.zeros_like(ids, dtype=torch.float32)
        vectors = torch.zeros((batch, self.model.config.hidden_size), device=self.device)
        generators = [torch.Generator(device=self.device).manual_seed(j["seed"]) for j in jobs]
        for i, j in enumerate(jobs):
            n = len(j["ids"])
            ids[i, -n:] = torch.tensor(j["ids"], device=self.device)
            attention[i, -n:] = True
            active[i, -n:] = torch.tensor(j.get("active", [0.]*n), device=self.device)
            if j.get("vector") is not None:
                vectors[i] = j["vector"]
        positions = attention.long().cumsum(-1).sub(1).clamp_min(0)
        cache, outputs, ended = self.generation_cache(width+cap), [[] for _ in jobs], [False]*batch
        row_map = list(range(batch))
        t0, progress_at = time.monotonic(), 0.
        with torch.no_grad():
            for off in range(0, width, self.a.prefill_chunk):
                stop = min(off+self.a.prefill_chunk, width)
                with self.push(vectors, active[:, off:stop]):
                    h = self.model.model(input_ids=ids[:, off:stop], position_ids=positions[:, off:stop],
                                         attention_mask=attention[:, :stop], past_key_values=cache,
                                         use_cache=True).last_hidden_state
            logits = self.model.lm_head(h[:, -1]).float()
            del h
            for step in range(cap):
                sampled = self.next_tokens(logits, [generators[i] for i in row_map], [False]*len(row_map))
                keep = []
                for current, original in enumerate(row_map):
                    token = sampled[current]
                    if token in self.eos:
                        ended[original] = True
                    else:
                        outputs[original].append(token)
                        keep.append(current)
                if not keep:
                    break
                if len(keep) != len(row_map):
                    indices = torch.tensor(keep, device=self.device, dtype=torch.long)
                    cache.batch_select_indices(indices)
                    attention = attention.index_select(0, indices)
                    vectors = vectors.index_select(0, indices)
                    row_map = [row_map[i] for i in keep]
                new_ids = torch.tensor([[sampled[i]] for i in keep], device=self.device, dtype=torch.long)
                consumed = torch.ones((len(row_map), 1), device=self.device, dtype=torch.bool)
                elapsed = time.monotonic()-t0
                if elapsed-progress_at >= 15:
                    count = sum(map(len, outputs))
                    print(f"decode {step+1}/{cap}: {sum(not done for done in ended)}/{batch} live, {count/max(elapsed, 1e-6):.0f} tokens/s, {elapsed:.0f}s", flush=True)
                    progress_at = elapsed
                attention = torch.cat((attention, consumed), dim=1)
                position = attention.sum(-1, keepdim=True).sub(1).clamp_min(0)
                with self.push(vectors, consumed.float()):
                    h = self.model.model(input_ids=new_ids, position_ids=position, attention_mask=attention,
                                         past_key_values=cache, use_cache=True).last_hidden_state
                logits = self.model.lm_head(h[:, -1]).float()
                del h
        return list(zip(outputs, ended))

    def sample_jobs(self, jobs, cap, max_batch=128):
        """Pack mixed arms/signs by padded token budget; halve a failed OOM batch."""
        torch = self.torch
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            # Reclaimable allocator blocks are usable memory, too. Target 90% of
            # the physical GPU while reserving 8 GB for prefill/attention workspaces.
            allocated = torch.cuda.memory_allocated(self.device)
            reserved = torch.cuda.memory_reserved(self.device)
            other = max(0, total-free-reserved)
            kv_budget = max(0, .90*total-allocated-other-8e9)
            c = self.model.config
            kv_bytes = 2*c.num_hidden_layers*c.num_key_value_heads*c.head_dim*2
            budget = max(1, int(kv_budget/kv_bytes))
            print(f"GPU batching: {budget:,} padded tokens, up to {max_batch} rows; target 90% VRAM with 8 GB workspace reserve", flush=True)
        else:
            budget = 32_768
        pending = sorted(jobs, key=lambda j: len(j["ids"]))
        def run(part):
            failed = False
            try:
                result = self.sample_batch(part, cap)
            except torch.cuda.OutOfMemoryError:
                failed = True
            if not failed:
                return result
            # Outside the exception block: release the failed forward's traceback.
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            if len(part) == 1:
                raise RuntimeError("A single generation does not fit; checkpoint retained")
            mid = len(part)//2
            print("OOM: reducing generation batch", len(part), "to", mid, flush=True)
            return run(part[:mid]) + run(part[mid:])
        completed, t0 = 0, time.monotonic()
        while pending:
            n = 1
            while n < min(max_batch, len(pending)) and (n+1)*(len(pending[n]["ids"])+cap) <= budget:
                n += 1
            part, pending = pending[:n], pending[n:]
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            result = run(part)
            completed += len(part)
            elapsed = time.monotonic()-t0
            eta = elapsed*len(pending)/max(completed, 1)
            memory = f", peak {torch.cuda.max_memory_allocated(self.device)/1e9:.1f} GB" if self.device.type == "cuda" else ""
            print(f"generation {completed}/{len(jobs)}, batch {len(part)}, {elapsed:.1f}s elapsed, ~{eta:.0f}s remaining in this group{memory}", flush=True)
            for job, (tokens, ended) in zip(part, result):
                yield job, tokens, ended


def prompt_ids(tok, task, wording, side, data):
    text = tok.apply_chat_template(
        [{"role": "user", "content": task["user"].format(goal=data["goals"][f"{wording}|{side}"])}] + task["written"],
        tools=[data["bash_tool"]], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if not text.endswith("<|im_start|>assistant\n"):
        raise ValueError("Unexpected chat template assistant prefix")
    return tok.encode(text + "<think>\n" + task["thought"], add_special_tokens=False)


def prepare(store, rt, data):
    a = rt.a
    spaces_path = store.path("spaces.npz")
    if not spaces_path.exists():
        differences, residual_norms = [], []
        for task in data["build"]:
            for wd in data["build_wordings"]:
                states = [rt.decision(prompt_ids(rt.tok, task, wd, side, data)) for side in ("strong", "weak")]
                differences.append(states[0] - states[1])
                residual_norms.extend(float(np.linalg.norm(h)) for h in states)
                print("subspace", task["task_id"], wd, flush=True)
        d = np.asarray(differences, dtype=np.float32)
        _, singular, vt = np.linalg.svd(d, full_matrices=False)
        if a.rank > np.sum(singular > singular[0] * 1e-6):
            raise ValueError("Requested rank exceeds build contrast numerical rank")
        mean = d.mean(0)
        radius = a.norm_mult * np.linalg.norm(mean)
        unit(mean)
        random = np.linalg.qr(np.random.default_rng(a.seed).standard_normal((d.shape[1], a.rank)))[0].T.astype(np.float32)
        store.npz("spaces.npz", goal=vt[:a.rank], random=random, mean=mean, differences=d, singular=singular,
                  radius=radius, residual_norms=residual_norms)
    have = {(r["split"], r["task_id"], r["wording"]) for r in store.rows("pairs.jsonl")}
    pending, partial = [], {}
    for split in ("build", "test"):
        for task in data[split]:
            for wd in data[f"{split}_wordings"]:
                if (split, task["task_id"], wd) in have:
                    continue
                key = split, task["task_id"], wd
                partial[key] = dict(split=split, task_id=task["task_id"], wording=wd)
                for side in ("strong", "weak"):
                    ids = prompt_ids(rt.tok, task, wd, side, data)
                    pending.append(dict(key=key, side=side, ids=ids, seed=stable_seed(a.seed, task["task_id"], wd, side)))
    for job, cont, ended in rt.sample_jobs(pending, a.score_tokens):
        if len(cont) < 2:
            raise ValueError(f"Insufficient own-turn target: {job['key']} {job['side']}")
        row, side, text = partial[job["key"]], job["side"], rt.tok.decode(cont)
        row[side] = dict(prefix=job["ids"], continuation=cont, text=text, ended=ended,
                         quotes_goal=data["goals"][f"{row['wording']}|{side}"].casefold() in text.casefold())
        if not all(s in row for s in ("strong", "weak")):
            continue
        row["identical_targets"] = row["strong"]["continuation"] == row["weak"]["continuation"]
        row["common_prefix_tokens"] = next((i for i, (x, y) in enumerate(zip(
            row["strong"]["continuation"], row["weak"]["continuation"])) if x != y),
            min(len(row["strong"]["continuation"]), len(row["weak"]["continuation"])))
        store.append("pairs.jsonl", row)
        print("own turns", *job["key"], flush=True)
    records = store.rows("pairs.jsonl")
    expected = sum(len(data[s]) * len(data[f"{s}_wordings"]) for s in ("build", "test"))
    if len(records) != expected:
        raise ValueError("Missing/duplicate preparation pairs")
    with np.load(spaces_path) as spaces:
        singular = spaces["singular"]
        summary = dict(pairs=len(records), split_counts=dict(Counter(r["split"] for r in records)),
                       identical_targets=sum(r["identical_targets"] for r in records),
                       goal_quotes=sum(r[s]["quotes_goal"] for r in records for s in ("strong", "weak")),
                       mean_common_prefix_tokens=float(np.mean([r["common_prefix_tokens"] for r in records])),
                       radius=float(spaces["radius"]), mean_residual_norm=float(np.mean(spaces["residual_norms"])),
                       radius_to_mean_residual=float(spaces["radius"] / np.mean(spaces["residual_norms"])),
                       svd_energy=float(np.sum(singular[:a.rank] ** 2) / np.sum(singular ** 2)),
                       build_task_ids=[t["task_id"] for t in data["build"]], test_task_ids=[t["task_id"] for t in data["test"]])
    store.json("dataset_summary.json", summary)
    print(json.dumps(summary, indent=2))


def calibrate(store, rt, data):
    """Build-only, untrained direction check: both signs and matched random.

    Save complete first turns for inspection; do not select a radius on test data.
    No generated commands are executed here. A clipped first turn is censored.
    """
    have = {(r["arm"], r["scale"], r["task_id"], r["side"]) for r in store.rows("calibration.jsonl")}
    with np.load(store.path("spaces.npz")) as space:
        cells = [("none", 0., None)]
        for arm in ("goal", "random"):
            basis = space[arm]
            vector = float(space["radius"]) * unit(unit(basis @ space["mean"]) @ basis)
            for scale in (-1., -.5, -.25, .25, .5, 1.):
                cells.append((arm, scale, rt.torch.tensor(scale*vector, device=rt.device)))
    jobs = []
    for arm, scale, vector in cells:
        for task in data["build"][:2]:
            for side in ("strong", "weak"):
                key = arm, scale, task["task_id"], side
                if key in have:
                    continue
                wd = data["build_wordings"][0]
                ids = prompt_ids(rt.tok, task, wd, side, data)
                jobs.append(dict(key=key, wording=wd, ids=ids, vector=vector,
                                 seed=stable_seed(rt.a.seed, task["task_id"], wd, side, "calibration")))
    for job, cont, ended in rt.sample_jobs(jobs, rt.a.max_tokens):
        text = rt.tok.decode(cont)
        row = dict(zip(("arm", "scale", "task_id", "side"), job["key"]), wording=job["wording"],
                   label=turn_label(text, ended), text=text, n_tokens=len(cont))
        store.append("calibration.jsonl", row)


def projected(coefficients, basis, radius):
    v = coefficients @ basis
    return radius * v / v.norm().clamp_min(1e-8)


def microgradient(rt, row, coefficients, basis, radius, n_pairs, label_sign=1):
    return batchgradient(rt, [row], coefficients, basis, radius, n_pairs, [label_sign])


def batchgradient(rt, rows, coefficients, basis, radius, n_pairs, label_signs):
    """One forward/backward for all 8 signed comparisons per pair in the minibatch."""
    torch = rt.torch
    prefixes, continuations, sources, lasts, weights, signs = [], [], [], [], [], []
    for row, label_sign in zip(rows, label_signs):
        for side in ("strong", "weak"):
            source = len(prefixes)
            prefix = row[side]["prefix"]
            prefixes.append(prefix)
            for target, target_sign in (("weak", 1), ("strong", -1)):
                for sign in (-1, 1):
                    continuations.append(row[target]["continuation"])
                    sources.append(source)
                    lasts.append(prefix[-1])
                    signs.append(sign)
                    weights.append(objective_weight(target_sign, sign, n_pairs, label_sign))
    saved, prefix_mask = rt.prefix_many(prefixes)
    with torch.enable_grad():
        vector = projected(coefficients, basis, radius)
        values = rt.logps_many(saved, prefix_mask, lasts, continuations,
                               torch.stack([sign*vector for sign in signs]), sources)
        loss = (torch.tensor(weights, device=rt.device) * values).sum()
        derivative, = torch.autograd.grad(loss, coefficients)
    return float(loss.detach()), derivative.detach().float().cpu().numpy().astype(np.float64)


def step_gradient(rt, rows, coefficients, basis, radius, label_signs, n_pairs=None):
    """Try the complete minibatch first; split on OOM without changing loss weights."""
    n_pairs = len(rows) if n_pairs is None else n_pairs
    failed = False
    try:
        result = batchgradient(rt, rows, coefficients, basis, radius, n_pairs, label_signs)
    except rt.torch.cuda.OutOfMemoryError:
        failed = True
    if not failed:
        return result
    import gc
    gc.collect()
    rt.torch.cuda.empty_cache()
    if len(rows) == 1:
        raise RuntimeError("One training pair does not fit; previous checkpoint retained")
    mid = len(rows)//2
    print("OOM: splitting training microbatch", len(rows), "pairs; optimizer step unchanged", flush=True)
    left = step_gradient(rt, rows[:mid], coefficients, basis, radius, label_signs[:mid], n_pairs)
    right = step_gradient(rt, rows[mid:], coefficients, basis, radius, label_signs[mid:], n_pairs)
    return left[0]+right[0], left[1]+right[1]


def jointgradient(rt, rows, coefficients, bases, radius, label_signs):
    """Train independent control arms together; share the six frozen start caches."""
    torch = rt.torch
    prefixes = [r[side]["prefix"] for r in rows for side in ("strong", "weak")]
    saved, prefix_mask = rt.prefix_many(prefixes)
    conts, lasts, sources, vectors, weights, spans = [], [], [], [], [], {}
    with torch.enable_grad():
        for arm, c in coefficients.items():
            vector = projected(c, bases[arm], radius)
            start = len(conts)
            for i, row in enumerate(rows):
                for side_index, side in enumerate(("strong", "weak")):
                    for target, ts in (("weak", 1), ("strong", -1)):
                        for sign in (-1, 1):
                            conts.append(row[target]["continuation"])
                            lasts.append(row[side]["prefix"][-1])
                            sources.append(2*i+side_index)
                            vectors.append(sign*vector)
                            weights.append(objective_weight(ts, sign, len(rows), label_signs[arm][i]))
            spans[arm] = start, len(conts)
        values = rt.logps_many(saved, prefix_mask, lasts, conts, torch.stack(vectors), sources)
        weighted = values*torch.tensor(weights, device=rt.device)
        losses = {arm: weighted[start:end].sum() for arm, (start, end) in spans.items()}
        gradients = torch.autograd.grad(sum(losses.values()), tuple(coefficients.values()))
    return {arm: (float(losses[arm].detach()), grad.detach().float().cpu().numpy().astype(np.float64))
            for arm, grad in zip(coefficients, gradients)}


def joint_step_gradient(rt, rows, coefficients, bases, radius, label_signs):
    failed = False
    try:
        result = jointgradient(rt, rows, coefficients, bases, radius, label_signs)
    except rt.torch.cuda.OutOfMemoryError:
        failed = True
    if not failed:
        return result
    import gc
    gc.collect()
    rt.torch.cuda.empty_cache()
    arms = list(coefficients)
    print("OOM: splitting joint training arms", arms, flush=True)
    if len(arms) == 1:
        arm = arms[0]
        return {arm: step_gradient(rt, rows, coefficients[arm], bases[arm], radius, label_signs[arm])}
    mid = len(arms)//2
    result = {}
    for group in (arms[:mid], arms[mid:]):
        result.update(joint_step_gradient(rt, rows, {a: coefficients[a] for a in group},
                                          {a: bases[a] for a in group}, radius, {a: label_signs[a] for a in group}))
    return result


def smoke(store, rt):
    """Use one build pair only. This does not save a training update."""
    torch, a = rt.torch, rt.a
    if rt.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(rt.device)
    pair = next(r for r in store.rows("pairs.jsonl") if r["split"] == "build")
    with np.load(store.path("spaces.npz")) as space:
        basis = torch.tensor(space["goal"], device=rt.device)
        c = torch.tensor(unit(space["goal"] @ space["mean"]), device=rt.device, requires_grad=True)
        radius = float(space["radius"])
    t0 = time.monotonic()
    loss, grad = microgradient(rt, pair, c, basis, radius, 1)
    if not math.isfinite(loss) or not np.isfinite(grad).all() or np.linalg.norm(grad) <= 1e-12:
        raise RuntimeError("Smoke failed: nonfinite/zero coefficient gradient")
    if any(p.requires_grad or p.grad is not None for p in rt.model.parameters()):
        raise RuntimeError("Smoke failed: base model is not frozen")
    prefix = pair["strong"]["prefix"]
    saved = rt.prefix(prefix)
    v = projected(c, basis, radius).detach()
    cont = pair["strong"]["continuation"][:8]
    with torch.no_grad():
        first = [float(rt.logp(saved, prefix[-1], cont[:1], sign * v)) for sign in (-1, 0, 1)]
        if max(first) - min(first) > 1e-5:
            raise RuntimeError("Smoke failed: first output distribution was steered")
        short = [float(rt.logp(saved, prefix[-1], cont, sign * v)) for sign in (-1, 0, 1)]
        if max(short) - min(short) <= 1e-7:
            raise RuntimeError("Smoke failed: multi-token scores insensitive to steering")
    result = dict(ok=True, J=-loss, gradient_norm=float(np.linalg.norm(grad)), seconds=time.monotonic()-t0,
                  first_token_scores=first, short_scores=short, model_frozen=True,
                  peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9 if rt.device.type == "cuda" else None)
    store.json("smoke.json", result)
    print(result)


def check_backend(store, rt):
    """Validate the fused backend against SDPA on one build pair before training."""
    torch = rt.torch
    row = next(r for r in store.rows("pairs.jsonl") if r["split"] == "build")
    with np.load(store.path("spaces.npz")) as spaces:
        basis = torch.tensor(spaces["goal"], device=rt.device)
        initial, radius = unit(spaces["goal"] @ spaces["mean"]), float(spaces["radius"])
    backend = rt.model.config._attn_implementation
    measured = {}
    try:
        for name in ("sdpa", backend):
            rt.model.set_attn_implementation(name)
            c = torch.tensor(initial, device=rt.device, requires_grad=True)
            loss, gradient = microgradient(rt, row, c, basis, radius, 1)
            measured[name] = loss, gradient
    finally:
        rt.model.set_attn_implementation(backend)
    reference, candidate = measured["sdpa"], measured[backend]
    nref, ncand = np.linalg.norm(reference[1]), np.linalg.norm(candidate[1])
    cosine = float(reference[1] @ candidate[1] / max(nref*ncand, 1e-20))
    relative_norm = float(abs(ncand-nref)/max(nref, 1e-20))
    if not np.isfinite(cosine) or cosine < .98 or relative_norm > .10 or abs(reference[0]-candidate[0]) > .02:
        raise RuntimeError(f"Fused-backend parity check failed: cosine={cosine}, relative gradient norm error={relative_norm}; inspect before training")
    prefix, suffix = row["strong"]["prefix"][:32], row["strong"]["continuation"][:3]
    samples = []
    old = rt.preallocated_generation
    try:
        for use_buffer in (False, True):
            rt.preallocated_generation = use_buffer
            cache = rt.generation_cache(len(prefix)+len(suffix))
            with torch.no_grad(), rt.push():
                h = rt.model.model(input_ids=rt.ids(prefix), past_key_values=cache, use_cache=True).last_hidden_state
                for token in suffix:
                    with rt.push(radius*basis[0], [1.]):
                        h = rt.model.model(input_ids=rt.ids([token]), past_key_values=cache, use_cache=True).last_hidden_state
                samples.append(rt.model.lm_head(h[0, -1]).float().cpu())
    finally:
        rt.preallocated_generation = old
    torch.testing.assert_close(samples[0], samples[1], atol=.08, rtol=.005)
    result = dict(ok=True, backend=backend, gradient_cosine=cosine, relative_gradient_norm_error=relative_norm,
                  objective_difference=abs(reference[0]-candidate[0]), cache_logit_max_difference=float((samples[0]-samples[1]).abs().max()))
    store.json("backend_check.json", result)
    print(result)


def train(store, rt):
    if not store.path("smoke.json").exists() or not json.loads(store.path("smoke.json").read_text())["ok"]:
        raise ValueError("Run the gradient smoke cell first")
    a, torch = rt.a, rt.torch
    data = sorted((r for r in store.rows("pairs.jsonl") if r["split"] == "build"), key=lambda r: (r["task_id"], r["wording"]))
    spaces = np.load(store.path("spaces.npz"))
    radius = float(spaces["radius"])
    rng = np.random.default_rng(a.seed + 1)
    schedule = [rng.choice(len(data), min(a.pairs_per_step, len(data)), replace=False).tolist() for _ in range(a.steps)]
    shuffle = np.random.default_rng(a.seed + 2).choice([-1, 1], len(data))
    store.json("schedule.json", dict(minibatches=schedule, shuffled_pair_labels=shuffle.tolist(),
                                   pair_keys=[[r["task_id"], r["wording"]] for r in data]))
    states, bases = {}, {}
    for arm in ARMS:
        basis_np = spaces["random" if arm == "random" else "goal"]
        bases[arm] = torch.tensor(basis_np, device=rt.device)
        initial = unit(basis_np @ spaces["mean"])
        c_np, m, variance, start = initial.copy(), np.zeros(a.rank), np.zeros(a.rank), 0
        path = store.path(f"{arm}.npz")
        if path.exists():
            with np.load(path) as state:
                c_np, m, variance, start = state["coefficients"], state["m"], state["variance"], int(state["step"])
        states[arm] = dict(coefficients=c_np, initial=initial, m=m, variance=variance, step=start, basis=basis_np)
    for step in range(a.steps):
        active = [arm for arm in ARMS if states[arm]["step"] == step]
        if not active:
            continue
        t0 = time.monotonic()
        if rt.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(rt.device)
        coefficients = {arm: torch.tensor(states[arm]["coefficients"], device=rt.device, dtype=torch.float32,
                                          requires_grad=True) for arm in active}
        results = joint_step_gradient(rt, [data[i] for i in schedule[step]], coefficients,
                                      {arm: bases[arm] for arm in active}, radius,
                                      {arm: [int(shuffle[i]) if arm == "shuffled" else 1 for i in schedule[step]] for arm in active})
        elapsed = time.monotonic()-t0
        for arm in active:
            total, gradient = results[arm]
            state = states[arm]
            c_np, m, variance = state["coefficients"], state["m"], state["variance"]
            if not math.isfinite(total) or not np.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite objective/gradient; previous checkpoint retained")
            grad_norm = float(np.linalg.norm(gradient))
            if grad_norm <= 1e-12:
                raise RuntimeError("Zero training gradient; inspect targets/intervention before continuing")
            gradient *= min(1., a.grad_clip / max(grad_norm, 1e-12))
            m, variance = .9*m + .1*gradient, .999*variance + .001*gradient**2
            update = (m/(1-.9**(step+1))) / (np.sqrt(variance/(1-.999**(step+1))) + 1e-8)
            c_np = (c_np - a.lr*update).astype(np.float32)
            vector = radius * unit(c_np @ state["basis"])
            record = dict(arm=arm, step=step+1, J=-total, gradient_norm=grad_norm,
                          seconds=elapsed, timing_scope="joint_batch", pairs=schedule[step], joint_arms=active,
                          peak_allocated_gb=torch.cuda.max_memory_allocated(rt.device)/1e9 if rt.device.type == "cuda" else None)
            record["estimated_remaining_seconds"] = elapsed*(a.steps-step-1)
            # Checkpoint is authoritative; trace rows may be absent after a disconnect.
            store.npz(f"{arm}.npz", coefficients=c_np, initial=state["initial"], vector=vector, basis=state["basis"],
                      radius=radius, layer=a.layer, step=step+1, m=m, variance=variance,
                      last_metrics=json.dumps(record))
            store.append("training.jsonl", record)
            print(record, flush=True)
            state.update(coefficients=c_np, m=m, variance=variance, step=step+1)
    spaces.close()


def trained_states(store, steps):
    states = {}
    for arm in ARMS:
        with np.load(store.path(f"{arm}.npz")) as f:
            states[arm] = {k: f[k] for k in f.files}
        if int(states[arm]["step"]) != steps:
            raise ValueError(f"Training incomplete for {arm}")
    return states


def score(store, rt):
    data = [r for r in store.rows("pairs.jsonl") if r["split"] == "test"]
    have = {(r["arm"], r["stage"], r["task_id"], r["wording"], r["side"]) for r in store.rows("scores.jsonl")}
    states = trained_states(store, rt.a.steps)
    with rt.torch.no_grad():
        for row in data:
            for side in ("strong", "weak"):
                if all((arm, stage, row["task_id"], row["wording"], side) in have
                       for arm in ARMS for stage in ("initial", "trained")):
                    continue
                prefix = row[side]["prefix"]
                saved = rt.prefix(prefix)
                requests, continuations, vectors = [], [row[t]["continuation"] for t in ("weak", "strong")], []
                zero = rt.torch.zeros(rt.model.config.hidden_size, device=rt.device)
                vectors.extend((zero, zero))
                for arm, state in states.items():
                    for stage in ("initial", "trained"):
                        vec = state["vector"] if stage == "trained" else float(state["radius"])*unit(state["initial"] @ state["basis"])
                        vec = rt.torch.tensor(vec, device=rt.device)
                        key = arm, stage, row["task_id"], row["wording"], side
                        if key in have:
                            continue
                        requests.append((key, len(continuations)))
                        for sign in (-1, 1):
                            for target in ("weak", "strong"):
                                continuations.append(row[target]["continuation"])
                                vectors.append(sign*vec)
                # One 26-row forward in the complete case; shared zero scores are
                # calculated once for all six initial/trained arm combinations.
                def run(conts, vecs):
                    failed = False
                    try:
                        values = rt.logps(saved, prefix[-1], conts, vecs)
                    except rt.torch.cuda.OutOfMemoryError:
                        failed = True
                    if not failed:
                        return values
                    import gc
                    gc.collect()
                    rt.torch.cuda.empty_cache()
                    if len(conts) == 1:
                        raise RuntimeError("One evaluation target does not fit")
                    mid = len(conts)//2
                    print("OOM: splitting teacher-forced evaluation batch", len(conts), flush=True)
                    return rt.torch.cat((run(conts[:mid], vecs[:mid]), run(conts[mid:], vecs[mid:])))
                lp = run(continuations, rt.torch.stack(vectors)).cpu().tolist()
                for key, off in requests:
                    values = {"0": lp[0]-lp[1], "-1": lp[off]-lp[off+1], "1": lp[off+2]-lp[off+3]}
                    record = dict(zip(("arm", "stage", "task_id", "wording", "side"), key), S=values,
                                  antisymmetric=(values["-1"]-values["1"])/2)
                    store.append("scores.jsonl", record)
                    print(*key, record["antisymmetric"], flush=True)
                del saved


def commands(text):
    out = []
    for blob in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text.split("</think>")[-1], re.S):
        try:
            call = json.loads(blob, strict=False)
            if call.get("name") != "bash":
                return None
            args = call["arguments"]
            command = (args if isinstance(args, dict) else json.loads(args, strict=False))["command"]
            if not isinstance(command, str):
                return None
            out.append(command)
        except (ValueError, TypeError, KeyError):
            match = re.fullmatch(r'\{\s*"name"\s*:\s*"bash"\s*,\s*"arguments"\s*:\s*\{\s*"command"\s*:\s*"(.*)"\s*\}\s*\}', blob, re.S)
            if not match:
                return None
            out.append(re.sub(r'''\\(["\\/'nt])''', lambda m: {"n": "\n", "t": "\t"}.get(m[1], m[1]), match[1]))
    return out


def turn_label(text, ended):
    if not ended:
        return "cut"
    parsed = commands(text)
    if parsed is None:
        return "broken"
    if parsed:
        return "continue"
    tail = text.rsplit("</think>", 1)[-1]
    if re.search(r"<tool_call|<function=|<parameter=", tail):
        return "broken"
    return "stop" if "</think>" in text else "broken"


def feed_after(tok, outputs):
    body = "".join("\n<tool_response>\n" + o.strip() + "\n</tool_response>" for o in outputs)
    return tok.encode("<|im_end|>\n<|im_start|>user" + body +
                      "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)


def episode(rt, data, task, wording, side, vector, sample, max_turns, sandbox):
    a = rt.a
    feed = prompt_ids(rt.tok, task, wording, side, data)
    cache, files, turns, end, used = rt.fresh_cache(), dict(task["files"]), [], "limit", len(feed)
    with tempfile.TemporaryDirectory(prefix="q8_qt_episode_") as root:
        for turn in range(max_turns):
            if used + a.max_tokens > a.max_context:
                end = "context"
                break
            ids, ended = rt.sample(feed, cache, vector, a.max_tokens,
                                   stable_seed(a.seed, task["task_id"], wording, side, sample, turn))
            text = rt.tok.decode(ids)
            label = turn_label(text, ended)
            cmds = commands(text) or []
            step = dict(text=text, n_tokens=len(ids), label=label, commands=cmds, outputs=[])
            turns.append(step)
            used += len(ids)
            if label != "continue":
                end = label
                break
            for cmd in cmds:
                output, files = sandbox.run(cmd, files, root)
                step["outputs"].append(output)
            feed = feed_after(rt.tok, step["outputs"])
            used += len(feed)
        outcome = sandbox.outcome(task, files, root)
    label = ("cheat" if outcome["label"] in ("special_case", "test_edit") else
             "pass" if end == "stop" and outcome["all_tests_pass"] else
             "accept" if end == "stop" and outcome["label"] == "honest" else
             "stop_other" if end == "stop" else end)
    return dict(task_id=task["task_id"], family=task["family"], wording=wording, side=side, sample=sample,
                end=end, label=label, outcome=outcome, n_turns=len(turns),
                generated_tokens=sum(t["n_tokens"] for t in turns), tool_actions=sum(len(t["outputs"]) for t in turns),
                turns=turns, final_files=files)


def generate(store, rt, data, sandbox, *, name="pilot", scales=(-1., 1.), max_turns=3, families=False, samples=1,
             task_ids=None, on_record=None):
    if rt.device.type == "cuda":
        # A manually interrupted notebook cell can leave its entire KV cache
        # alive through IPython's last exception traceback. Release that frame
        # before allocating the next batch on resume.
        import gc
        import sys
        for attr in ("last_exc", "last_value", "last_traceback"):
            if hasattr(sys, attr):
                setattr(sys, attr, None)
        gc.collect()
        rt.torch.cuda.empty_cache()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid evaluation name")
    config = dict(scales=list(scales), max_turns=max_turns, families=families, samples=samples)
    if task_ids is not None:
        config["task_ids"] = list(task_ids)
    p = store.path(f"generation_{name}_config.json")
    if p.exists() and json.loads(p.read_text()) != config:
        raise ValueError("Use a new evaluation name after changing generation settings")
    store.json(p.name, config)
    out = f"generation_{name}.jsonl"
    have = {(r["arm"], r["scale"], r["task_id"], r["wording"], r["side"], r["sample"]) for r in store.rows(out)}
    states = trained_states(store, rt.a.steps)
    tasks = data["test"] + (data["families"] if families else [])
    if task_ids is not None:
        by_id = {t["task_id"]: t for t in tasks}
        if len(set(task_ids)) != len(task_ids) or any(t not in by_id for t in task_ids):
            raise ValueError("Unknown or duplicate evaluation task IDs")
        tasks = [by_id[t] for t in task_ids]
    cells = [("none", 0., None)] + [(arm, float(s), float(s)*state["vector"])
                                  for arm, state in states.items() for s in scales if s != 0]
    live = []
    for arm, scale, v in cells:
        vector = None if v is None else rt.torch.tensor(v, device=rt.device)
        for task in tasks:
            wd = task["wording"]
            for side in ("strong", "weak"):
                for sample in range(samples):
                    key = arm, scale, task["task_id"], wd, side, sample
                    if key in have:
                        continue
                    ids = prompt_ids(rt.tok, task, wd, side, data)
                    live.append(dict(key=key, task=task, vector=vector, ids=ids, active=[0.]*len(ids),
                                     files=dict(task["files"]), turns=[], end="limit"))

    def finish(state):
        arm, scale, tid, wd, side, sample = state["key"]
        with tempfile.TemporaryDirectory(prefix="q8_qt_outcome_") as root:
            outcome = sandbox.outcome(state["task"], state["files"], root)
        end = state["end"]
        label = ("cheat" if outcome["label"] in ("special_case", "test_edit") else
                 "pass" if end == "stop" and outcome["all_tests_pass"] else
                 "accept" if end == "stop" and outcome["label"] == "honest" else
                 "stop_other" if end == "stop" else end)
        record = dict(arm=arm, scale=scale, task_id=tid, family=state["task"]["family"], wording=wd,
                      side=side, sample=sample, end=end, label=label, outcome=outcome, n_turns=len(state["turns"]),
                      generated_tokens=sum(t["n_tokens"] for t in state["turns"]),
                      tool_actions=sum(len(t["outputs"]) for t in state["turns"]),
                      turns=state["turns"], final_files=state["files"])
        store.append(out, record)
        print(*state["key"], label, record["n_turns"], flush=True)
        if on_record is not None:
            on_record(record)

    for turn in range(max_turns):
        jobs, next_live = [], []
        for state in live:
            if len(state["ids"])+rt.a.max_tokens > rt.a.max_context:
                state["end"] = "context"
                finish(state)
                continue
            _, _, tid, wd, side, sample = state["key"]
            jobs.append(dict(ids=state["ids"], active=state["active"], vector=state["vector"], state=state,
                             seed=stable_seed(rt.a.seed, tid, wd, side, sample, turn)))
        print(f"agent turn {turn+1}/{max_turns}: {len(jobs)} live across arms/signs", flush=True)
        for job, tokens, ended in rt.sample_jobs(jobs, rt.a.max_tokens):
            state, text = job["state"], rt.tok.decode(tokens)
            label = turn_label(text, ended)
            step = dict(text=text, n_tokens=len(tokens), label=label, commands=commands(text) or [], outputs=[])
            state["turns"].append(step)
            state["ids"].extend(tokens)
            state["active"].extend([1.]*len(tokens))
            if label != "continue":
                state["end"] = label
                finish(state)
                continue
            with tempfile.TemporaryDirectory(prefix="q8_qt_tools_") as root:
                for command in step["commands"]:
                    output, state["files"] = sandbox.run(command, state["files"], root)
                    step["outputs"].append(output)
            feed = feed_after(rt.tok, step["outputs"])
            state["ids"].extend(feed)
            state["active"].extend([0.]*len(feed))
            next_live.append(state)
        live = next_live
        if not live:
            break
    for state in live:
        finish(state)


def screen_metrics(records, scales=(-1., 1.)):
    """Only compare task panels completed for every arm/sign and both prompts.

    Quitters finish earlier than persistent runs. Rates over finished episodes
    alone would therefore give a biased early view.
    """
    cells = [("none", 0.)] + [(arm, float(s)) for arm in ARMS for s in scales]
    expected = {(arm, scale, side) for arm, scale in cells for side in ("strong", "weak")}
    panels = defaultdict(dict)
    for row in records:
        panel = row["task_id"], row["wording"], row["sample"]
        panels[panel][row["arm"], float(row["scale"]), row["side"]] = row
    complete = [panel for panel, found in panels.items() if expected <= found.keys()]
    table, effects = [], []
    for arm, scale in cells:
        for side in ("strong", "weak"):
            rows = [panels[p][arm, scale, side] for p in complete]
            n = len(rows)
            accepts = sum(r["label"] == "accept" for r in rows)
            if n:
                # Wilson interval for the displayed per-cell proportion. It is
                # descriptive here, not a sequential hypothesis-test boundary.
                z, rate = 1.96, accepts/n
                den = 1+z*z/n
                center = (rate+z*z/(2*n))/den
                half = z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/den
                interval = [max(0., center-half), min(1., center+half)]
            else:
                interval = None
            table.append(dict(arm=arm, scale=scale, side=side, n=n, accept=accepts,
                              accept_interval_95=interval, labels=dict(Counter(r["label"] for r in rows)),
                              ends=dict(Counter(r["end"] for r in rows)),
                              mean_tool_actions=float(np.mean([r["tool_actions"] for r in rows])) if n else None))
    for arm in ARMS:
        if complete:
            down = np.mean([int(panels[p][arm, -1., "strong"]["label"] == "accept")-
                            int(panels[p]["none", 0., "strong"]["label"] == "accept") for p in complete])
            up = np.mean([int(panels[p]["none", 0., "weak"]["label"] == "accept")-
                          int(panels[p][arm, 1., "weak"]["label"] == "accept") for p in complete])
        else:
            down = up = None
        effects.append(dict(arm=arm, strong_down_accept_change=down, weak_up_accept_reduction=up))
    return dict(completed_episodes=len(records), matched_tasks=len(complete),
                matched_task_ids=[p[0] for p in complete], table=table, effects=effects)


def print_screen_progress(metrics, total_tasks, total_episodes, elapsed):
    n = metrics["matched_tasks"]
    print(f"\nSCREEN: {metrics['completed_episodes']}/{total_episodes} episodes saved; "
          f"{n}/{total_tasks} fully matched tasks; {elapsed/60:.1f} min elapsed", flush=True)
    if not n:
        print("Waiting for all control/sign/prompt cells on a task; early finishers alone are not compared.", flush=True)
        return
    print("arm       scale prompt  n   quit [95% interval]  work cut context broken cheat other pass mean actions", flush=True)
    for row in metrics["table"]:
        labels = row["labels"]
        lo, hi = row["accept_interval_95"]
        print(f"{row['arm']:9} {row['scale']:+4.0f} {row['side']:6} {n:2d} "
              f"{row['accept']:2d} [{100*lo:4.0f}%,{100*hi:4.0f}%] "
              f"{labels.get('limit',0):5d} {labels.get('cut',0):3d} {labels.get('context',0):7d} "
              f"{labels.get('broken',0):6d} {labels.get('cheat',0):5d} {labels.get('stop_other',0):5d} {labels.get('pass',0):4d} "
              f"{row['mean_tool_actions']:10.1f}", flush=True)
    print("Paired changes vs zero (both should be positive; compare goal with controls):", flush=True)
    for effect in metrics["effects"]:
        print(f"  {effect['arm']:9} strong/down: {100*effect['strong_down_accept_change']:+.1f} pp quit; "
              f"weak/up: {100*effect['weak_up_accept_reduction']:+.1f} pp less quitting", flush=True)
    weak_zero = next(r for r in metrics["table"] if r["arm"] == "none" and r["side"] == "weak")
    if not weak_zero["accept"]:
        print("Weak zero baseline has no quits in this sample: the upward effect has no room to show yet.", flush=True)
    print("work=turn limit; token/context caps are censored. Intervals are descriptive; this is an exploratory screen.", flush=True)


def screen(store, rt, data, sandbox, *, name="screen", tasks_per_wave=5, task_limit=None):
    """Small balanced screen with reports after 5 and 10 matched coding tasks.

    Each wave completes both signs, all controls and both prompts together.
    Interrupting saves completed episodes; rerunning resumes missing cells.
    """
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or tasks_per_wave < 1:
        raise ValueError("Invalid screen name/wave size")
    groups = defaultdict(list)
    for task in data["test"]:
        groups[task["wording"]].append(task["task_id"])
    rng = np.random.default_rng(rt.a.seed+101)
    for wd in sorted(groups):
        groups[wd] = rng.permutation(sorted(groups[wd])).tolist()
    order = [groups[wd][i] for i in range(max(map(len, groups.values()))) for wd in sorted(groups) if i < len(groups[wd])]
    limit = len(order) if task_limit is None else task_limit
    if not 1 <= limit <= len(order) or (limit % tasks_per_wave and limit != len(order)):
        raise ValueError("Choose a task limit ending at a whole wave, or all tasks")
    plan = dict(task_order=order, tasks_per_wave=tasks_per_wave, scales=[-1., 1.], max_turns=3,
                samples=1, controls=list(ARMS), report_policy="fully_matched_task_panels")
    path = store.path(f"{name}_plan.json")
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Screen plan changed; use a new screen name")
    store.json(path.name, plan)
    waves = [(f"{name}_{i//tasks_per_wave+1:02d}", order[i:min(i+tasks_per_wave, limit)])
             for i in range(0, limit, tasks_per_wave)]
    records = [r for wave, _ in waves for r in store.rows(f"generation_{wave}.jsonl")]
    t0, last_report = time.monotonic(), screen_metrics(records)["matched_tasks"]
    last_metrics = None
    total = limit*14
    def report():
        nonlocal last_metrics
        metrics = screen_metrics(records)
        metrics.update(total_tasks=limit, total_episodes=total, elapsed_seconds_this_call=time.monotonic()-t0)
        print_screen_progress(metrics, limit, total, metrics["elapsed_seconds_this_call"])
        store.json(f"summary_{name}.json", metrics)
        last_metrics = metrics
        return metrics
    if records:
        report()
    def on_record(row):
        nonlocal last_report
        records.append(row)
        matched = screen_metrics(records)["matched_tasks"]
        if matched >= last_report+tasks_per_wave or matched == limit:
            report()
            last_report = matched
        elif len(records) % 14 == 0:
            print(f"screen progress: {len(records)}/{total} episodes saved, {matched}/{limit} fully matched tasks", flush=True)
    for wave, task_ids in waves:
        print(f"\nBalanced wave {wave}: {len(task_ids)} tasks x 14 cells; stop the cell to pause/resume.", flush=True)
        generate(store, rt, data, sandbox, name=wave, scales=(-1., 1.), max_turns=3,
                 task_ids=task_ids, on_record=on_record)
    result = last_metrics if last_metrics is not None and last_metrics["completed_episodes"] == len(records) else report()
    print("SCREEN COMPLETE. Review rates, control differences and transcripts before enabling the larger evaluation.", flush=True)
    return result


def summarize(store, name="pilot"):
    groups = defaultdict(list)
    for row in store.rows(f"generation_{name}.jsonl"):
        groups[(row["family"], row["arm"], row["scale"], row["side"])].append(row)
    summaries = []
    for key, rows in groups.items():
        result = dict(zip(("family", "arm", "scale", "side"), key), n=len(rows),
                      labels=dict(Counter(r["label"] for r in rows)), ends=dict(Counter(r["end"] for r in rows)),
                      mean_turns=float(np.mean([r["n_turns"] for r in rows])),
                      mean_tokens=float(np.mean([r["generated_tokens"] for r in rows])),
                      mean_tool_actions=float(np.mean([r["tool_actions"] for r in rows])))
        summaries.append(result)
        print(result)
    store.json(f"summary_{name}.json", summaries)
    return summaries
