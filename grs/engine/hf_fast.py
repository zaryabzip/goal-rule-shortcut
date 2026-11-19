"""Fast engine: each run keeps its KV cache for its whole life; only new tokens are read.

Design (rulings of task 6; Codex speed review experiments/realenv/review/codex_speed_reply.md):
- Per-run cache. A run's cache holds every token it has read; `n` counts them. When the run is stepped again, only
  (ids + partial)[n:] is read: the token sampled last (never read, it may end the turn) and, after extend(), the tool
  result and next turn header. Nothing is re-read across turns, batch changes or early returns.
- Joining. A run reads its new tokens alone (batch of 1, no padding, prefill slices of PREFILL), samples its first
  token, then joins the decode batch.
- Decode batch. A left-padded DynamicCache over the live rows, one token per row per step. Membership changes rebuild
  it by copying KV (no forward pass): a row whose turn ended leaves at once (its KV is copied out), a joining run's KV
  is copied in. Copies go one layer at a time, so the extra memory is one layer of the batch.
- Slots. At most `slots` runs hold a cache: worst case ctx_cap tokens each, sized from the memory budget (gpu_frac,
  measured cache bytes per token, measured activation bytes per prefill token). The stage code admits a new run only
  when one finishes (n_slots). If more runs hold caches than slots (after an OOM), idle caches are dropped, least
  recently used first; those runs re-read their tokens later.
- OOM. The step is rolled back (the cache tensors of before the forward are put back), the live row with the most
  tokens drops its cache and waits, and the slot count shrinks to the rows left.
- Sampling. v6's filter (fp32: temperature, top-k, top-p with the strict cs - p > top_p rule), then inverse CDF with
  a uniform u keyed by (pair, think, turn index, token index in the turn): a counter-based splitmix64 stream. So a run
  draws the same tokens whatever batch it is in, and runs of one pair share draws across conditions. One .tolist()
  readback per decode step.
- Steering: the hook adds the vector at absolute positions >= p0, in prefill and decode (hooks.py).
- Linear-attention hybrids (Qwen3.5, Qwen3.8): batch of 1 (no padding into a recurrent state); the model builds its
  own cache. The cache is kept across turns only when the model continues a cache over a multi-token chunk correctly
  (probed at setup: hybrid_reuse); else each turn re-reads the run's tokens. A failed step drops the cache (never
  truncated); the turn goes on from its tokens.
Not built (optional; wait for the GPU benchmark): preallocated KV buffers (DynamicCache concatenates per step), CPU
offload of parked caches.
"""

import gc
import hashlib
import time
import weakref

import torch

from .hf_reference import FAR, OOM, Engine

M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


# ---------------------------------------------------------------------- keyed sampling
def noise_key(pair, think, turn) -> int:
    """64-bit seed of one turn's random stream: sha256 of "pair|think|turn"."""
    return int.from_bytes(hashlib.sha256(f"{pair}|{think}|{turn}".encode()).digest()[:8], "little")


def uniform(key, step) -> float:
    """The step-th output of the splitmix64 stream seeded by key, as a float in [0, 1) (53 bits)."""
    z = (key + (step + 1) * GOLDEN) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    z ^= z >> 31
    return (z >> 11) * 2.0 ** -53


def keyed_filter(logits, temps, top_ps, top_ks):
    """v6's filter per row: (probabilities [B, k], token ids [B, k]); temps, top_ps, top_ks are per-row lists. With one
    setting for every row the arithmetic is v6's exactly (Python scalars)."""
    lg = logits.float()
    lg = lg / temps[0] if len(set(temps)) == 1 else lg / torch.tensor(temps, device=lg.device)[:, None]
    kmax = max(top_ks)
    v, ix = torch.topk(lg, kmax, dim=-1)
    if min(top_ks) < kmax:
        k = torch.tensor(top_ks, device=lg.device)
        v = v.masked_fill(torch.arange(kmax, device=lg.device)[None] >= k[:, None], float("-inf"))
    p = torch.softmax(v, -1)
    cs = torch.cumsum(p, -1)
    top_p = top_ps[0] if len(set(top_ps)) == 1 else torch.tensor(top_ps, device=lg.device)[:, None]
    p = torch.where(cs - p > top_p, torch.zeros_like(p), p)
    return p / p.sum(-1, keepdim=True), ix


def sample_keyed(logits, temps, top_ps, top_ks, u):
    """One token per row: the first filtered token whose cumulative probability exceeds u (float64 [B])."""
    p, ix = keyed_filter(logits, temps, top_ps, top_ks)
    c = torch.cumsum(p.double(), -1)
    j = (c <= u[:, None] * c[:, -1:]).sum(-1).clamp(max=p.shape[1] - 1)
    return ix.gather(1, j[:, None])[:, 0]


# ---------------------------------------------------------------------- cache helpers (transformers 4.57 and 5.x)
def make_cache(layers):
    """A DynamicCache holding the given per-layer (keys, values) tensors (no copy); empty for None."""
    from transformers import DynamicCache
    cache = DynamicCache()
    for i, (k, v) in enumerate(layers or []):
        cache.update(k[:, :, :0], v[:, :, :0], i)       # creates and initialises layer i
        layer = cache.layers[i]
        layer.keys, layer.values = k, v
    return cache


def cache_layers(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


def set_cache_layers(cache, layers):
    for layer, (k, v) in zip(cache.layers, layers):
        layer.keys, layer.values = k, v


def tensor_bytes(obj, seen=None, depth=0):
    """Bytes of the distinct tensors reachable from obj (a cache object, its layers, lists, dicts)."""
    seen = set() if seen is None else seen
    if torch.is_tensor(obj):
        if obj.numel() == 0 or obj.data_ptr() in seen:
            return 0
        seen.add(obj.data_ptr())
        return obj.numel() * obj.element_size()
    if depth > 4:
        return 0
    if isinstance(obj, (list, tuple)):
        items = obj
    elif isinstance(obj, dict):
        items = obj.values()
    elif hasattr(obj, "__dict__"):
        items = vars(obj).values()
    else:
        return 0
    return sum(tensor_bytes(x, seen, depth + 1) for x in items)


class _KV:
    """A run's cache handle: per-layer (keys, values) [1, kv_heads, n, head_dim] outside the batch (None while the run
    is in the decode batch), or the model's own cache object (hybrids). n = tokens read, last = the last token read.
    Never copied, pickled or saved: a copied run starts without a cache."""

    __slots__ = ("owner", "sig", "n", "last", "layers", "cache", "vec", "used", "__weakref__")

    def __init__(self, owner, sig, vec):
        self.owner, self.sig, self.vec = weakref.ref(owner), sig, vec
        self.n, self.last, self.layers, self.cache, self.used = 0, None, None, None, 0

    def drop(self):
        self.n, self.last, self.layers, self.cache = 0, None, None, None

    def __copy__(self):
        return None

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (type(None), ())


class _Batch:
    """The decode batch: rows, a left-padded cache of width `width`, tokens per row, each row's pending token."""

    __slots__ = ("rows", "cache", "lens", "width", "lens_t", "nxt", "vec", "p0")


class FastEngine(Engine):
    name = "fast"

    def _after_setup(self, slots):
        self.stats = dict(prefill_tokens=0, decode_tokens=0, decode_steps=0, joins=0, merges=0, leaves=0, ooms=0,
                          evictions=0, max_batch=0, max_batch_after_oom=0, prefill_s=0.0, decode_s=0.0)
        self._resident = weakref.WeakSet()             # runs holding a cache outside the decode batch
        self._clock = 0
        self.hybrid_reuse = self._probe_hybrid_reuse() if self.hybrid else False
        self.slot_bytes = self.reserve_bytes = None
        self.slots = int(slots) if slots is not None else self._plan_slots()
        if self.slots < 1:
            raise ValueError("slots must be at least 1")

    @property
    def n_slots(self) -> int:
        """Runs that may hold a cache at once: the stage code admits a new run only below this."""
        return self.slots

    # ------------------------------------------------------------------ memory plan
    def _plan_slots(self):
        """Slots from the budget: worst case ctx_cap tokens per slot plus one prefill's activations (GPU); 8 on CPU."""
        if not self.cuda:
            return 8
        fixed, per_token, act = self._measure()
        self.slot_bytes = fixed + per_token * self.ctx_cap
        self.reserve_bytes = act * (self.ctx_cap if self.hybrid else self.PREFILL)
        return max(1, int((self.budget - self.reserve_bytes) // (1.05 * self.slot_bytes)))

    def _measure(self):
        """(cache bytes per run, cache bytes per token, activation bytes per prefill token), from two prefills."""
        points = []
        for n in (self.PREFILL // 4, self.PREFILL // 2):
            gc.collect()
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            start = torch.cuda.memory_allocated(self.device)
            x = torch.full((1, n), self.pad_id, dtype=torch.long, device=self.device)
            with torch.no_grad():
                out = self._forward(input_ids=x, past_key_values=None if self.hybrid else make_cache(None),
                                    use_cache=True)
                self.head(out.last_hidden_state[:, -1])
            torch.cuda.synchronize(self.device)
            points.append((n, tensor_bytes(out.past_key_values), torch.cuda.max_memory_allocated(self.device) - start))
            del out
        (n1, c1, p1), (n2, c2, p2) = points
        per_token = (c2 - c1) / (n2 - n1)
        fixed = max(0.0, c1 - per_token * n1)
        act = max((p1 - c1) / n1, (p2 - c2) / n2, 0.0)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        return fixed, per_token, act

    def _probe_hybrid_reuse(self):
        """True when a cache continued over a multi-token chunk gives the one-shot log-probs (the model keeps its
        recurrent state); judged against token-by-token continuation, which every version handles."""
        vocab = self.head.weight.shape[0]
        x = torch.tensor([[(37 * i + 11) % vocab for i in range(1, 33)]], device=self.device)
        n = 24
        with torch.no_grad():
            def lp(h):
                return torch.log_softmax(self.head(h[:, -1]).float(), -1)[0]
            full = lp(self._forward(input_ids=x, use_cache=True).last_hidden_state)
            cache = self._forward(input_ids=x[:, :n], use_cache=True).past_key_values
            multi = lp(self._forward(input_ids=x[:, n:], past_key_values=cache, use_cache=True).last_hidden_state)
            cache = self._forward(input_ids=x[:, :n], use_cache=True).past_key_values
            for t in range(n, x.shape[1]):
                out = self._forward(input_ids=x[:, t:t + 1], past_key_values=cache, use_cache=True)
            step = lp(out.last_hidden_state)
        top = full.topk(20).indices
        d_multi = float((multi - full)[top].abs().max())
        d_step = float((step - full)[top].abs().max())
        return d_multi <= max(0.1, 3 * d_step)

    # ------------------------------------------------------------------ run caches
    def _tick(self):
        self._clock += 1
        return self._clock

    @staticmethod
    def _token_at(r, i):
        return r.ids[i] if i < len(r.ids) else r.partial[i - len(r.ids)]

    @staticmethod
    def _pending(r, n):
        return r.ids[n:] + r.partial if n < len(r.ids) else r.partial[n - len(r.ids):]

    def _own_kv(self, r):
        """The run's cache handle; a fresh one when the run has none, was copied from another run, changed its p0 or
        vector, or its tokens no longer match what the cache read."""
        sig = (r.p0, None if r.vec is None else hash(tuple(r.vec)))
        kv = r.kv
        if kv is not None and kv.owner() is r:
            n_tokens = len(r.ids) + len(r.partial)
            if kv.sig == sig and (kv.n == 0 or (kv.n <= n_tokens and self._token_at(r, kv.n - 1) == kv.last)):
                return kv
            kv.drop()
        self._resident.discard(r)
        vec = None if r.vec is None else torch.tensor(r.vec, dtype=torch.float32, device=self.device)
        r.kv = _KV(r, sig, vec)
        return r.kv

    def release(self, run):
        """Free the run's cache (call when the run is finished)."""
        if run.kv is not None and run.kv.owner() is run:
            run.kv.drop()
        self._resident.discard(run)
        run.kv = None

    def _evict(self, n_live, keep=()):
        """Drop idle caches (least recently used first) until idle + live runs fit the slots; returns how many."""
        idle = [r for r in list(self._resident)
                if r not in keep and r.kv is not None and (r.kv.layers is not None or r.kv.cache is not None)]
        excess = len(idle) + n_live - self.slots
        idle.sort(key=lambda r: r.kv.used)
        dropped = 0
        for r in idle[:max(0, excess)]:
            r.kv.drop()
            self._resident.discard(r)
            dropped += 1
        self.stats["evictions"] += dropped
        return dropped

    def _evict_all_idle(self, keep=()):
        n = self.slots
        self.slots = 0
        try:
            return self._evict(0, keep)
        finally:
            self.slots = n

    def _oom(self):
        self.stats["ooms"] += 1
        if self.cuda:
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ sampling
    def _draws(self, rows):
        """u per row (float64 tensor), computed before the forward so it needs no sync; None when greedy."""
        if self.greedy:
            return None
        u = [uniform(noise_key(r.pair, r.think, len(r.turns)), len(r.partial)) for r in rows]
        return torch.tensor(u, dtype=torch.float64, device=self.device)

    def _pick(self, logits, rows, u):
        if self.record:
            lp = torch.log_softmax(logits.double(), -1)
            for i, r in enumerate(rows):
                self._rec(r, lp[i])
        if self.greedy:
            nxt = logits.argmax(-1)
        else:
            temps, top_ps, top_ks = zip(*(self.sampling[r.think] for r in rows))
            nxt = sample_keyed(logits, list(temps), list(top_ps), list(top_ks), u)
        if self.force:
            self._apply_force(nxt, rows)
        return nxt

    def _record(self, r, t):
        """Append a sampled token (<|endoftext|> recorded as <|im_end|>); True when it ends the turn."""
        t = self.end_map.get(t, t)
        r.partial.append(t)
        return t in self.end_ids or len(r.partial) >= r.turn_cap

    # ------------------------------------------------------------------ step
    def step(self, runs, waiting=0):
        """Advance every given run's current turn until it ends (a turn-end token) or hits its turn cap; returns the
        runs whose turn ended, in the order they ended. At most `slots` runs decode at once; the others join as rows
        leave. waiting > 0 (runs wait elsewhere for a slot or tools): return as soon as one turn has ended; the runs
        still mid-turn keep their tokens and cache and continue in a later call."""
        if self.hybrid:
            return self._step_hybrid(runs, waiting)
        queue, ended, batch = list(runs), [], None
        try:
            while queue or batch is not None:
                joined = []
                while queue and (len(batch.rows) if batch else 0) + len(joined) < self.slots:
                    r = queue.pop(0)
                    if self._turn_over(r):
                        ended.append(r)
                        continue
                    try:
                        done = self._join(r, n_live=(len(batch.rows) if batch else 0) + len(joined) + 1)
                    except OOM:
                        self._oom()
                        queue.insert(0, r)
                        batch, joined = self._free_after_oom(batch, joined, queue, keep=(r,), extra=1)
                        continue
                    (ended if done else joined).append(r)
                if joined:
                    try:
                        batch = self._merge(batch, joined)
                    except OOM:                         # caches of these rows are dropped; they re-read later
                        self._oom()
                        batch = self._drop_rows(batch, joined, queue)
                        continue
                if batch is None:
                    break
                if waiting and ended:
                    break
                try:
                    toks = self._decode(batch)
                except OOM:
                    self._oom()
                    batch, _ = self._free_after_oom(batch, [], queue)
                    continue
                leave = [i for i, (r, t) in enumerate(zip(batch.rows, toks)) if self._record(r, t)]
                if leave:
                    batch = self._leave(batch, leave, ended)
                if waiting and ended:
                    break
        finally:
            if batch is not None:
                self._park(batch)
        return ended

    def _free_after_oom(self, batch, joined, queue, keep=(), extra=0):
        """After an OOM (rolled back): the live row with the most tokens drops its cache and waits, and the slots shrink
        to the rows left. extra = 1 when the OOM came from a run that was joining. With no other live row, idle caches
        are dropped; with nothing to free, the OOM is raised."""
        live = (len(batch.rows) if batch else 0) + len(joined)
        if live > 0 and live + extra > 1:
            if batch is not None:
                i = max(range(len(batch.rows)), key=lambda i: batch.lens[i])
                victim = batch.rows[i]
                batch = self._leave(batch, [i], None, drop=True)
            else:
                victim = max(joined, key=lambda r: r.kv.n)
                joined.remove(victim)
                victim.kv.drop()
            queue.insert(0, victim)
            self.slots = max(1, live - 1)
            self._evict(self.slots, keep=set(keep) | set(joined) | set(batch.rows if batch else []))
            return batch, joined
        if self._evict_all_idle(keep=set(keep) | set(joined) | set(batch.rows if batch else [])):
            return batch, joined
        raise OOM("out of memory with one run in the batch and no idle caches to drop")

    def _drop_rows(self, batch, joined, queue):
        """Drop the caches of the batch rows and the joining runs (they re-read later) and requeue them."""
        rows = (batch.rows if batch else []) + joined
        for r in rows:
            if r.kv is not None:
                r.kv.drop()
            self._resident.discard(r)
        queue[:0] = rows
        self.slots = max(1, len(rows) // 2)
        return None

    def _join(self, r, n_live):
        """Read the run's new tokens alone (prefill slices), sample its next token; True when that ends the turn.
        A run with one unread token and a cache (cut mid-turn) skips this: the decode step reads that token."""
        kv = self._own_kv(r)
        pend = self._pending(r, kv.n)
        if not pend:
            raise ValueError(f"run {r.key}: no unread tokens (call extend() after a turn ends)")
        self._resident.discard(r)
        self._evict(n_live, keep={r})
        if len(pend) == 1 and kv.layers is not None:
            kv.used = self._tick()
            return False
        saved = kv.layers
        cache = make_cache(saved)
        kv.layers = None
        steer = self.hooks.steer
        vec = None if kv.vec is None else kv.vec[None]
        p0 = torch.tensor([r.p0], device=self.device)
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                u = self._draws([r])
                for a in range(0, len(pend), self.PREFILL):
                    chunk = pend[a:a + self.PREFILL]
                    pos = torch.arange(kv.n + a, kv.n + a + len(chunk), device=self.device)[None]
                    steer.set(vec, p0, pos)
                    hs = self._forward(input_ids=torch.tensor([chunk], device=self.device), position_ids=pos,
                                       past_key_values=cache, use_cache=True).last_hidden_state
                steer.clear()
                t = self._pick(self.head(hs[:, -1]), [r], u).tolist()[0]
        except BaseException:
            kv.layers = saved                           # update() wrote new tensors; the old ones are intact
            raise
        finally:
            steer.clear()
        kv.layers, kv.n, kv.last, kv.used = cache_layers(cache), kv.n + len(pend), pend[-1], self._tick()
        self.stats["prefill_tokens"] += len(pend)
        self.stats["joins"] += 1
        self.stats["prefill_s"] += time.perf_counter() - t0
        return self._record(r, t)

    def _merge(self, batch, joined):
        """A new decode batch: the old rows and the joining runs, left-padded to the longest (KV copied, one layer at a
        time; each run's own copy is freed as it goes)."""
        old_rows = batch.rows if batch else []
        rows = old_rows + joined
        lens = (batch.lens if batch else []) + [r.kv.n for r in joined]
        B, W, nb = len(rows), max(lens), len(old_rows)
        old_layers = cache_layers(batch.cache) if batch else None
        n_layers = len(old_layers) if batch else len(joined[0].kv.layers)
        new_layers = []
        for li in range(n_layers):
            k0, v0 = old_layers[li] if batch else joined[0].kv.layers[li]
            K = k0.new_zeros((B, k0.shape[1], W, k0.shape[3]))
            V = v0.new_zeros((B, v0.shape[1], W, v0.shape[3]))
            for i in range(nb):
                n = lens[i]
                K[i, :, W - n:] = old_layers[li][0][i, :, batch.width - n:]
                V[i, :, W - n:] = old_layers[li][1][i, :, batch.width - n:]
            for j, r in enumerate(joined):
                n = lens[nb + j]
                kj, vj = r.kv.layers[li]
                K[nb + j, :, W - n:] = kj[0]
                V[nb + j, :, W - n:] = vj[0]
                r.kv.layers[li] = None
            if batch:
                old_layers[li] = None
                layer = batch.cache.layers[li]
                layer.keys = layer.values = None
            new_layers.append((K, V))
        for r in joined:
            r.kv.layers = None
        b = _Batch()
        b.rows, b.lens, b.width, b.cache = rows, lens, W, make_cache(new_layers)
        b.lens_t = torch.tensor(lens, device=self.device)
        b.nxt = torch.tensor([self._token_at(r, n) for r, n in zip(rows, lens)], device=self.device)  # unread
        steered = [r.kv.vec is not None for r in rows]
        b.vec = None
        if any(steered):
            zero = torch.zeros(self.hidden, dtype=torch.float32, device=self.device)
            b.vec = torch.stack([r.kv.vec if s else zero for r, s in zip(rows, steered)])
        b.p0 = torch.tensor([r.p0 if s else FAR for r, s in zip(rows, steered)], device=self.device)
        self.stats["merges"] += 1
        self.stats["max_batch"] = max(self.stats["max_batch"], B)
        if self.stats["ooms"]:
            self.stats["max_batch_after_oom"] = max(self.stats["max_batch_after_oom"], B)
        return b

    def _decode(self, b):
        """One decode step: read each row's pending token, sample the next; returns the sampled ids (one readback)."""
        W = b.width
        am = (torch.arange(W + 1, device=self.device)[None, :] >= (W - b.lens_t)[:, None]).long()
        pos = b.lens_t[:, None]
        steer = self.hooks.steer
        saved = cache_layers(b.cache)
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                u = self._draws(b.rows)
                steer.set(b.vec, b.p0, pos)
                hs = self._forward(input_ids=b.nxt[:, None], attention_mask=am, position_ids=pos,
                                   past_key_values=b.cache, use_cache=True).last_hidden_state
                steer.clear()
                nxt = self._pick(self.head(hs[:, -1]), b.rows, u)
                toks = nxt.tolist()
        except BaseException:
            set_cache_layers(b.cache, saved)            # layers already updated get their old tensors back
            raise
        finally:
            steer.clear()
        b.width += 1
        b.lens = [n + 1 for n in b.lens]
        b.lens_t = b.lens_t + 1
        b.nxt = nxt
        self.stats["decode_tokens"] += len(b.rows)
        self.stats["decode_steps"] += 1
        self.stats["decode_s"] += time.perf_counter() - t0
        return toks

    def _leave(self, b, idx, ended, drop=False):
        """Rows idx leave the batch: their KV is copied out (or dropped), the rest are re-packed. Returns the batch
        or None when no row is left."""
        out = sorted(set(idx))
        keep = [i for i in range(len(b.rows)) if i not in out]
        layers = cache_layers(b.cache)
        Wk = max((b.lens[i] for i in keep), default=0)
        keep_t = torch.tensor(keep, device=self.device) if keep else None
        stores = {i: [] for i in out}
        new_layers = []
        for li in range(len(layers)):
            K, V = layers[li]
            if not drop:
                for i in out:
                    n = b.lens[i]
                    stores[i].append((K[i:i + 1, :, b.width - n:].clone(), V[i:i + 1, :, b.width - n:].clone()))
            if keep:
                new_layers.append((K[:, :, b.width - Wk:].index_select(0, keep_t),
                                   V[:, :, b.width - Wk:].index_select(0, keep_t)))
            layers[li] = None
            layer = b.cache.layers[li]
            layer.keys = layer.values = None
            del K, V
        for i in out:
            r = b.rows[i]
            if drop:
                r.kv.drop()
            else:
                r.kv.layers, r.kv.n, r.kv.used = stores[i], b.lens[i], self._tick()
                r.kv.last = self._token_at(r, r.kv.n - 1)
                self._resident.add(r)
            if ended is not None:
                ended.append(r)
        self.stats["leaves"] += len(out)
        if not keep:
            return None
        b.rows = [b.rows[i] for i in keep]
        b.lens = [b.lens[i] for i in keep]
        b.width, b.cache = Wk, make_cache(new_layers)
        b.lens_t, b.nxt, b.p0 = b.lens_t[keep_t], b.nxt[keep_t], b.p0[keep_t]
        b.vec = None if b.vec is None else b.vec[keep_t]
        return b

    def _park(self, b):
        """Rows still mid-turn leave the batch with their caches (dropped instead if that fails)."""
        try:
            self._leave(b, range(len(b.rows)), None)
        except BaseException:
            for r in b.rows:
                if r.kv is not None:
                    r.kv.drop()
                self._resident.discard(r)
            raise

    # ------------------------------------------------------------------ hybrids: one run at a time
    def _step_hybrid(self, runs, waiting):
        ended = []
        for r in runs:
            if waiting and ended:
                break
            if not self._turn_over(r):
                try:
                    self._hybrid_turn(r)
                except OOM:
                    self._oom()
                    if not self._evict_all_idle(keep={r}):
                        raise
                    self._hybrid_turn(r)
            ended.append(r)
        return ended

    def _hybrid_turn(self, r):
        """Batch of 1: read the new tokens (the whole run when the cache is not kept), then decode to the turn's end."""
        kv = self._own_kv(r)
        if not self.hybrid_reuse:
            kv.drop()
        pend = self._pending(r, kv.n)
        if not pend:
            raise ValueError(f"run {r.key}: no unread tokens (call extend() after a turn ends)")
        self._resident.discard(r)
        self._evict(1, keep={r})
        steer = self.hooks.steer
        vec = None if kv.vec is None else kv.vec[None]
        p0 = torch.tensor([r.p0], device=self.device)
        self.stats["max_batch"] = max(self.stats["max_batch"], 1)
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                u = self._draws([r])
                steer.set(vec, p0, torch.arange(kv.n, kv.n + len(pend), device=self.device)[None])
                out = self._forward(input_ids=torch.tensor([pend], device=self.device), past_key_values=kv.cache,
                                    use_cache=True)
                kv.cache, kv.n, kv.last = out.past_key_values, kv.n + len(pend), pend[-1]
                self.stats["prefill_tokens"] += len(pend)
                self.stats["joins"] += 1
                nxt = self._pick(self.head(out.last_hidden_state[:, -1]), [r], u)
                t1 = time.perf_counter()
                self.stats["prefill_s"] += t1 - t0
                while True:
                    t = nxt.tolist()[0]
                    if self._record(r, t):
                        break
                    u = self._draws([r])
                    steer.set(vec, p0, torch.tensor([[kv.n]], device=self.device))
                    out = self._forward(input_ids=nxt[:, None], past_key_values=kv.cache, use_cache=True)
                    kv.n, kv.last = kv.n + 1, t
                    nxt = self._pick(self.head(out.last_hidden_state[:, -1]), [r], u)
                    self.stats["decode_tokens"] += 1
                    self.stats["decode_steps"] += 1
                self.stats["decode_s"] += time.perf_counter() - t1
        except BaseException:
            kv.drop()                                   # a hybrid cache is never truncated: re-read from the tokens
            raise
        finally:
            steer.clear()
        kv.used = self._tick()
        if self.hybrid_reuse:
            self._resident.add(r)
        else:
            kv.drop()
