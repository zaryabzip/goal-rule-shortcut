"""Fast engine: each run keeps its KV for its whole life; only new tokens are read; KV is written in place.

Design (task 6 rulings, fix rounds 1-2; Codex speed review experiments/realenv/review/codex_speed_reply.md):
- Per-run cache. A run's cache holds every token it has read (n of them). A step reads only (ids + partial)[n:]: the
  token sampled last (never read, it may end the turn) and, after extend(), the tool result and next turn header.
  A guard (owner, p0, vector fingerprint, last token read) drops the cache of a copied or changed run.
- Decode batch (kv.py): a persistent KVBlock with preallocated per-layer buffers. Row i holds its tokens in columns
  [0, len_i); a decode step writes one column per row in place and masks each row past its length (a 4D mask, plus a
  sliding-window mask for models with sliding layers). Buffers grow in large chunks. The batch persists across step()
  calls: a row leaves only when its turn ends, the run is not passed again, or it is released.
- Joining. A run with more than one unread token reads them alone (one row, no padding, prefill slices of PREFILL)
  into its own block, samples its first token, and its KV is copied into a batch row. A run cut mid-turn (one unread
  token) is copied in directly; the decode step reads that token.
- Leaving. A row whose turn ended is copied out (exact size) and the last row moves into its place (in place).
- Memory (tokens of KV): admission by need, len(ids) + len(partial) + turn_cap per run (fits()); in step(), a run
  joins only while the batch buffers and the idle caches fit the budget; when growth would not fit, the longest idle
  run's cache is evicted (it re-reads later). Before each decode step, idle caches plus the batch allocation (capacity,
  not used length: rows that left still hold capacity) are brought within the budget: the batch shrinks to its rows'
  turn-end need, idle caches go longest first, then the longest live rows wait. Budget on a GPU: gpu_frac of memory
  minus weights, slack and the measured activation reserve, over the measured KV bytes per token plus the K/V expand
  of masked attention (kv_budget_tokens()); on the CPU unlimited (setup(kv_budget_tokens=...) sets it).
  No CPU offload of parked caches (ruled): under pressure, evict and re-read.
- OOM. Every device allocation a layout change needs (buffers, copies out, the row tensors, the device lengths) comes
  before any change to rows or lengths, and every layer is a valid state (kv.py), so an OOM leaves all caches and the
  engine's rows consistent; a retry of step() goes on. One recovery path: the budget shrinks to 90% of the KV in use,
  idle caches are evicted longest first, and the longest live rows drop their caches and wait (they re-read later)
  until the batch fits. A row that fails to be copied out drops its cache instead. With nothing to free, the OOM is
  raised. The budget fit at step()'s return is best effort, so ended turns are always returned: on an OOM the
  recovery runs and the fit is retried once; if that fails too, the next step() fits the budget before its first
  forward.
- Sampling. v6's filter (fp32: temperature, top-k, top-p with the strict cs - p > top_p rule), then inverse CDF with
  a uniform u keyed by (pair, think, turn index, token index in the turn) and cfg.seed (0: the original key): a
  counter-based splitmix64 stream. A run draws the same tokens whatever batch it is in; runs of one pair share draws
  across conditions. One .tolist() readback per decode step.
- Recording (test switch): only committed tokens keep a row. In a batched decode step the rows are recorded inside the
  step's OOM-protected region, after sampling and before the step is committed (_rec_rows); an OOM there (for example
  in a recording function's lp.float()) removes the rows this step recorded, leaves the step uncommitted and goes to
  the normal recovery, which retries the step. Joins and hybrid turns record one token at a time when it is committed
  (_record). A recording function without rollback() is wrapped (CommitRecorder): _record hands it each row when the
  token is committed.
- Steering: the hook adds the vector at absolute positions >= p0, in prefill and decode (hooks.py).
- Attention: setup(attention="grs_sdpa_gqa") switches the model, for this engine's forwards only, to grouped-query
  SDPA without repeat_kv (attention.py); off by default, bench.py measures both.
- Linear-attention hybrids (Qwen3.5, Qwen3.8): batch of 1, the model builds its own cache (not the buffers above).
  The cache is kept across turns only when the model continues a cache over a multi-token chunk correctly (probed at
  setup: hybrid_reuse); else each turn re-reads the run's tokens. A failed step drops the cache (never truncated).
  Limitation (parked, ruled): hybrid decode keeps the model's own cache, which concatenates per step, one run at a
  time, so hybrids run slower.
"""

import gc
import hashlib
import time
import weakref

import torch


from .hf_reference import FAR, OOM, Engine
from .kv import KVBlock, chunk_cols, index_tensor

M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
INF = float("inf")


# ---------------------------------------------------------------------- keyed sampling
def noise_key(pair, think, turn, seed=0) -> int:
    """64-bit seed of one turn's random stream: sha256 of "pair|think|turn" (seed 0), or of "pair|think|turn|seed<n>"
    for another seed (cfg.seed), so every stream changes."""
    key = f"{pair}|{think}|{turn}" + ("" if seed == 0 else f"|seed{seed}")
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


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


def kv_budget_tokens(budget_bytes, reserve_bytes, per_token_bytes, n_rep, n_layers):
    """KV tokens a memory budget holds. Besides the cache itself, each layer's attention with a mask expands K/V to the
    query heads (transformers' repeat_kv when a mask is passed): a transient of n_rep / n_layers of the batch's KV,
    which the maskless prefills of _measure() never show. So a token costs per_token * (1 + n_rep / n_layers)."""
    if not per_token_bytes:
        return INF
    return max(0.0, (budget_bytes - reserve_bytes) / (per_token_bytes * (1 + n_rep / n_layers)))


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
    """A run's cache handle: per-layer (keys, values) [1, heads, n, dim] while the run is idle (None while it is a
    batch row), or the model's own cache object (hybrids). n = tokens read, last = the last token read. Never copied,
    pickled or saved: a copied run starts without a cache."""

    __slots__ = ("owner", "sig", "n", "last", "layers", "cache", "vec", "used", "__weakref__")

    def __init__(self, owner, sig, vec):
        self.owner, self.sig, self.vec = weakref.ref(owner), sig, vec
        self.n, self.last, self.layers, self.cache, self.used = 0, None, None, None, 0

    def drop(self):
        self.n, self.last, self.layers, self.cache = 0, None, None, None

    @property
    def held(self):
        return self.layers is not None or self.cache is not None

    def __copy__(self):
        return None

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (type(None), ())


class FastEngine(Engine):
    name = "fast"

    def _after_setup(self, kv_budget_tokens):
        if self.attention not in (None, "sdpa"):
            from .attention import NAME, register
            if self.attention != NAME:
                raise ValueError(f"attention must be 'sdpa' or {NAME!r}, not {self.attention!r}")
            if not register():
                raise ValueError(f"{NAME} needs transformers' AttentionInterface, missing in this version")
        else:
            self.attention = None
        self.stats = dict(prefill_tokens=0, decode_tokens=0, decode_steps=0, joins=0, inserts=0, leaves=0, ooms=0,
                          evictions=0, max_batch=0, first_batch_after_oom=None, prefill_s=0.0, decode_s=0.0)
        self._resident = weakref.WeakSet()             # runs holding a cache outside the batch
        self._clock = 0
        self._blk, self._live, self._pend = None, [], []  # the decode batch, its runs, each row's unread token
        self._row_t = None                             # per-row device tensors (nxt, vec, p0)
        self._expect, self._target = 1, (1, 1)         # runs in the current step() call; capacity for the next row
        self._cooldown = False                         # after an OOM: no run joins a live batch until a row leaves
        self._lp = {}                                  # record: id(run) -> log-probs of its sampled, uncommitted token
        types = getattr(self.model.config, "layer_types", None) or []
        self._window = getattr(self.model.config, "sliding_window", None) if "sliding_attention" in types else None
        self.dtype = self.head.weight.dtype
        self.hybrid_reuse = self._probe_hybrid_reuse() if self.hybrid else False
        self._shapes = None if self.hybrid else self._probe_shapes()
        self.bytes_per_token, self.fixed_tokens, self.reserve_bytes = None, 0.0, None
        if kv_budget_tokens is not None:
            self.kv_budget = float(kv_budget_tokens)
        elif self.cuda:
            self.kv_budget = self._plan_budget()
        else:
            self.kv_budget = INF

    def _forward(self, **kw):
        """One base-model forward; with attention="grs_sdpa_gqa" the model uses that attention for this call only
        (the model may be shared with another engine)."""
        if self.attention is None:
            return self.base(**kw)
        cfg = self.base.config
        old = cfg._attn_implementation
        cfg._attn_implementation = self.attention
        try:
            return self.base(**kw)
        finally:
            cfg._attn_implementation = old

    # ------------------------------------------------------------------ memory plan (tokens of KV)
    def _probe_shapes(self):
        """Per layer (key heads, key dim, value heads, value dim, dtype), from a one-token forward."""
        from transformers import DynamicCache
        cache = DynamicCache()
        with torch.no_grad():
            self._forward(input_ids=torch.tensor([[self.pad_id]], device=self.device), past_key_values=cache,
                          use_cache=True)
        return [(layer.keys.shape[1], layer.keys.shape[3], layer.values.shape[1], layer.values.shape[3],
                 layer.keys.dtype) for layer in cache.layers]

    def _plan_budget(self):
        """KV tokens the GPU budget holds (kv_budget_tokens): the budget minus the activation reserve, over the measured
        KV bytes per token plus the K/V expand of masked attention."""
        fixed, per_token, act = self._measure()
        self.bytes_per_token = per_token
        self.fixed_tokens = fixed / per_token if per_token else 0.0
        self.reserve_bytes = act * (self.ctx_cap if self.hybrid else self.PREFILL)
        cfg = self.model.config
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        heads = cfg.num_attention_heads
        n_rep = max(1, heads // (getattr(cfg, "num_key_value_heads", None) or heads))
        return kv_budget_tokens(self.budget, self.reserve_bytes, per_token, n_rep, self.n_layers)

    def _measure(self):
        """(cache bytes per run, cache bytes per token, activation bytes per prefill token), from two prefills."""
        from transformers import DynamicCache
        points = []
        for n in (self.PREFILL // 4, self.PREFILL // 2):
            gc.collect()
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            start = torch.cuda.memory_allocated(self.device)
            x = torch.full((1, n), self.pad_id, dtype=torch.long, device=self.device)
            with torch.no_grad():
                out = self._forward(input_ids=x, past_key_values=None if self.hybrid else DynamicCache(),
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

    @staticmethod
    def need(r) -> int:
        """KV tokens a run needs by the end of its current turn: len(ids) + len(partial) + the turn's remaining cap."""
        return len(r.ids) + len(r.partial) + max(0, r.turn_cap - len(r.partial))

    def fits(self, runs) -> bool:
        """True when these runs' needs fit the KV budget (the stage code admits a new run only while this holds)."""
        return sum(self.need(r) + self.fixed_tokens for r in runs) <= self.kv_budget

    def _idle(self, keep=()):
        return [r for r in list(self._resident) if r not in keep and r.kv is not None and r.kv.held]

    def _idle_tokens(self, keep=()):
        return sum(r.kv.n + self.fixed_tokens for r in self._idle(keep))

    def _make_room(self, tokens, keep=()):
        """Evict the longest idle caches (not in keep) until idle + tokens fit the budget; True when they fit."""
        idle = sorted(self._idle(keep), key=lambda r: r.kv.n)
        total = sum(r.kv.n + self.fixed_tokens for r in idle)
        while idle and total + tokens > self.kv_budget:
            r = idle.pop()
            total -= r.kv.n + self.fixed_tokens
            r.kv.drop()
            self._resident.discard(r)
            self.stats["evictions"] += 1
        return total + tokens <= self.kv_budget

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

    @staticmethod
    def _sig(r):
        return (r.p0, None if r.vec is None else hash(tuple(r.vec)))

    def _own_kv(self, r):
        """The run's cache handle; a fresh one when the run has none, was copied from another run, changed its p0 or
        vector, or its tokens no longer match what the cache read."""
        kv = r.kv
        if kv is not None and kv.owner() is r:
            n_tokens = len(r.ids) + len(r.partial)
            if kv.sig == self._sig(r) and (kv.n == 0 or (kv.n <= n_tokens and self._token_at(r, kv.n - 1) == kv.last)):
                return kv
            kv.drop()
        self._resident.discard(r)
        vec = None if r.vec is None else torch.tensor(r.vec, dtype=torch.float32, device=self.device)
        r.kv = _KV(r, self._sig(r), vec)
        return r.kv

    def release(self, run):
        """Free the run's cache (call when the run is finished)."""
        if run in self._live:
            self._leave_rows([run], store=False)
        if run.kv is not None and run.kv.owner() is run:
            run.kv.drop()
        self._resident.discard(run)
        run.kv = None

    # ------------------------------------------------------------------ sampling
    def _draws(self, rows):
        """u per row (float64 tensor), computed before the forward so it needs no sync; None when greedy."""
        if self.greedy:
            return None
        u = [uniform(noise_key(r.pair, r.think, len(r.turns), self.seed), len(r.partial)) for r in rows]
        return torch.tensor(u, dtype=torch.float64, device=self.device)

    def _pick(self, logits, rows, u):
        self._lp = {}                                   # rows of an earlier pick that never committed are dropped
        if self.record:
            lp = torch.log_softmax(logits.double(), -1)
            self._lp = {id(r): lp[i] for i, r in enumerate(rows)}
        if self.greedy:
            nxt = logits.argmax(-1)
        else:
            temps, top_ps, top_ks = zip(*(self.sampling[r.think] for r in rows))
            nxt = sample_keyed(logits, list(temps), list(top_ps), list(top_ks), u)
        if self.force:
            self._apply_force(nxt, rows)
        return nxt

    def _rec_rows(self, rows):
        """Record each row's sampled-token log-probs (record on) before the step is committed: all rows or none. On an
        exception (an OOM in a recording function) the rows recorded here are removed (a recording function's
        rollback(run, n), or the trace's last entry) and the exception is raised. len(r.partial) is each index."""
        if not self._lp:
            return
        done = []
        try:
            for r in rows:
                lp = self._lp.pop(id(r), None)
                if lp is not None:
                    self._rec(r, lp)
                    done.append(r)
        except BaseException:
            self._lp = {}
            rollback = getattr(self.record, "rollback", None) if callable(self.record) else None
            for r in rows:
                if rollback is not None:
                    rollback(r, len(r.partial))                 # rows of uncommitted indexes only
                elif not callable(self.record) and r in done:
                    self.trace[r.key].pop()
            raise

    def _record(self, r, t):
        """Commit a sampled token (<|endoftext|> recorded as <|im_end|>); True when it ends the turn. With record on,
        the token's log-probs are recorded here unless _rec_rows already did, before it is added (len(r.partial) is
        its index); a wrapped recording function (CommitRecorder) gets the row here."""
        t = self.end_map.get(t, t)
        lp = self._lp.pop(id(r), None)
        if lp is not None:
            self._rec(r, lp)
        self._commit_rows((r,))                         # committed now: its row to a wrapped recording function
        r.partial.append(t)
        return t in self.end_ids or len(r.partial) >= r.turn_cap

    # ------------------------------------------------------------------ step
    def step(self, runs, waiting=0):
        """Advance every given run's current turn until it ends (a turn-end token) or hits its turn cap; returns the
        runs whose turn ended, in the order they ended. Runs join the decode batch while the KV budget allows; the
        others join as rows leave. waiting > 0 (runs wait elsewhere for a slot or tools): return as soon as one turn
        has ended; the runs still mid-turn stay in the batch and continue in a later call."""
        if self.hybrid:
            return self._step_hybrid(runs, waiting)
        wanted = list(runs)
        ended = []
        for i in reversed(range(len(self._live))):      # rows from earlier calls: keep, park or drop
            r = self._live[i]
            if r not in wanted:
                self._leave_rows([r], store=True)
            elif not self._row_ok(r, i):
                self._leave_rows([r], store=False)
            elif self._turn_over(r):
                self._leave_rows([r], store=True)
        queue = [r for r in wanted if r not in self._live]
        self._expect = len(wanted)
        try:
            self._fit_budget(queue)                     # before any forward: parked rows, or a return that failed to fit
        except OOM:
            self._recover(queue)
        while queue or self._live:
            try:
                self._leave_over(ended)                 # turns that ended but did not leave (an OOM cut a leave)
            except OOM:
                self._recover(queue)
                continue
            while queue and not (self._cooldown and self._live):
                r = queue[0]
                if self._turn_over(r):
                    ended.append(queue.pop(0))
                    continue
                try:
                    state = self._join(r)
                except OOM:
                    self._recover(queue)
                    continue
                if state == "wait":
                    break
                queue.pop(0)
                if state == "ended":
                    ended.append(r)
            if not self._live:
                if queue:
                    continue                            # a run that waited joins an empty batch
                break
            if waiting and ended:
                break
            try:
                self._grow_for_decode(queue)
                self._fit_budget(queue)
                if not self._live:
                    continue
                toks = self._decode()
            except OOM:
                self._recover(queue)
                continue
            for r, t in zip(list(self._live), toks):
                self._record(r, t)
            try:
                self._leave_over(ended)
            except OOM:
                self._recover(queue)
            if waiting and ended:
                break
        self._fit_budget_at_return()                    # every exit: rows parked just now still hold capacity
        return ended

    def _fit_budget_at_return(self):
        """Best effort, so the turns that ended are always returned: fit the budget; on an OOM run the recovery and
        retry once. If that fails too, the state stays over budget and the next step() fits it before its first
        forward. Rows dropped here are mid-turn runs the caller passes again; they re-read their tokens then."""
        try:
            self._fit_budget([])
            return
        except OOM:
            pass
        try:
            self._recover([])
        except OOM:
            pass                                        # nothing left to free: the retry may still fit
        try:
            self._fit_budget([])
        except OOM:
            pass                                        # left over budget for the next step()

    def _leave_over(self, ended):
        """Rows whose turn ended leave the batch (their KV is copied out); each joins `ended` as it leaves."""
        over = [r for r in self._live if self._turn_over(r)]
        if over:
            self._leave_rows(over, store=True, out=ended)

    def kv_in_use(self):
        """KV tokens held now: idle caches plus the batch allocation (rows x columns of capacity)."""
        return self._idle_tokens() + (self._blk.tokens() if self._blk else 0)

    def _fit_budget(self, queue):
        """Keep idle caches plus the batch allocation within the budget (rows that left still hold capacity):
        shrink the batch to its rows and their turn-end need, evict idle caches longest first, then the longest live
        rows drop their caches and wait."""
        if self.kv_budget == INF or self.kv_in_use() <= self.kv_budget:
            return
        if self._blk is not None and not self._live:       # no rows left: nothing to keep
            self._blk.release()
            self._blk = None
        blk = self._blk
        if blk is not None:
            blk.compact(cols=min(blk.cols_cap, max(blk.width + 1, self._turn_end_cols())))
        self._make_room(self._blk.tokens() if self._blk else 0, keep=set(self._live))
        while self._blk is not None and self._blk.rows > 1 and self.kv_in_use() > self.kv_budget:
            r = max(self._live, key=lambda x: self._blk.lens[self._live.index(x)])
            self._leave_rows([r], store=False)
            queue.insert(0, r)
            self._blk.compact(cols=min(self._blk.cols_cap, max(self._blk.width + 1, self._turn_end_cols())))

    def _row_ok(self, r, i):
        kv = r.kv
        return (kv is not None and kv.owner() is r and kv.sig == self._sig(r)
                and len(r.ids) + len(r.partial) == self._blk.lens[i] + 1 and self._token_at(r, self._blk.lens[i]) ==
                self._pend[i])

    def _recover(self, queue):
        """The one OOM recovery path (every cache is still valid): shrink the budget to 90% of the KV in use, evict idle
        caches longest first, then the longest live rows drop their caches and wait. Raises when nothing is freed."""
        self.stats["ooms"] += 1
        if self.cuda:
            torch.cuda.empty_cache()
        blk = self._blk
        allocated = blk.tokens() if blk else 0
        in_use = self._idle_tokens() + allocated
        if in_use > 0:
            self.kv_budget = min(self.kv_budget, 0.9 * in_use)
        self._cooldown = True
        evicted = self.stats["evictions"]
        self._make_room(blk.rows * blk.cols_cap if blk else 0, keep=set(self._live))
        freed = self.stats["evictions"] - evicted
        dropped = []
        while self._blk is not None and self._blk.rows > 1 and \
                self._idle_tokens() + self._blk.rows * self._blk.cols_cap > self.kv_budget:
            r = max(self._live, key=lambda x: self._blk.lens[self._live.index(x)])
            self._leave_rows([r], store=False, recover=False)
            dropped.append(r)
        if self._blk is not None:
            try:
                self._blk.compact()
            except OOM:
                pass                                    # the block stays valid at its old size
        shrunk = allocated - (self._blk.tokens() if self._blk else 0) > 0
        if not freed and not dropped and not shrunk:
            raise OOM("out of memory with nothing left to free (one run in the batch, no idle caches)")
        queue[:0] = dropped

    def _join(self, r):
        """Read the run's new tokens alone and sample its next token, then copy its KV into the batch. Returns "live",
        "ended" (that token ended the turn) or "wait" (the batch is full for now; the run is unchanged)."""
        kv = self._own_kv(r)
        pend = self._pending(r, kv.n)
        if not pend:
            raise ValueError(f"run {r.key}: no unread tokens (call extend() after a turn ends)")
        total = kv.n + len(pend)
        if len(pend) == 1 and kv.layers is not None:   # cut mid-turn: the decode step reads the unread token
            if not self._room_for_row(r, kv.n, extra=0):
                return "wait"
            self._insert(r, kv.layers, kv.n)
            return "live"
        if not self._room_for_row(r, total, extra=total):
            return "wait"
        self._resident.discard(r)
        steer = self.hooks.steer
        vec = None if kv.vec is None else kv.vec[None]
        p0 = torch.tensor([r.p0], device=self.device)
        t0 = time.perf_counter()
        one = KVBlock(self._shapes, 1, total, self.device, tag="prefill")
        if kv.layers is not None:
            one.append_row(kv.layers, kv.n)
        else:
            one._set_lens([0])
        try:
            with torch.no_grad():
                u = self._draws([r])
                for a in range(0, len(pend), self.PREFILL):
                    chunk = pend[a:a + self.PREFILL]
                    pos = torch.arange(kv.n + a, kv.n + a + len(chunk), device=self.device)[None]
                    steer.set(vec, p0, pos)
                    hs = self._forward(input_ids=torch.tensor([chunk], device=self.device), position_ids=pos,
                                       past_key_values=one.cache(), use_cache=True).last_hidden_state
                    steer.clear()
                    one.commit(len(chunk))
                t = self._pick(self.head(hs[:, -1]), [r], u).tolist()[0]
        finally:
            steer.clear()
        self.stats["prefill_tokens"] += len(pend)
        self.stats["joins"] += 1
        self.stats["prefill_s"] += time.perf_counter() - t0
        done = self._record(r, t)
        kv.layers, kv.n, kv.last, kv.used = one.row(0), total, pend[-1], self._tick()
        self._resident.add(r)                           # idle with its cache (exact size) until it is a batch row
        if done:
            return "ended"
        self._insert(r, kv.layers, kv.n)                # an OOM here leaves the run idle, cut mid-turn
        return "live"

    def _turn_end_cols(self, extra=()):
        """Columns that hold every live row, and each extra (tokens, tokens left in the turn), to its turn's end."""
        blk = self._blk
        ends = [blk.lens[i] + max(0, r.turn_cap - len(r.partial)) for i, r in enumerate(self._live)] if blk else []
        ends += [n + left for n, left in extra]
        return max(ends, default=0) + 2

    def _room_for_row(self, r, n, extra):
        """Choose the batch capacity for one more row of n tokens (plus `extra` transient tokens) and make room for it,
        evicting the longest idle caches. Rows: every run of this call if that fits, else one more. Columns: a large
        chunk if that fits, else exactly what the rows need to the end of their turns. Returns False when nothing fits
        (the run waits); an empty batch always takes a run."""
        blk = self._blk
        rows = (blk.rows if blk else 0) + 1
        cols = max(blk.width if blk else 0, n) + 1
        if blk is not None and rows <= blk.rows_cap:
            row_choices = [blk.rows_cap]
        else:
            row_choices = list(dict.fromkeys([max(rows, self._expect), rows]))
        exact = max(cols, self._turn_end_cols([(n, max(0, r.turn_cap - len(r.partial)))]))
        first = blk.cols_cap if blk is not None and cols <= blk.cols_cap else chunk_cols(cols)
        col_choices = list(dict.fromkeys([first, exact]))   # exact: a smaller buffer when memory is short
        keep = set(self._live) | {r}
        for rows_cap in row_choices:
            for cols_cap in col_choices:
                if self._make_room(rows_cap * cols_cap + extra, keep=keep):
                    self._target = (rows_cap, cols_cap)
                    return True
        self._target = (row_choices[-1], col_choices[-1])
        return not self._live

    def _insert(self, r, src, n):
        """Copy the run's KV (n tokens) into a new batch row, at the capacity _room_for_row chose. Every allocation
        (growth, the row tensors, the device lengths) comes before any change to rows or lengths."""
        rows_cap, cols_cap = self._target
        if self._blk is None:
            blk = KVBlock(self._shapes, rows_cap, cols_cap, self.device, tag="batch")
        elif rows_cap >= self._blk.rows_cap and cols_cap >= self._blk.cols_cap:
            blk = self._blk
            blk.ensure(max(rows_cap, blk.rows + 1), max(cols_cap, n + 1))
        else:                                           # a smaller or reshaped buffer: resize every layer
            blk = self._blk
            blk.resize(max(rows_cap, blk.rows + 1), max(cols_cap, n + 1, blk.width + 1))
        live, pend = self._live + [r], self._pend + [self._token_at(r, n)]
        row_t = self._row_tensors(live, pend)
        lens_t = blk.lens_tensor(blk.lens + [n])
        blk.append_row(src, n, lens_t)                  # no allocation from here on
        self._blk, self._live, self._pend, self._row_t = blk, live, pend, row_t
        r.kv.layers = None                              # the run's KV lives in the batch now
        self._resident.discard(r)
        self.stats["inserts"] += 1
        self.stats["max_batch"] = max(self.stats["max_batch"], len(live))

    def _grow_for_decode(self, queue):
        """Column growth before a decode step that would overflow: a large chunk if it fits the budget, else exactly
        what the rows need to the end of their turns. When neither fits after evicting idle caches, the longest live
        rows drop their caches and wait (they re-read later)."""
        blk = self._blk
        if blk.width + 1 <= blk.cols_cap:
            return
        keep = set(self._live)
        while True:
            exact = max(blk.width + 2, self._turn_end_cols())
            for rows_cap in dict.fromkeys([blk.rows_cap, blk.rows]):
                for cap in dict.fromkeys([chunk_cols(blk.width + 1), exact]):
                    if self._make_room(rows_cap * cap, keep=keep):
                        blk.ensure(rows_cap, cap)
                        return
            if blk.rows == 1:
                blk.ensure(1, exact)                    # one run must go on; an OOM goes to the recovery path
                return
            r = max(self._live, key=lambda x: blk.lens[self._live.index(x)])
            self._leave_rows([r], store=False)
            queue.insert(0, r)
            keep = set(self._live)

    def _row_tensors(self, rows, pend):
        """Per-row device tensors for a batch layout: (unread tokens, steering vectors or None, p0)."""
        if not rows:
            return None
        nxt = index_tensor(pend, self.device, tag="rows")
        steered = [r.kv.vec is not None for r in rows]
        vec = None
        if any(steered):
            zero = torch.zeros(self.hidden, dtype=torch.float32, device=self.device)
            vec = torch.stack([r.kv.vec if s else zero for r, s in zip(rows, steered)])
        p0 = index_tensor([r.p0 if s else FAR for r, s in zip(rows, steered)], self.device, tag="rows")
        return nxt, vec, p0

    def _mask(self, lens_t, W):
        """Additive 4D mask [B, 1, 1, W + 1]: row r sees columns 0..len_r (its tokens and the new one); with sliding
        layers also the window mask, as a dict by layer type."""
        cols = torch.arange(W + 1, device=self.device)[None, :]
        ok = cols <= lens_t[:, None]
        neg = torch.finfo(self.dtype).min
        full = torch.zeros(ok.shape, dtype=self.dtype, device=self.device).masked_fill(~ok, neg)[:, None, None, :]
        if self._window is None:
            return full
        okw = ok & (cols > lens_t[:, None] - self._window)
        slide = torch.zeros(ok.shape, dtype=self.dtype, device=self.device).masked_fill(~okw, neg)[:, None, None, :]
        return {"full_attention": full, "sliding_attention": slide}

    def _decode(self):
        """One decode step over the batch: read each row's unread token in place, sample the next (one readback)."""
        blk = self._blk
        nxt, vec, p0 = self._row_t
        if self.stats["ooms"] and self.stats["first_batch_after_oom"] is None:
            self.stats["first_batch_after_oom"] = blk.rows
        pos = blk.lens_t[:, None]
        steer = self.hooks.steer
        t0 = time.perf_counter()
        lens_next = blk.lens_tensor([n + 1 for n in blk.lens])   # allocated before the forward: commit cannot fail
        try:
            with torch.no_grad():
                u = self._draws(self._live)
                steer.set(vec, p0, pos)
                hs = self._forward(input_ids=nxt[:, None], attention_mask=self._mask(blk.lens_t, blk.width),
                                   position_ids=pos, past_key_values=blk.cache(), use_cache=True).last_hidden_state
                steer.clear()
                new = self._pick(self.head(hs[:, -1]), self._live, u)
                toks = new.tolist()
                self._rec_rows(self._live)              # record on: before the commit, inside step()'s OOM retry
        finally:
            steer.clear()
        blk.commit(1, lens_next)                        # only now do the written tokens count
        self._pend = list(toks)
        self._row_t = (new, vec, p0)
        self.stats["decode_tokens"] += len(self._live)
        self.stats["decode_steps"] += 1
        self.stats["decode_s"] += time.perf_counter() - t0
        return toks

    def _leave_rows(self, runs, store=True, recover=True, out=None):
        """Rows leave the batch one at a time. For each: allocate everything first (its KV copied out, exact size; the
        new row tensors; the new device lengths), then move the last row into its place and switch. An OOM while
        copying the KV out drops that run's cache instead (the budget shrinks); an OOM on the small tensors leaves the
        batch as it was and is raised. Each run that left is appended to `out`."""
        oom = False
        for r in sorted(runs, key=lambda x: -self._live.index(x)):
            blk = self._blk
            i = self._live.index(r)
            layers = None
            if store:
                try:
                    layers = blk.clone_row(i)
                except OOM:
                    oom = True
            n, last = blk.lens[i], len(self._live) - 1
            live, pend = list(self._live), list(self._pend)
            live[i], pend[i] = live[last], pend[last]
            live.pop()
            pend.pop()
            row_t = self._row_tensors(live, pend)
            lens_t = blk.lens_tensor(blk.removed_lens(i))
            blk.remove_row(i, lens_t)                   # no allocation from here on
            self._live, self._pend, self._row_t = live, pend, row_t
            if not live:
                self._blk = None
                blk.release()
            if layers is None:
                r.kv.drop()
                self._resident.discard(r)
            else:
                r.kv.layers, r.kv.n, r.kv.used = layers, n, self._tick()
                r.kv.last = self._token_at(r, n - 1)
                self._resident.add(r)
            self.stats["leaves"] += 1
            if out is not None:
                out.append(r)
        if recover:
            self._cooldown = False                      # a row left: runs may join again
        if oom and recover:
            self.stats["ooms"] += 1
            self.kv_budget = min(self.kv_budget, 0.9 * self.kv_in_use()) if self.kv_in_use() else self.kv_budget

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
                    self.stats["ooms"] += 1
                    if self.cuda:
                        torch.cuda.empty_cache()
                    if not self._idle(keep={r}):
                        raise
                    self._make_room(INF, keep={r})      # evict every idle cache, then retry once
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
        self._make_room(self.need(r) + self.fixed_tokens, keep={r})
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


__all__ = ["FastEngine", "keyed_filter", "kv_budget_tokens", "noise_key", "sample_keyed", "uniform"]
