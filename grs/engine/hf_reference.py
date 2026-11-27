"""Engine base (model setup, memory budget, forward_read, extend) and the reference engine: v6 generation unchanged.

Source: experiments/realenv/v6/colab_v6_runner.py (forward_read 269-308, sample_rows 435-445, turn_seed 448, gen_chunk
452-513, pick_batch 606, BUDGET/COST/calib/oom_reset 202-220). The reference engine re-reads every run's whole history
in each chunk (a fresh left-padded cache per chunk); it is the parity reference for the fast engine.

Changes from v6, none of which alter v6's tokens on Qwen3-8B:
- model parts come from the adapter and the model (decoder layers, get_decoder(), get_output_embeddings()), turn-end
  ids from adapter.turn_end_ids, and the end-token record map (<|endoftext|> -> <|im_end|>) is learned from the
  tokenizer; read and steer layers come from depth fractions (resolve_layer);
- the steering hook takes absolute positions per forward. Prefill: v6's additions exactly. Decode: a token is steered
  when its position is >= p0, where v6 steered every decode token; the two agree whenever p0 is at most the number of
  tokens read at the chunk start, which holds for every v6 run (p0 = last prompt token or a state boundary). A p0
  inside the generated turn (parity.py checks that case) gets the frozen semantics in both engines;
- linear-attention hybrids (Qwen3.5, Qwen3.8): batch of 1, the model builds its own cache (past_key_values=None),
  one prefill without slices (a cache does not continue over a multi-token chunk on every transformers version);
- the OOM retry of v6 run_stage moved into step() (a batch of one re-raises: the stage marks the run "oom");
- cfg.seed is mixed into each turn's stream (turn_seed); seed 0 gives v6's streams exactly;
- load() resolves the model to one commit sha and loads the tokenizer and the weights at that sha (resolve_commit);
- forward_read takes the tool-call log-odds position explicitly (logodds_at), whatever the order of the read points;
- test switches: greedy (argmax), force (scripted tokens), record (log-probs per generated token; rows of a chunk that
  is rolled back are dropped; a recording function without rollback() is wrapped in CommitRecorder, which hands it a
  row only after its token is committed).
"""

import gc
import hashlib
import math
import os
import re

import numpy as np
import torch

from grs.models.base import ModelAdapter, resolve_layer

from .hooks import Hooks

OOM = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError
GIB = 2 ** 30
FAR = 2 ** 62                                           # p0 of unsteered rows: no position reaches it
COMMIT = re.compile(r"[0-9a-f]{40}")                    # a full Hub commit sha


def is_hybrid(config) -> bool:
    """True for linear-attention hybrids: "linear_attention" in config.layer_types or config.text_config.layer_types."""
    for c in (config, getattr(config, "text_config", None)):
        types = getattr(c, "layer_types", None) if c is not None else None
        if types and "linear_attention" in types:
            return True
    return False


def decoder_and_head(model, layers):
    """(base model that holds `layers`, LM head): get_decoder(), else model.model.language_model."""
    candidates = [model.get_decoder() if hasattr(model, "get_decoder") else getattr(model, "model", None),
                  getattr(getattr(model, "model", None), "language_model", None)]
    for base in candidates:
        if base is not None and any(m is layers for m in base.modules()):
            return base, model.get_output_embeddings()
    raise ValueError(f"cannot find the base model holding the decoder layers of {type(model).__name__}")


def resolve_commit(model_id, revision=None):
    """The commit sha that model_id at revision names: revision itself when it is a full sha (no network), else the
    Hub's commit for that branch or tag (revision None: the current main), read from the config's _commit_hash, else
    from huggingface_hub.model_info. None for a local model folder (it has no Hub commit). RuntimeError when no sha can
    be found."""
    if isinstance(revision, str) and COMMIT.fullmatch(revision):
        return revision
    if os.path.isdir(model_id):
        return None
    sha = None
    try:
        from transformers import AutoConfig
        sha = getattr(AutoConfig.from_pretrained(model_id, revision=revision), "_commit_hash", None)
    except Exception:                                   # e.g. a config that needs remote code: ask the Hub directly
        sha = None
    if not (isinstance(sha, str) and COMMIT.fullmatch(sha)):
        from huggingface_hub import model_info
        sha = getattr(model_info(model_id, revision=revision), "sha", None)
    if not (isinstance(sha, str) and COMMIT.fullmatch(sha)):
        raise RuntimeError(f"cannot resolve {model_id} at revision {revision!r} to a commit sha (got {sha!r})")
    return sha


def load_device(multi_gpu=False):
    """The device_map for load_model: "cpu" without CUDA, else "cuda" (everything on GPU 0, the v6 way); "balanced"
    when multi_gpu is set and the host has more than one GPU: accelerate splits the layers evenly over the GPUs, so
    each keeps headroom for activations ("auto" fills GPU 0 first and left none on 2x T4)."""
    if not torch.cuda.is_available():
        return "cpu"
    return "balanced" if multi_gpu and torch.cuda.device_count() > 1 else "cuda"


def load_model(model_id, revision=None, device="cuda", dtype=None):
    """AutoModelForCausalLM in bf16 with SDPA (v6); a conditional-generation config without a causal-LM class falls back
    to AutoModelForImageTextToText (its language model is then used through get_decoder / decoder_layers)."""
    import transformers
    from transformers import AutoModelForCausalLM
    dtype = dtype or torch.bfloat16
    new_kw = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56)
    kw = dict(revision=revision, device_map=device, attn_implementation="sdpa",
              **({"dtype": dtype} if new_kw else {"torch_dtype": dtype}))
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    except ValueError:                                  # "Unrecognized configuration class ..."
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def single_id(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def end_record_map(tok, end_ids):
    """{<|endoftext|>: <|im_end|>} when both are one token and both end a turn (Qwen3, OLMo 3), as v6 recorded."""
    im_end, eot = single_id(tok, "<|im_end|>"), single_id(tok, "<|endoftext|>")
    return {eot: im_end} if im_end is not None and eot is not None and {im_end, eot} <= set(end_ids) else {}


def sample_rows(logits, gens, temp, top_p, top_k):
    """v6 sampling: temperature, top-k, top-p (strict cs - p > top_p) in fp32; one draw per row, own generator."""
    lg = logits.float() / temp
    v, ix = torch.topk(lg, top_k, dim=-1)
    p = torch.softmax(v, -1)
    cs = torch.cumsum(p, -1)
    p = torch.where(cs - p > top_p, torch.zeros_like(p), p)
    p = p / p.sum(-1, keepdim=True)
    out = torch.empty(len(gens), dtype=torch.long, device=logits.device)
    for i, g in enumerate(gens):
        out[i] = ix[i, torch.multinomial(p[i], 1, generator=g)]
    return out


def turn_seed(run, seed=0):
    """v6: one random stream per (pair, mode, turn), shared across conditions (paired draws). seed 0 gives v6's streams
    exactly; any other seed (cfg.seed) is mixed into the key, so every stream changes."""
    key = f"{run.pair}|{run.think}|{len(run.turns)}" + ("" if seed == 0 else f"|seed{seed}")
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)


class CommitRecorder:
    """A recording function f(run, logprobs) that has no rollback(), as Engine.record holds it. Rows are buffered per
    run (log-probs copied to the CPU, inside the engine's out-of-memory retry) and handed to f only after the engine
    commits their tokens (flush): the fast engine at each token's commit, the reference engine when the chunk ends.
    rollback(run, n) drops the buffered rows of the run's current turn from index n on, so a retried step or chunk
    never reaches f twice. During each call run.partial is cut to the row's index, so len(run.partial) is the index, as
    for a function called before the token is added. If f raises, the run's rows not yet handed over are dropped (a row
    never reaches f twice). A reference chunk holds its rows until it ends (about 1.2 MB per position for a 152k
    vocabulary): for real models give the function a rollback(), as grs.engine.parity.RefRecorder has."""

    def __init__(self, f):
        self.f, self.rows = f, {}

    def __call__(self, run, lp):
        self.rows.setdefault(run.key, []).append((len(run.turns), len(run.partial), lp.detach().cpu()))

    def rollback(self, run, n):
        """Drop this run's buffered rows of its current turn from index n on."""
        rows, turn = self.rows.get(run.key, []), len(run.turns)
        while rows and rows[-1][0] == turn and rows[-1][1] >= n:
            rows.pop()

    def flush(self, run):
        """Hand this run's buffered rows to f, in order (call only when their tokens are committed)."""
        rows = self.rows.pop(run.key, None)
        if not rows:
            return
        full = run.partial
        try:
            for _, idx, lp in rows:
                run.partial = full if idx == len(full) else full[:idx]
                self.f(run, lp)
        finally:
            run.partial = full


class Engine:
    multi_gpu = False                                   # load on one GPU: the fast engine's KV buffers live on self.device
    spread = False                                      # set by setup(): the weights sit on more than one device
    read_batch_max = None                               # forward_read sequences per forward (None: by the memory budget)
    """Shared by both engines: model setup, hooks, memory budget, forward_read, extend, release, test switches."""

    name = "base"
    PREFILL = 4096                                      # prefill slice length (bounds activation memory), v6

    def __init__(self):
        self.model = None
        self.hooks = None
        self.force = {}                                 # test switch: run key -> tokens to emit (by index in the turn)
        self.trace = {}                                 # record=True: run key -> log-probs of each generated token
        self.record = False                             # the property below: a plain function is wrapped
        self.seed = 0
        self.revision_resolved = None                   # the commit sha load() used (None: a local folder, or setup())

    @property
    def record(self):
        """Test switch (see setup): False, True (trace) or a recording function."""
        return self._recorder

    @record.setter
    def record(self, value):
        """A recording function without rollback() is wrapped in CommitRecorder (rows only after commit)."""
        if callable(value) and not hasattr(value, "rollback"):
            value = CommitRecorder(value)
        self._recorder = value

    def _commit_rows(self, runs):
        """The tokens of these runs are committed: hand their buffered rows to a wrapped recording function."""
        if isinstance(self._recorder, CommitRecorder):
            for r in runs:
                self._recorder.flush(r)

    # ------------------------------------------------------------------ setup
    def load(self, cfg):
        """Load cfg.model (bf16, SDPA, on the GPU; device_map auto over several GPUs when the engine allows multi_gpu and
        the host has more than one), its tokenizer and adapter at one commit sha, then setup().

        The sha is resolve_commit(cfg.model, cfg.revision): the pinned revision, or the Hub's current commit for
        revision null. Tokenizer and weights are both loaded at that sha, and the sha is kept in revision_resolved
        (run() records it in meta.json and guards it on resume). RuntimeError when the loaded config names another sha.
        """
        from transformers import AutoTokenizer

        from grs.models import get_adapter
        sha = resolve_commit(cfg.model, cfg.revision)
        tok = AutoTokenizer.from_pretrained(cfg.model, revision=sha)
        adapter = get_adapter(cfg.model, cfg.adapter, cfg.tool_call_regex)
        model = load_model(cfg.model, sha, device=load_device(self.multi_gpu))
        loaded = getattr(model.config, "_commit_hash", None)
        if sha is not None and isinstance(loaded, str) and loaded != sha:
            raise RuntimeError(f"{cfg.model}: asked for commit {sha}, the loaded config is from {loaded}")
        self.tok, self.adapter, self.revision_resolved = tok, adapter, sha
        self.setup(model, tok=tok, adapter=adapter, sampling=cfg.sampling, read_layers=cfg.read_layers,
                   steer_layer=cfg.steer_layer, gpu_frac=cfg.gpu_frac, ctx_cap=cfg.ctx_cap, seed=cfg.seed)

    def setup(self, model, *, tok=None, adapter=None, end_ids=None, end_map=None, pad_id=None, tool_ids=None,
              sampling, read_layers, steer_layer, gpu_frac=0.95, ctx_cap=32000, kv_budget_tokens=None, attention=None,
              greedy=False, record=False, seed=0):
        """Use a loaded model. Token facts come from tok + adapter unless given (end_ids, end_map, pad_id, tool_ids).

        sampling: per mode [temperature, top-p, top-k]. read_layers / steer_layer: depth fractions (resolve_layer);
        HF hidden state L is the output of decoder layer index L-1. kv_budget_tokens: fast engine KV budget in tokens
        (default: from the memory budget on a GPU, unlimited on the CPU). attention: fast engine only, "grs_sdpa_gqa"
        for grouped-query SDPA without repeat_kv (attention.py; default None: the model's sdpa; the reference engine
        always uses the model's own). seed: cfg.seed, mixed into every run's random stream (0: the v6 streams).
        Test switches: greedy (argmax), record (True: log-probs of every generated token in trace[key], on the CPU; or a
        function f(run, logprobs) with len(run.partial) = the token's index in the turn), force (set later: run key ->
        tokens to emit). Only committed tokens keep their rows. A function with rollback(run, n) is called as tokens are
        recorded: the fast engine records a batched decode step before it commits and calls f.rollback for a step that
        fails; the reference engine calls f as it decodes and, when a chunk is rolled back (an OOM retry), drops that
        chunk's rows from trace and calls f.rollback(run, n) for each run of the chunk (n = the run's tokens in the turn
        before the chunk). A function without rollback() is wrapped in CommitRecorder (also when assigned to
        engine.record later): it gets each row once, after the token is committed.
        """
        if self.hooks is not None:
            self.hooks.remove()
        self.model = model
        self.device = next(model.parameters()).device
        placed = set(map(str, (getattr(model, "hf_device_map", None) or {}).values()))   # accelerate's placement
        self.spread = len(placed) > 1
        self.read_batch_max = 1 if self.spread else None   # spread: one sequence per forward (the budget sees GPU 0 only)
        layers = (adapter or ModelAdapter()).decoder_layers(model)
        self.base, self.head = decoder_and_head(model, layers)
        self.n_layers = len(layers)
        self.steer_module = resolve_layer(steer_layer, self.n_layers) - 1
        self.read_modules = [resolve_layer(f, self.n_layers) - 1 for f in read_layers]
        if min([self.steer_module] + self.read_modules) < 0:
            raise ValueError("read and steer layers must be at depth > 0 (hidden state 0 is the embedding)")
        if tok is not None and adapter is not None:
            end_ids = adapter.turn_end_ids(tok) if end_ids is None else end_ids
            end_map = end_record_map(tok, end_ids) if end_map is None else end_map
            if pad_id is None:
                pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            tool_ids = adapter.tool_open_ids(tok) if tool_ids is None else tool_ids
        if not end_ids or pad_id is None:
            raise ValueError("setup needs end_ids and pad_id (or tok and adapter)")
        self.end_ids, self.end_map, self.pad_id = set(end_ids), dict(end_map or {}), int(pad_id)
        self.tool_ids = list(tool_ids or [])
        self.sampling = {mode: tuple(v) for mode, v in sampling.items()}
        self.hidden = self.head.weight.shape[1]
        self.hybrid = is_hybrid(model.config)
        self.hooks = Hooks(layers, self.steer_module, self.read_modules)
        self.greedy, self.record = greedy, record
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"seed must be an integer, not {seed!r}")
        self.seed = seed
        self.ctx_cap, self.gpu_frac = ctx_cap, gpu_frac
        self.attention = attention
        self._init_budget()
        self._after_setup(kv_budget_tokens)

    def _after_setup(self, kv_budget_tokens):
        pass

    def fits(self, runs) -> bool:
        """True when these runs may be active at once (the stage code admits a new run only while this holds). The
        reference engine takes every run (v6)."""
        return True

    def detach(self):
        """Remove this engine's hooks from the model."""
        if self.hooks is not None:
            self.hooks.remove()
            self.hooks = None

    # ------------------------------------------------------------------ memory (v6 BUDGET, COST, calib, oom_reset)
    @property
    def cuda(self):
        return self.device.type == "cuda"

    def _init_budget(self):
        self.cost = dict(fwd=3.0e5, gen=4.0e5)          # bytes per token, calibrated from measured peaks (v6 start)
        if not self.cuda:
            self.budget, self.base_mem = math.inf, 0
            return
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(self.device)
        self.base_mem = torch.cuda.memory_allocated(self.device)
        total = torch.cuda.get_device_properties(self.device).total_memory
        self.budget = self.gpu_frac * total - self.base_mem - 0.5 * GIB    # 0.5 GiB allocator slack
        torch.cuda.reset_peak_memory_stats(self.device)

    def calib(self, kind, tokens):
        if not self.cuda:
            return
        peak = torch.cuda.max_memory_allocated(self.device) - self.base_mem
        if tokens > 0 and peak > 0:
            self.cost[kind] = max(0.85 * self.cost[kind] + 0.15 * peak / tokens, 1.0e5)
        torch.cuda.reset_peak_memory_stats(self.device)

    def oom_reset(self, kind):
        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
        self.cost[kind] *= 1.5

    # ------------------------------------------------------------------ shared helpers
    def _forward(self, **kw):
        """One base-model forward (tests replace it to simulate an OOM)."""
        return self.base(**kw)

    def _rec(self, r, logprobs):
        if callable(self.record):
            self.record(r, logprobs)
        else:
            self.trace.setdefault(r.key, []).append(logprobs.cpu())

    def _apply_force(self, nxt, rows):
        for i, r in enumerate(rows):
            script = self.force.get(r.key)
            if script is not None and len(r.partial) < len(script):
                nxt[i] = script[len(r.partial)]

    def _tool_logodds(self, lg):
        """log P(a tool-call opening token) - log P(any other token), from fp32 logits [n, V] (v6 for one id)."""
        if not self.tool_ids:
            return torch.full((lg.shape[0],), float("nan"), device=lg.device)
        if len(self.tool_ids) == 1:
            t = self.tool_ids[0]
            return lg[:, t] - torch.logsumexp(torch.cat([lg[:, :t], lg[:, t + 1:]], 1), 1)
        other = torch.ones(lg.shape[1], dtype=torch.bool, device=lg.device)
        other[self.tool_ids] = False
        return torch.logsumexp(lg[:, self.tool_ids], 1) - torch.logsumexp(lg[:, other], 1)

    # ------------------------------------------------------------------ forward_read (v6, no steering)
    @torch.no_grad()
    def forward_read(self, seqs, positions, logodds_at=None):
        """Forward passes (no steering, right padding, no cache, no autograd) over token lists. Returns acts [n, n_pos,
        n_read_layers, H] float16 and the tool-call log-odds of each sequence at token index logodds_at[j] (default:
        its first listed position). The stages pass the decision token explicitly, whatever the order of read_points."""
        n_pos, n_read, H = len(positions[0]), len(self.read_modules), self.hidden
        at = [p[0] for p in positions] if logodds_at is None else [int(x) for x in logodds_at]
        if len(at) != len(seqs) or any(not 0 <= a < len(sq) for a, sq in zip(at, seqs)):
            raise ValueError("logodds_at needs one token index inside each sequence")
        acts = np.zeros((len(seqs), n_pos, n_read, H), np.float16)
        lo = np.zeros(len(seqs), np.float32)
        order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))
        k = 0
        try:
            while k < len(order):
                B = 1
                while (k + B < len(order) and (B + 1) * len(seqs[order[k + B]]) * self.cost["fwd"] <= self.budget
                       and (self.read_batch_max is None or B < self.read_batch_max)):
                    B += 1
                batch = order[k:k + B]
                Lm = max(len(seqs[j]) for j in batch)
                x = torch.full((len(batch), Lm), self.pad_id, dtype=torch.long)
                am = torch.zeros((len(batch), Lm), dtype=torch.long)
                for r, j in enumerate(batch):
                    n = len(seqs[j])
                    x[r, :n] = torch.tensor(seqs[j])
                    am[r, :n] = 1
                rows = torch.tensor([r for r in range(len(batch)) for _ in range(n_pos)])
                cols = torch.tensor([p for j in batch for p in positions[j]])
                self.hooks.grab_at((rows.to(self.device), cols.to(self.device)))
                try:
                    with torch.no_grad():
                        hs = self._forward(input_ids=x.to(self.device), attention_mask=am.to(self.device),
                                           use_cache=False).last_hidden_state
                        dec = torch.stack([hs[r, at[j]] for r, j in enumerate(batch)])
                        lods = self._tool_logodds(self.head(dec).float()).cpu().numpy()
                except OOM:
                    self.hooks.grab_at(None)
                    self.oom_reset("fwd")
                    if len(batch) == 1:
                        raise
                    continue
                self.calib("fwd", len(batch) * Lm)
                for li, g in enumerate(self.hooks.grabbed()):
                    g = g.view(len(batch), n_pos, H).numpy()
                    for r, j in enumerate(batch):
                        acts[j, :, li] = g[r]
                for r, j in enumerate(batch):
                    lo[j] = lods[r]
                k += len(batch)
        finally:
            self.hooks.grab_at(None)
        assert np.isfinite(acts.astype(np.float32)).all() and (not self.tool_ids or np.isfinite(lo).all())
        return acts, lo

    # ------------------------------------------------------------------ runs
    def extend(self, run, token_ids):
        """Close the current turn (partial moves into ids, as v6 close_turn) and append token_ids (a tool result and the
        next turn header); the next step() reads them."""
        if run.partial:
            run.ids = run.ids + run.partial
            run.partial = []
        run.ids = run.ids + [int(t) for t in token_ids]
        run.gstate = None

    def release(self, run):
        """Free the run's cache (call when a run is finished)."""
        run.kv = None

    def _turn_over(self, r):
        return bool(r.partial) and (r.partial[-1] in self.end_ids or len(r.partial) >= r.turn_cap)


class ReferenceEngine(Engine):
    """v6 generation: chunks with a fresh left-padded cache, per-row generators, v6 batch picking."""

    name = "reference"
    multi_gpu = True                                    # forward passes only need the weights: spread them when there are GPUs
    CHUNK = 2048                                        # max tokens per chunk before the batch is rebuilt (v6)
    REFILL_MIN = 64                                     # a batch is rebuilt early once half its rows are idle (v6)

    def pick_batch(self, runs):
        """The largest group of runs of similar length (from the longest down) whose padded chunk fits the budget (v6),
        among the runs in the longest run's thinking mode (a chunk samples with one mode's settings)."""
        queue = sorted(runs, key=lambda r: len(r.ids) + len(r.partial))
        queue = [r for r in queue if r.think == queue[-1].think]
        if self.hybrid:
            return queue[-1:]                           # no padding into a recurrent state
        B = len(queue)
        while B > 1:
            grp = queue[-B:]
            if B * (max(len(r.ids) + len(r.partial) for r in grp) + self.CHUNK) * self.cost["gen"] <= self.budget:
                break
            B -= 1
        return queue[-B:]

    def step(self, runs, waiting=0):
        """Advance every given run's current turn until it ends (end token or turn cap); returns the runs whose turn
        ended. waiting=0: v6 chunks are looped here until every turn has ended (batches by pick_batch, one thinking
        mode per chunk). waiting > 0 (runs wait elsewhere): one v6 chunk with v6's refill rule; the runs still mid-turn
        keep their tokens in partial and continue in a later call."""
        ended = [r for r in runs if self._turn_over(r)]
        pending = [r for r in runs if not self._turn_over(r)]
        while pending:
            batch = self.pick_batch(pending)
            try:
                done = self.gen_chunk(batch, waiting=len(pending) - len(batch) + waiting)
            except OOM:                                 # the chunk was rolled back; retry smaller
                self.oom_reset("gen")
                if len(batch) == 1:
                    raise
                continue
            for r in done:
                pending.remove(r)
                ended.append(r)
            self._commit_rows(batch)                    # the chunk is committed: rows to a wrapped recording function
            if waiting:
                break
        return ended

    def _pick(self, logits, gens, batch):
        logits = logits.to(self.device)                 # the head may sit on another GPU (device_map auto): the generators are here
        if self.record:
            self._last = torch.log_softmax(logits.double(), -1)
        if self.greedy:
            nxt = logits.argmax(-1)
        else:
            temp, top_p, top_k = self.sampling[batch[0].think]
            nxt = sample_rows(logits, gens, temp, top_p, top_k)
        if self.force:
            self._apply_force(nxt, batch)
        return nxt

    def gen_chunk(self, batch, waiting=0):
        """v6 gen_chunk: continue the current turn of every run in batch (one prefill of ids + partial, then decode)
        until every row's turn has ended, or half the rows are idle while `waiting` runs wait (after REFILL_MIN
        tokens), or CHUNK tokens. Updates partial and gstate; returns the rows whose turn ended or hit its cap.
        Any error rolls the chunk back and is raised."""
        dev, H = self.device, self.hidden
        B = len(batch)
        seqs = [r.ids + r.partial for r in batch]
        Lm = max(map(len, seqs))
        room = [min(self.CHUNK, r.turn_cap - len(r.partial)) for r in batch]
        x = torch.full((B, Lm), self.pad_id, dtype=torch.long)
        am = torch.zeros((B, Lm), dtype=torch.long)
        vec = torch.zeros((B, H), dtype=torch.float32)
        start = torch.full((B,), 10 ** 9, dtype=torch.long)
        for i, (r, sq) in enumerate(zip(batch, seqs)):
            n = len(sq)
            x[i, Lm - n:] = torch.tensor(sq)
            am[i, Lm - n:] = 1
            if r.vec is not None:
                vec[i] = torch.tensor(r.vec)
                start[i] = (Lm - n) + r.p0
        gens = []
        for r in batch:
            g = torch.Generator(device=dev)
            if r.gstate is not None:
                g.set_state(r.gstate)
            else:
                g.manual_seed(turn_seed(r, self.seed))
            gens.append(g)
        steer = self.hooks.steer
        vec_d = vec.to(dev) if any(r.vec is not None for r in batch) else None
        start_d = start.to(dev)
        lens0 = [len(r.partial) for r in batch]
        trace0 = {r.key: len(self.trace.get(r.key, ())) for r in batch}
        got = [0] * B
        try:
            with torch.no_grad():
                am_d = am.to(dev)
                pos = (am_d.cumsum(-1) - 1).clamp(min=0)
                xd = x.to(dev)
                if self.hybrid:                         # B = 1, no padding: the model builds its cache, one prefill
                    steer.set(vec_d, start_d, torch.arange(Lm, device=dev)[None])
                    out = self._forward(input_ids=xd, use_cache=True)
                    cache, hs = out.past_key_values, out.last_hidden_state
                else:
                    from transformers import DynamicCache
                    cache = DynamicCache()
                    for a in range(0, Lm, self.PREFILL):    # prefill in slices: bounded activation memory
                        b = min(Lm, a + self.PREFILL)
                        steer.set(vec_d, start_d, (a + torch.arange(b - a, device=dev))[None].expand(B, -1))
                        hs = self._forward(input_ids=xd[:, a:b], attention_mask=am_d[:, :b], position_ids=pos[:, a:b],
                                           past_key_values=cache, use_cache=True).last_hidden_state
                nxt = self._pick(self.head(hs[:, -1]), gens, batch)
                live = [True] * B
                last = pos[:, -1]
                for step in range(max(room)):
                    for i in range(B):
                        if live[i]:
                            t = int(nxt[i])
                            t = self.end_map.get(t, t)
                            if self.record:
                                self._rec(batch[i], self._last[i])
                            batch[i].partial.append(t)
                            got[i] += 1
                            if t in self.end_ids or got[i] >= room[i]:
                                live[i] = False
                    if not any(live):
                        break
                    if waiting and step + 1 >= self.REFILL_MIN and sum(live) * 2 <= B:
                        break                           # rebuild the batch with waiting runs
                    steer.set(vec_d, start_d, torch.full((B, 1), Lm + step, device=dev))  # padded position read
                    if self.hybrid:
                        out = self._forward(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                        hs = out.last_hidden_state
                    else:
                        lv = torch.tensor(live, device=dev)
                        am_d = torch.cat([am_d, lv.long()[:, None]], 1)
                        last = last + 1
                        hs = self._forward(input_ids=torch.where(lv, nxt, torch.full_like(nxt, self.pad_id))[:, None],
                                           attention_mask=am_d, position_ids=last[:, None], past_key_values=cache,
                                           use_cache=True).last_hidden_state
                    nxt = self._pick(self.head(hs[:, -1]), gens, batch)
                del cache
        except BaseException:
            rollback = getattr(self.record, "rollback", None) if callable(self.record) else None
            for r, n in zip(batch, lens0):              # roll the chunk back (generator states untouched)
                del r.partial[n:]
                if r.key in self.trace:
                    del self.trace[r.key][trace0[r.key]:]
                if rollback is not None:                # a recording function drops the chunk's rows too
                    rollback(r, n)
            raise
        finally:
            steer.clear()
        self.calib("gen", B * (Lm + max(got)))
        ended = []
        for r, g in zip(batch, gens):
            r.gstate = g.get_state()
            if self._turn_over(r):
                ended.append(r)
        return ended
