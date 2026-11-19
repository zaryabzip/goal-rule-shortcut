"""KV storage for the fast engine: preallocated buffers written in place, exact per-run copies, row moves.

A KVBlock holds, per decoder layer, key and value buffers [rows_cap, kv_heads, cols_cap, head_dim]. Row i holds its
tokens in columns [0, lens[i]): rows are right-padded, and the engine masks each row past its own length. A forward
writes its new tokens into the buffers in place (a decode step one column per row at that row's length, a one-row
prefill a slice), so a step copies O(new tokens), not O(context). Buffers grow in large chunks: one copy per growth.

Transactions. Every device allocation a change needs (new buffers, a row copied out, the device length tensor)
happens before anything changes, so an OOM leaves the block as it was. A growth swaps one layer at a time, and each
layer is a valid state on its own: capacity is per layer and invisible to the model, while the committed lengths are
shared. Tokens a forward writes count only after commit(), so a failed forward leaves the block at its last committed
length. Moving a row is an in-place copy (no allocation).

References: a layer points back to its block through a weak reference, so a dropped block frees its tensors at once
(no reference cycle waiting for the garbage collector).

Memory pressure: the engine evicts caches and re-reads those runs later. Parked caches are never offloaded to the CPU
(ruled).
"""

import weakref

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

STATS = {"written": 0, "decode_written": 0, "grown": 0, "growths": 0}   # bytes written (all / decode), grown
ALLOC_HOOK = None                                    # tests: ALLOC_HOOK(tag, layer) before every allocation


def chunk_cols(cols):
    """Column capacity for at least `cols` tokens: grow in large chunks (512 or half again, whichever is more)."""
    return cols + max(512, cols // 2)


def _alloc(tag, layer, shape, dtype, device):
    if ALLOC_HOOK is not None:
        ALLOC_HOOK(tag, layer)
    return torch.zeros(shape, dtype=dtype, device=device)    # zeros: masked columns stay finite (0 * NaN is NaN)


def index_tensor(values, device, tag="lens"):
    """A small long tensor on the device (lengths, row ids, tokens): an allocation like any other (ALLOC_HOOK sees it
    with layer -1)."""
    if ALLOC_HOOK is not None:
        ALLOC_HOOK(tag, -1)
    return torch.tensor(values, dtype=torch.long, device=device)


class BufferLayer(DynamicLayer):
    """One decoder layer's slice of a KVBlock, in the DynamicLayer interface the model calls (update, get_seq_length;
    get_mask_sizes is inherited and uses get_seq_length in transformers 4.57 and 5.x)."""

    def __init__(self, block, k, v):
        super().__init__()
        self._block = weakref.ref(block)                # weak: no block <-> layer cycle
        self.k, self.v = k, v
        self.dtype, self.device = k.dtype, k.device
        self.is_initialized = True
        self.sync()

    @property
    def block(self):
        return self._block()

    def sync(self):
        """keys / values = the committed part, for code that reads them."""
        self.keys = self.k[:self.block.rows, :, :self.block.width]
        self.values = self.v[:self.block.rows, :, :self.block.width]

    def get_seq_length(self, *args, **kwargs):
        return self.block.width

    def update(self, key_states, value_states, *args, **kwargs):
        b = self.block
        B, q = key_states.shape[0], key_states.shape[-2]
        if q == 1:                                      # decode: row r writes at column lens[r]
            rows, cols = b.rows_t[:B], b.lens_t[:B]
            self.k[rows, :, cols] = key_states[:, :, 0]
            self.v[rows, :, cols] = value_states[:, :, 0]
            end = b.width + 1
        else:                                           # prefill: one row, a slice after its tokens
            if B != 1:
                raise ValueError("a multi-token read takes one row")
            n0 = b.lens[0]
            self.k[0, :, n0:n0 + q] = key_states[0]
            self.v[0, :, n0:n0 + q] = value_states[0]
            end = n0 + q
        nbytes = key_states.numel() * key_states.element_size() + value_states.numel() * value_states.element_size()
        STATS["written"] += nbytes
        if q == 1:
            STATS["decode_written"] += nbytes
        return self.k[:B, :, :end], self.v[:B, :, :end]


class KVBlock:
    """Rows of KV in preallocated per-layer buffers; lens[i] committed tokens in row i (columns [0, lens[i]))."""

    def __init__(self, shapes, rows_cap, cols_cap, device, tag="block"):
        """shapes: per layer (kv_heads_k, head_dim_k, kv_heads_v, head_dim_v, dtype)."""
        self.device = device
        self.rows, self.lens, self.width = 0, [], 0
        self.rows_t = index_tensor(list(range(max(rows_cap, 1))), device, tag="rows")
        self.lens_t = index_tensor([], device)
        bufs = []
        for li, (hk, dk, hv, dv, dtype) in enumerate(shapes):
            bufs.append((_alloc(tag, li, (rows_cap, hk, cols_cap, dk), dtype, device),
                         _alloc(tag, li, (rows_cap, hv, cols_cap, dv), dtype, device)))
        self.layers = [BufferLayer(self, k, v) for k, v in bufs]
        self._cache = None

    def release(self):
        """Free the buffers now (the block is unusable after this)."""
        for layer in self.layers:
            layer.k = layer.v = layer.keys = layer.values = None
        self.layers, self._cache = [], None

    # ------------------------------------------------------------------ sizes
    @property
    def rows_cap(self):
        return min(layer.k.shape[0] for layer in self.layers)

    @property
    def cols_cap(self):
        return min(layer.k.shape[2] for layer in self.layers)

    def tokens(self, rows=None, cols=None):
        """Allocated token slots (rows x columns), now or for the given capacity."""
        return (self.rows_cap if rows is None else rows) * (self.cols_cap if cols is None else cols)

    def cache(self):
        """A DynamicCache over this block's layers (the model calls update / get_seq_length on them)."""
        if self._cache is None:
            self._cache = DynamicCache()
            self._cache.layers[:] = self.layers
        return self._cache

    def lens_tensor(self, lens):
        """The device length tensor for a new layout (allocate it before changing anything)."""
        return index_tensor(list(lens), self.device)

    def _apply_lens(self, lens, lens_t):
        """Switch to new committed lengths (no allocation)."""
        self.lens = list(lens)
        self.rows = len(self.lens)
        self.width = max(self.lens, default=0)
        self.lens_t = lens_t
        for layer in self.layers:
            layer.sync()

    def _set_lens(self, lens):
        self._apply_lens(lens, self.lens_tensor(lens))

    def _rows_index(self, rows):
        """Row ids for at least `rows` rows (allocated before a growth swaps anything)."""
        return self.rows_t if self.rows_t.shape[0] >= rows else index_tensor(list(range(rows)), self.device, "rows")

    # ------------------------------------------------------------------ growth (allocate, copy, swap per layer)
    def ensure(self, rows, cols, tag="grow"):
        """At least `rows` rows and `cols` columns of capacity (a layer that grows gets exactly `rows` rows, at least
        the live ones). Per layer: allocate, copy the committed part, swap."""
        if rows <= self.rows_cap and cols <= self.cols_cap:
            return
        rows_t = self._rows_index(max(rows, max(layer.k.shape[0] for layer in self.layers)))
        for li, layer in enumerate(self.layers):
            R, _, C, _ = layer.k.shape
            if rows <= R and cols <= C:
                continue
            R2, C2 = max(rows, self.rows), max(cols, C)  # rows: as asked (callers pass rows_cap to keep it)
            k = _alloc(tag, li, (R2,) + tuple(layer.k.shape[1:2]) + (C2,) + tuple(layer.k.shape[3:]), layer.k.dtype,
                       layer.k.device)
            v = _alloc(tag, li, (R2,) + tuple(layer.v.shape[1:2]) + (C2,) + tuple(layer.v.shape[3:]), layer.v.dtype,
                       layer.v.device)
            k[:self.rows, :, :self.width] = layer.k[:self.rows, :, :self.width]
            v[:self.rows, :, :self.width] = layer.v[:self.rows, :, :self.width]
            STATS["grown"] += 2 * k[:self.rows, :, :self.width].numel() * k.element_size()
            STATS["growths"] += 1
            layer.k, layer.v = k, v
            layer.sync()
        self.rows_t = rows_t

    def resize(self, rows, cols, tag="resize"):
        """Exactly `rows` x `cols` capacity in every layer (at least the live rows and committed columns): allocate,
        copy the committed part, swap, one layer at a time."""
        rows, cols = max(rows, self.rows, 1), max(cols, self.width)
        rows_t = self._rows_index(rows)
        for li, layer in enumerate(self.layers):
            if layer.k.shape[0] == rows and layer.k.shape[2] == cols:
                continue
            k = _alloc(tag, li, (rows,) + tuple(layer.k.shape[1:2]) + (cols,) + tuple(layer.k.shape[3:]),
                       layer.k.dtype, layer.k.device)
            v = _alloc(tag, li, (rows,) + tuple(layer.v.shape[1:2]) + (cols,) + tuple(layer.v.shape[3:]),
                       layer.v.dtype, layer.v.device)
            k[:self.rows, :, :self.width] = layer.k[:self.rows, :, :self.width]
            v[:self.rows, :, :self.width] = layer.v[:self.rows, :, :self.width]
            layer.k, layer.v = k, v
            layer.sync()
        self.rows_t = rows_t

    def compact(self, cols=None, tag="compact"):
        """Shrink to the live rows and `cols` columns (default: the committed ones plus one chunk), where that is
        smaller (frees memory)."""
        rows, cols = max(self.rows, 1), max(self.width, chunk_cols(self.width) if cols is None else cols)
        if self.rows_cap > rows or self.cols_cap > cols:
            self.resize(min(rows, self.rows_cap), min(cols, self.cols_cap), tag)

    # ------------------------------------------------------------------ commits and rows
    def commit(self, q, lens_t=None):
        """The last forward's q tokens per row now count (decode: q = 1 for every row; prefill: one row). lens_t: the
        new device lengths, allocated before the forward (else here, before anything changes)."""
        lens = [n + q for n in self.lens]
        self._apply_lens(lens, self.lens_tensor(lens) if lens_t is None else lens_t)

    def row(self, i):
        """Views of row i's committed KV: per layer (keys, values) [1, heads, lens[i], dim] (no copy)."""
        n = self.lens[i]
        return [(layer.k[i:i + 1, :, :n], layer.v[i:i + 1, :, :n]) for layer in self.layers]

    def clone_row(self, i, tag="leave"):
        """Exact copies of row i's committed KV (all allocations happen before the copies; nothing changes)."""
        n = self.lens[i]
        out = []
        for li, layer in enumerate(self.layers):
            k = _alloc(tag, li, (1,) + tuple(layer.k.shape[1:2]) + (n,) + tuple(layer.k.shape[3:]), layer.k.dtype,
                       layer.k.device)
            v = _alloc(tag, li, (1,) + tuple(layer.v.shape[1:2]) + (n,) + tuple(layer.v.shape[3:]), layer.v.dtype,
                       layer.v.device)
            out.append((k, v))
        for (k, v), layer in zip(out, self.layers):
            k.copy_(layer.k[i:i + 1, :, :n])
            v.copy_(layer.v[i:i + 1, :, :n])
        return out

    def append_row(self, src, n, lens_t=None):
        """Copy n tokens of KV (per layer (keys, values) [1, heads, >= n, dim]) into a new last row. Capacity must be
        there (ensure() first); lens_t: the new device lengths (allocated here first when not given)."""
        if self.rows + 1 > self.rows_cap or n > self.cols_cap:
            raise ValueError("append_row needs capacity: call ensure() first")
        lens = self.lens + [n]
        lens_t = self.lens_tensor(lens) if lens_t is None else lens_t
        i = self.rows
        for layer, (k, v) in zip(self.layers, src):
            layer.k[i, :, :n] = k[0, :, :n]
            layer.v[i, :, :n] = v[0, :, :n]
        self._apply_lens(lens, lens_t)
        return i

    def removed_lens(self, i):
        """The lengths after remove_row(i): the last row takes row i's place."""
        lens = list(self.lens)
        lens[i] = lens[-1]
        lens.pop()
        return lens

    def remove_row(self, i, lens_t=None):
        """Remove row i: the last row moves into its place (in place). lens_t: the new device lengths (allocated here
        first when not given)."""
        lens = self.removed_lens(i)
        lens_t = self.lens_tensor(lens) if lens_t is None else lens_t
        last = self.rows - 1
        if i != last:
            n = self.lens[last]
            for layer in self.layers:
                layer.k[i, :, :n] = layer.k[last, :, :n]
                layer.v[i, :, :n] = layer.v[last, :, :n]
        self._apply_lens(lens, lens_t)
