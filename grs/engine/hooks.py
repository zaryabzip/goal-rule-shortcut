"""Forward hooks on decoder layers: steering (adds a vector) and reading (copies hidden states).

Steering semantics (frozen, v6 steer_hook): add vec[b] to the output of decoder layer index L-1 (HF hidden state L) at
every absolute position >= p0[b] of row b, in prefill and in decode. The engine sets, before each forward, the
absolute position of every input token (pos[b, t]); pad tokens may get the vector too, which changes nothing because
pads are masked.
"""


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


def _replace(output, h):
    return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h


class SteerHook:
    """Adds vec[b] at positions pos[b, t] >= p0[b]; inactive while vec is None."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.vec = self.p0 = self.pos = None

    def set(self, vec, p0, pos):
        """vec [B, H] (or None: no steering), p0 [B] and pos [B, T] long tensors on the engine's device (moved to the
        layer's device in the hook when the model is spread over several GPUs)."""
        self.vec, self.p0, self.pos = vec, p0, pos

    def __call__(self, module, inputs, output):
        if self.vec is None:
            return output
        h = _hidden(output)
        on = (self.pos >= self.p0[:, None]).to(device=h.device, dtype=h.dtype)[..., None]
        return _replace(output, h + on * self.vec.to(device=h.device, dtype=h.dtype)[:, None, :])


class GrabHook:
    """Copies h[rows, cols] (float32, on the CPU) of each forward while `where` is set (v6 grab_hook)."""

    def __init__(self):
        self.where = None
        self.out = None

    def __call__(self, module, inputs, output):
        if self.where is not None:
            rows, cols = self.where
            h = _hidden(output)                         # on this layer's device (device_map auto: not always the engine's)
            self.out = h[rows.to(h.device), cols.to(h.device)].float().cpu()
        return output


class Hooks:
    """One steering hook and one read hook per read layer, registered on the given decoder layers (steering first, so
    a read at the same layer sees the steered output, as in v6)."""

    def __init__(self, layers, steer_index, read_indices):
        self.steer = SteerHook()
        self.grabs = [GrabHook() for _ in read_indices]
        self._handles = [layers[steer_index].register_forward_hook(self.steer)]
        self._handles += [layers[i].register_forward_hook(g) for i, g in zip(read_indices, self.grabs)]

    def grab_at(self, where):
        """Read h[rows, cols] at every read layer in the next forwards; None stops reading."""
        for g in self.grabs:
            g.where, g.out = where, None

    def grabbed(self):
        return [g.out for g in self.grabs]

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []
