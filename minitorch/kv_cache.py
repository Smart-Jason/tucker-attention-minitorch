"""
KV cache for autoregressive decoding.

The cache doesn't know anything about how a given attention variant works.
Each attention module decides what it wants to store (per-head K/V for MHA,
fewer heads for GQA, latent K/V for Tucker, ...) by calling `alloc` once and
then `write` / `read` every step. The cache just owns the buffers.

Buffers are preallocated numpy arrays of size max_len along the sequence axis,
so appending a token is a slice write instead of a concat that copies the
whole history every step.
"""
from contextlib import contextmanager
from typing import Dict, List, Tuple

import numpy as np

from .tensor import Tensor
from .tensor_functions import tensor_from_numpy

datatype = np.float32


class LayerKVCache:
    """Cache for a single attention layer."""

    def __init__(self, batch_size: int, max_len: int, backend):
        self.batch_size = batch_size
        self.max_len = max_len
        self.backend = backend
        self.length = 0  # number of tokens currently stored
        self._buffers: Dict[str, np.ndarray] = {}
        self._seq_axis: Dict[str, int] = {}

    def alloc(self, name: str, shape: Tuple[int, ...], seq_axis: int) -> None:
        """Allocate a buffer. `shape[seq_axis]` must be max_len."""
        assert shape[seq_axis] == self.max_len, (
            f"buffer {name}: shape[{seq_axis}]={shape[seq_axis]} != max_len={self.max_len}"
        )
        self._buffers[name] = np.zeros(shape, dtype=datatype)
        self._seq_axis[name] = seq_axis

    def has(self, name: str) -> bool:
        return name in self._buffers

    def write(self, name: str, x: Tensor, start: int) -> None:
        """Write x into positions [start, start + n) along the seq axis."""
        buf = self._buffers[name]
        axis = self._seq_axis[name]
        data = x.to_numpy()
        n = data.shape[axis]
        assert start + n <= self.max_len, (
            f"cache overflow: {start} + {n} > max_len={self.max_len}"
        )
        idx = [slice(None)] * buf.ndim
        idx[axis] = slice(start, start + n)
        buf[tuple(idx)] = data

    def read(self, name: str, end: int) -> Tensor:
        """Return positions [0, end) as a (contiguous) minitorch tensor."""
        buf = self._buffers[name]
        axis = self._seq_axis[name]
        idx = [slice(None)] * buf.ndim
        idx[axis] = slice(0, end)
        # tensor_from_numpy flattens in C order but keeps the input strides,
        # so the slice has to be made contiguous first.
        return tensor_from_numpy(np.ascontiguousarray(buf[tuple(idx)]), backend=self.backend)

    def used_bytes(self) -> int:
        """Bytes actually holding tokens (what the paper calls KV cache size)."""
        total = 0
        for name, buf in self._buffers.items():
            per_token = buf.nbytes // buf.shape[self._seq_axis[name]]
            total += per_token * self.length
        return total

    def allocated_bytes(self) -> int:
        return sum(buf.nbytes for buf in self._buffers.values())


class KVCache:
    """One LayerKVCache per transformer layer, plus the shared sequence length."""

    def __init__(self, n_layers: int, batch_size: int, max_len: int, backend):
        self.batch_size = batch_size
        self.max_len = max_len
        self.layers: List[LayerKVCache] = [
            LayerKVCache(batch_size, max_len, backend) for _ in range(n_layers)
        ]

    @property
    def length(self) -> int:
        return self.layers[0].length

    def advance(self, n: int) -> None:
        for layer in self.layers:
            layer.length += n

    def used_bytes(self) -> int:
        return sum(layer.used_bytes() for layer in self.layers)

    def allocated_bytes(self) -> int:
        return sum(layer.allocated_bytes() for layer in self.layers)

    def bytes_per_token(self) -> int:
        """Cache bytes per token summed over layers (batch size included)."""
        total = 0
        for layer in self.layers:
            for name, buf in layer._buffers.items():
                total += buf.nbytes // buf.shape[layer._seq_axis[name]]
        return total


def causal_mask_for_step(start: int, n_new: int, backend, batch_size: int = 1, n_head: int = 1) -> Tensor:
    """Causal mask for n_new queries at positions [start, start + n_new)
    attending to keys at positions [0, start + n_new).

    Query i (absolute pos start + i) may see key j iff j <= start + i.
    Shape (batch_size, n_head, n_new, start + n_new).
    """
    total = start + n_new
    mask = -np.finfo(datatype).max * np.triu(np.ones((n_new, total), dtype=datatype), k=start + 1)
    mask = np.broadcast_to(mask, (batch_size, n_head, n_new, total))
    return tensor_from_numpy(np.ascontiguousarray(mask), backend=backend)


@contextmanager
def inference_mode(model):
    """Turn off autograd tracking and dropout while decoding.

    MiniTorch has no global no_grad switch: an op records history whenever
    any input has history, and Parameters always do. So we temporarily clear
    the parameters' history and put it back afterwards.
    """
    params = model.parameters()
    saved = [p.value.history for p in params]
    was_training = model.training
    for p in params:
        p.value.history = None
    model.eval()
    try:
        yield
    finally:
        for p, h in zip(params, saved):
            p.value.history = h
        if was_training:
            model.train()
