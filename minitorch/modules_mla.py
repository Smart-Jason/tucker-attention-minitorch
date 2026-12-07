"""
Multi-head latent attention (MLA) like in DeepSeek-V2.

Keys and values of every head are up-projections of ONE shared latent:
    c = x W_dkv                (B, T, d_c)       <- the only thing cached
    k_h = c W_uk_h, v_h = c W_uv_h               (d_c -> head dim)

We never build k_h / v_h. Like the DeepSeek inference trick, W_uk is absorbed
into the query and W_uv is applied after the attention-weighted sum:
    score_h = (q_h W_uk_h^T) . c / sqrt(d_h)
    out     = concat_h (P_h c) W_uv_h  ->  out projection
Training and decoding use the same code path, so the cached step is exactly
the full forward restricted to the new tokens.

In Tucker terms this is ranks (H, d, d_c) for both the pre- and post-softmax
tensors with U3 = U3~ (keys and values share the latent), which is why the
cache is d_c floats per token instead of r3 + s3.
"""
from math import sqrt

import numpy as np

from .module import Module, Parameter
from .modules_basic import Dropout, Linear
from .tensor import Tensor
from .tensor_functions import tensor_from_numpy
from .tensor_ops import TensorBackend
from .kv_cache import LayerKVCache, causal_mask_for_step
from .nn import softmax
from .rope import latent_rope

__all__ = ["MultiHeadLatentAttention"]


class MultiHeadLatentAttention(Module):

    def __init__(
        self, n_embd: int, n_head: int, d_c: int,
        causal: bool = True, p_dropout: float = 0.1, bias: bool = True,
        backend: TensorBackend | None = None, use_rope: bool=False, use_fused_kernel: bool = False,
    ) -> None:
        super().__init__()
        assert n_embd % n_head == 0 and d_c > 0

        self.n_embd = n_embd
        self.n_head = n_head
        self.d_c = d_c
        self.attn_hidden_dim = n_embd // n_head
        self.causal = causal
        self.backend = backend
        self.use_fused_kernel = use_fused_kernel
        self.use_rope = use_rope
        
        # query and output projections are the same as MHA (bias like MHA)
        self.q_projection = Linear(n_embd, n_embd, bias=bias, backend=backend)
        self.out_projection = Linear(n_embd, n_embd, bias=bias, backend=backend)

        # down projection to the shared latent, no bias (DeepSeek doesn't use one either)
        self.kv_down = Linear(n_embd, d_c, bias=False, backend=backend)

        # up projections, (d_c, H * d_h). std 1/sqrt(d_c) so k = c W_uk has the same
        # variance as MHA's k = x W_k at init. with the Linear init (uniform 1/sqrt(d_c))
        # keys/values start 3x smaller in variance than MHA's
        def up(*shape):
            data = (np.random.randn(*shape) / sqrt(shape[0])).astype(np.float32)
            return Parameter(tensor_from_numpy(data, backend=backend))

        self.k_up = up(d_c, n_embd)
        self.v_up = up(d_c, n_embd)

        self.dropout = Dropout(p_dropout)

    # ---------------- pieces ----------------

    def _latent(self, x: Tensor) -> Tensor:
        """c = x W_dkv, (B, T, d_c)"""
        B, T, D = x.shape
        return self.kv_down(x.contiguous().view(B * T, D)).view(B, T, self.d_c)

    def _absorbed_queries(self, x: Tensor) -> Tensor:
        """q_h W_uk_h^T for every head, (B, H, T, d_c)"""
        B, T, D = x.shape
        H, dh, dc = self.n_head, self.attn_hidden_dim, self.d_c

        q = self.q_projection(x.contiguous().view(B * T, D))           # (BT, H*dh)
        q = q.view(B * T, H, dh).permute(1, 0, 2).contiguous()          # (H, BT, dh)
        wk_t = self.k_up.value.view(dc, H, dh).permute(1, 2, 0).contiguous()  # (H, dh, dc)
        qa = q @ wk_t                                                    # (H, BT, dc)
        return qa.view(H, B, T, dc).permute(1, 0, 2, 3).contiguous()

    def _attention(self, Q: Tensor, C: Tensor, start: int = 0) -> Tensor:
        """
        Q: (B, H, Tq, d_c) absorbed queries, C: (B, Tk, d_c) latents.
        start is the absolute position of the first query.
        """
        B, H, Tq, dc = Q.shape
        Tk = C.shape[1]
        dh = self.attn_hidden_dim

        K = C
        if self.use_rope:
            Q = latent_rope(Q, start)
            K = latent_rope(C)

        # all heads score against the same latent rows, so fold heads into the query dim
        scores = (Q.contiguous().view(B, H * Tq, dc) @ K.permute(0, 2, 1).contiguous())
        scores = scores.view(B, H, Tq, Tk) / sqrt(dh)

        # single-token decoding sees every cached position, no mask needed
        if self.causal and Tq > 1:
            scores = scores + causal_mask_for_step(start, Tq, self.backend, batch_size=B, n_head=H)

        if self.use_fused_kernel and Tk <= 2048:  # fused softmax kernel limit
            pad = tensor_from_numpy(np.zeros((B, 1, 1, Tk), dtype=np.float32), backend=self.backend)
            P = scores.attn_softmax(pad)
        else:
            P = softmax(scores, dim=3)
        P = self.dropout(P)

        # weighted sum of latents, then per-head value up projection
        A = (P.contiguous().view(B, H * Tq, Tk) @ C.contiguous()).view(B, H, Tq, dc)
        A = A.permute(1, 0, 2, 3).contiguous().view(H, B * Tq, dc)
        wv = self.v_up.value.view(dc, H, dh).permute(1, 0, 2).contiguous()   # (H, dc, dh)
        O = (A @ wv).view(H, B, Tq, dh).permute(1, 2, 0, 3).contiguous()      # (B, Tq, H, dh)

        out = self.out_projection(O.view(B * Tq, self.n_embd))
        return self.dropout(out).view(B, Tq, self.n_embd)

    # ---------------- module API ----------------

    def forward(self, x: Tensor) -> Tensor:
        return self._attention(self._absorbed_queries(x), self._latent(x))

    def init_cache(self, layer_cache: LayerKVCache) -> None:
        """only the shared latent is cached: d_c floats per token"""
        layer_cache.alloc("c", (layer_cache.batch_size, layer_cache.max_len, self.d_c), seq_axis=1)

    def step(self, x: Tensor, layer_cache: LayerKVCache) -> Tensor:
        """attention for the new tokens only; the caller advances the cache length"""
        if not layer_cache.has("c"):
            self.init_cache(layer_cache)
        start = layer_cache.length
        layer_cache.write("c", self._latent(x), start)
        C = layer_cache.read("c", start + x.shape[1])
        return self._attention(self._absorbed_queries(x), C, start=start)
