from math import sqrt
import numpy as np
from numpy import ndarray

from .module import Module, Parameter
from .modules_basic import Dropout
from .tensor import Tensor
from .tensor_ops import TensorBackend
from .tensor_functions import tensor_from_numpy
from .kv_cache import LayerKVCache, causal_mask_for_step
from .nn import softmax
from .rope import latent_rope

__all__ = ["TuckerAttention"]

TuckerRanks = tuple[int, int, int]

# -------------------------------------------------------------

class TuckerAttention(Module):

    def __init__(
        self, n_embd: int, n_head: int,
        ranks: TuckerRanks = (8, 32, 32),
        ranks_post: TuckerRanks | None = None,
        causal: bool = True, p_dropout: float = 0.1,
        bias: bool = False, backend: TensorBackend | None = None,
        use_fused_kernel: bool = False,
        use_latent_rope: bool = False,
        use_fused_decode: bool | None = None
    ) -> None:

        super().__init__()
        assert n_embd % n_head == 0
        assert all(r > 0 for r in ranks)

        self.n_embd: int = n_embd
        self.n_head: int = n_head
        self.attn_hidden_dim: int = n_embd // n_head
        self.backend: TensorBackend | None = backend
        self.causal: bool = causal
        self.use_fused_kernel: bool = use_fused_kernel

        self.use_fused_decode: bool = \
            use_fused_kernel if use_fused_decode is None else use_fused_decode

        self.ranks: TuckerRanks = ranks
        self.ranks_post: TuckerRanks = ranks if ranks_post is None else ranks_post

        assert all(r > 0 for r in self.ranks_post)

        self.r1, self.r2, self.r3 = self.ranks
        self.use_latent_rope: bool = use_latent_rope
        if self.use_latent_rope:
            assert self.r3 % 2 == 0, "latent RoPE requires an even key rank"
        self.s1, self.s2, self.s3 = self.ranks_post
        self.dropout: Dropout = Dropout(p_dropout)

        def make_parameter(*shape: int) -> Parameter:
            data: ndarray = (
                np.random.randn(*shape) / sqrt(shape[0])
            ).astype(np.float32)
            return Parameter(tensor_from_numpy(data, backend = backend))

        def make_core(*shape: int) -> Parameter:
            # scale the core so the implied per-head W = U2 G_i U3^T has the same
            # variance as Wq_i Wk_i^T in MHA (Linear init U(-1/sqrt(d), 1/sqrt(d))).
            # with std 1/sqrt(r1) the scores at (8,64,64) start ~12x larger than
            # MHA's, softmax saturates and training gets stuck (val loss 4.74 vs 3.52 in a quick pytorch check)
            a, b, c = shape
            data: ndarray = (
                np.random.randn(*shape) * sqrt(n_embd / (9 * a * b * c))
            ).astype(np.float32)
            return Parameter(tensor_from_numpy(data, backend = backend))

        # pre-softmax Tucker factors and core
        self.U1: Parameter = make_parameter(n_head, self.r1)
        self.U2: Parameter = make_parameter(n_embd, self.r2)
        self.U3: Parameter = make_parameter(n_embd, self.r3)
        self.C: Parameter = make_core(self.r1, self.r2, self.r3)

        # post-softmax Tucker factors and core
        self.U1t: Parameter = make_parameter(n_head, self.s1)
        self.U2t: Parameter = make_parameter(n_embd, self.s2)
        self.U3t: Parameter = make_parameter(n_embd, self.s3)
        self.Ct: Parameter = make_core(self.s1, self.s2, self.s3)

        # optional output bias (the only bias, same place as MHA's out projection bias)
        self.out_bias: Parameter | None = Parameter(tensor_from_numpy(
            np.zeros(n_embd, dtype = np.float32), backend = backend
        )) if bias else None

    def load_tucker_factors(self, factors: dict[str, ndarray]) -> None:
        '''
        loads externally supplied Tucker factors, primarily for correctness testing
        '''
        names: tuple[str, ...] = ("U1", "U2", "U3", "C", "U1t", "U2t", "U3t", "Ct")
        for name in names:
            param: Parameter = getattr(self, name)
            data: ndarray = np.ascontiguousarray(factors[name], dtype = np.float32)
            assert data.shape == param.value.shape
            param.update(tensor_from_numpy(data, backend = self.backend))

    def _project(self, x: Tensor, weight: Tensor) -> Tensor:
        B, T, D = x.shape
        projected: Tensor = x.contiguous().view(B * T, D) @ weight
        return projected.view(B, T, weight.shape[1])

    def _project_kv(self, x: Tensor) -> tuple[Tensor, Tensor]:
        '''
        computes shared latent keys and values, without expanding the head dimension

        K: (B, T, r3)
        V: (B, T, s3)
        '''
        K: Tensor = self._project(x, self.U3.value)
        V: Tensor = self._project(x, self.U3t.value)
        return (K, V)

    def _project_queries(self, x: Tensor) -> Tensor:
        '''
        computes head-specific queries in the latent key space

        x: (B, T, D)
        Q: (B, H, T, r3)
        '''

        B, T, D = x.shape
        H: int = self.n_head

        # contract the head mode of the pre-softmax Tucker core
        C_flat: Tensor = self.C.value.contiguous().view(self.r1, self.r2 * self.r3)
        G: Tensor = (self.U1.value @ C_flat).view(H, self.r2, self.r3)

        # project x into the shared query latent space
        q: Tensor = x.contiguous().view(B * T, D) @ self.U2.value

        # arrange G so all head-specific queries can be computed with one matmul
        G_flat: Tensor = \
            G.permute(1, 0, 2).contiguous().view(self.r2, H * self.r3)

        Q: Tensor = (q @ G_flat).view(B, T, H, self.r3)
        return Q.permute(0, 2, 1, 3).contiguous()

    def _attention(
        self, Q: Tensor, K: Tensor, V: Tensor, start: int = 0
    ) -> Tensor:
        '''
        computes attention between head-specific queries and shared latent keys
        and values. start is the absolute position of the first query

        Q: (B, H, Tq, r3)
        K: (B, Tk, r3)
        V: (B, Tk, s3)
        '''

        B, H, Tq, R = Q.shape
        Tk: int = K.shape[1]

        # fold the head dimension into the query dimension to avoid duplicating K
        Q_flat: Tensor = Q.contiguous().view(B, H * Tq, R)
        K_transposed: Tensor = K.permute(0, 2, 1).contiguous()

        scores: Tensor = \
            (Q_flat @ K_transposed).view(B, H, Tq, Tk) / sqrt(self.attn_hidden_dim)

        # for single-token decoding, all cached positions are already visible
        if self.causal and Tq > 1:
            mask: Tensor = causal_mask_for_step(
                start, Tq, self.backend,
                batch_size = B, n_head = H
            )
            scores = scores + mask

        # the existing fused CUDA softmax supports at most 2048 keys
        P: Tensor
        if self.use_fused_kernel and Tk <= 2048:
            padding_mask: Tensor = tensor_from_numpy(
                np.zeros((B, 1, 1, Tk), dtype = np.float32),
                backend = self.backend
            )
            P = scores.attn_softmax(padding_mask)
        else:
            P = softmax(scores, dim = 3)

        P = self.dropout(P)

        # aggregate latent values without duplicating V across heads
        P_flat: Tensor = P.contiguous().view(B, H * Tq, Tk)
        A: Tensor = (P_flat @ V.contiguous()).view(B, H, Tq, self.s3)

        return self._output_projection(A)

    def _output_projection(self, A: Tensor) -> Tensor:
        '''
        performs the post-softmax Tucker contraction and maps the result back
        to the original embedding space

        A: (B, H, T, s3)
        output: (B, T, D)
        '''

        B, H, T, S = A.shape

        # contract the head mode of the post-softmax Tucker core
        Ct_flat: Tensor = self.Ct.value.contiguous().view(self.s1, self.s2 * self.s3)
        Gt: Tensor = (self.U1t.value @ Ct_flat).view(H, self.s2, self.s3)

        # combine the head and value-latent dimensions for the contraction
        A_flat: Tensor = \
            A.permute(0, 2, 1, 3).contiguous().view(B * T, H * S)
        Gt_flat: Tensor = \
            Gt.permute(0, 2, 1).contiguous().view(H * S, self.s2)

        # sum the contributions of all heads in the output latent space
        out: Tensor = A_flat @ Gt_flat

        # project back to the original embedding dimension
        out = out @ self.U2t.value.permute(1, 0).contiguous()
        if self.out_bias is not None:
            out = out + self.out_bias.value

        # output dropout, same as MHA
        return self.dropout(out).view(B, T, self.n_embd)

    def forward(self, x: Tensor) -> Tensor:
        Q: Tensor = self._project_queries(x)
        K, V = self._project_kv(x)

        if self.use_latent_rope:
            Q = latent_rope(Q)
            K = latent_rope(K)

        return self._attention(Q, K, V)

    def init_cache(self, layer_cache: LayerKVCache) -> None:
        '''
        allocates compressed key and value buffers for this attention layer
        '''
        B: int = layer_cache.batch_size
        T: int = layer_cache.max_len
        layer_cache.alloc("k", (B, T, self.r3), seq_axis = 1)
        layer_cache.alloc("v", (B, T, self.s3), seq_axis = 1)

    def _can_use_fused_decode(self, Q: Tensor) -> bool:
        return (
            self.use_fused_decode and
            not self.training and
            not Q.requires_grad() and 
            Q.shape[2] == 1 and
            0 < self.r3 <= 128 and
            0 < self.s3 <= 128 and
            Q.backend.tucker_decode is not None
        )

    def step(self, x: Tensor, layer_cache: LayerKVCache) -> Tensor:
        '''
        computes attention for new tokens using previously cached latent keys
        and values. the caller is responsible for advancing the cache length

        uses the fused CUDA decode kernel for single-token inference when
        supported, otherwise falls back to the ordinary attention computation
        '''

        if not layer_cache.has("k"):
            self.init_cache(layer_cache)

        start: int = layer_cache.length
        end: int = start + x.shape[1]

        # only project newly received tokens
        Q: Tensor = self._project_queries(x)
        K_new, V_new = self._project_kv(x)

        # rotate new queries and keys using their absolute token positions
        if self.use_latent_rope:
            Q = latent_rope(Q, start = start)
            K_new = latent_rope(K_new, start = start)

        # cache already rotated keys and unrotated values
        layer_cache.write("k", K_new, start)
        layer_cache.write("v", V_new, start)

        K: Tensor = layer_cache.read("k", end)
        V: Tensor = layer_cache.read("v", end)

        # fuse scaled dot product, softmax and value aggregation
        if self._can_use_fused_decode(Q):
            scale: float = 1 / sqrt(self.attn_hidden_dim)
            assert Q.backend.tucker_decode is not None
            A: Tensor = Q.backend.tucker_decode(Q, K, V, scale)
            return self._output_projection(A)

        # ordinary attention for prefill, CPU execution or unsupported ranks
        return self._attention(Q, K, V, start = start)