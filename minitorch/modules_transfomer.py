import numpy as np
from .tensor import tensor, tensor_from_numpy
from .tensor_functions import (zeros, ones)
from .module import Module, Parameter
from .modules_basic import (
    Embedding,
    Dropout,
    LayerNorm1d,
    Linear
)
from .tensor_ops import TensorBackend
from .kv_cache import KVCache, causal_mask_for_step
from .nn import (
    max,
    softmax,
    dropout,
    GELU,
)
from typing import Any, Dict, Optional, Sequence, Tuple
from .rope import latent_rope

datatype = np.float32


class MultiHeadAttention(Module):
    def __init__(self, n_embd: int, n_head: int, causal: bool=False, p_dropout: float=0.1, bias: bool=True, backend: TensorBackend=None, use_rope: bool=False, use_fused_kernel: bool=False):
        super().__init__()
        """Implements Multi-Head Attention as described in "Attention Is All You Need"

        Args:
            n_embd    : Dimensionality of embeddings and hidden states
            n_head    : Number of heads
            p_dropout : Dropout ratio for dropout layer
            causal    : If True, then apply a causal mask during self-attention
            bias      : If True, then apply a bias in Linear layers
            use_rope : use rope

        Attributes:
            q_projection   : Linear layer projecting input to Q matrix
            k_projection   : Linear layer projecting input to K matrix
            v_project      : Linear layer projecting input to V matrix
            out_projection : Linear output projection layer
            dropout        : Dropout layer
        """
        self.backend   = backend
        self.n_embd    = n_embd
        self.n_head    = n_head
        self.causal    = causal
        self.attn_hidden_dim = n_embd // n_head
        self.use_rope = use_rope

        # COPY FROM ASSIGN3_3

        self.use_fused_kernel = use_fused_kernel
        assert n_embd % n_head == 0
        self.q_projection = Linear(n_embd, n_embd, bias=bias, backend=backend)
        self.k_projection = Linear(n_embd, n_embd, bias=bias, backend=backend)
        self.v_projection = Linear(n_embd, n_embd, bias=bias, backend=backend)
        self.out_projection = Linear(n_embd, n_embd, bias=bias, backend=backend)
        self.dropout = Dropout(p_dropout)

        # raise NotImplementedError

    def create_causal_mask(self, bs, nh, seq_len):
        """
        return a 1x1xTxt triangular causal mask for Q @ K^T (which will get broadcasted to BxHxTxT)
        """
        # mask = -np.finfo(datatype).max * np.triu(np.ones((1, 1, seq_len, seq_len), dtype=datatype), 1) # This should be ok, but may be problematic -> the loss will be NaN in Assignment 3 because the mask will not broadcast correctly in the kernel.
        mask = -np.finfo(datatype).max * np.triu(np.ones((bs, nh, seq_len, seq_len), dtype=datatype), 1) # Correct version for Assignment 3.
        return tensor_from_numpy(mask, backend=self.backend)

    def project_to_query_key_value(self, x, start=0):
        """Project x to Q, transpose of K, V for self attention

        Args:
            x: embeddings or hidden states (batch_size x seq_len x n_embd)

        Returns:
            Q   : The Query Matrix (batch_size x num_heads x seq_len x attn_hidden_dim)
            K^T : The Key Matrix Transposed (batch_size x num_heads x attn_hidden_dim x seq_len)
            V   : The Value Matrix (batch_size x num_heads x seq_len x attn_hidden_dim)
        """
        batch_size, seq_len, n_embd = x.shape

        # COPY FROM ASSIGN3_3

        flat_x = x.contiguous().view(batch_size * seq_len, n_embd)

        q = self.q_projection(flat_x).view(
            batch_size, seq_len, self.n_head, self.attn_hidden_dim
        )
        k = self.k_projection(flat_x).view(
            batch_size, seq_len, self.n_head, self.attn_hidden_dim
        )
        v = self.v_projection(flat_x).view(
            batch_size, seq_len, self.n_head, self.attn_hidden_dim
        )

        q = q.permute(0, 2, 1, 3).contiguous()
        if self.use_rope:
            q = latent_rope(q, start)
            k = latent_rope(k.permute(0, 2, 1, 3), start)
            kT = k.permute(0, 1, 3, 2).contiguous()
        else:
            kT = k.permute(0, 2, 3, 1).contiguous()
        v = v.permute(0, 2, 1, 3).contiguous()

        # raise NotImplementedError

        return q, kT, v

    def self_attention(self, q, kT, v):
        """Given q, kT, and v of sizes defined above, return the result of MultiHeadAttention as described in the writeup
        softmax((q @ kT) / sqrt(attn_hidden_dim)) @ V.
        NOTE: We have added support for Batch Matrix Multiplication with 4 dimensions.
        This means given tensors A of shape (a, b, m, n) and B of shape (a, b, n, p),
        A @ B will be of the shape (a, b, m, p). Take a moment to consider why we need it.

        Args:
            q  : Queries Tensor of shape (batch_size x num_heads x seq_len x attn_hidden_dim)
            kT : Keys Tensor of shape (batch_size x num_heads x attn_hidden_dim x seq_len)
            v  : Values Tensor of shape (batch_size x num_heads x seq_len x attn_hidden_dim)

        Returns:
            output : Tensor of shape (batch_size, seq_len, n_embd)
        """
        batch_size, num_head, queries_len, q_dim = q.shape
        _, _, k_dim, _ = kT.shape
        _, _, _, v_dim = v.shape
        assert q_dim == k_dim == v_dim
        result = None

        if not self.use_fused_kernel or kT.shape[-1] > 2048:
            # COPY FROM ASSIGN3_3

            scores = (q @ kT) / (self.attn_hidden_dim ** 0.5)

            if self.causal:
                scores = scores + self.create_causal_mask(
                    batch_size, num_head, queries_len
                )

            attention_weights = self.dropout(softmax(scores, dim=3))
            out = attention_weights @ v

            result = out.permute(0, 2, 1, 3).contiguous().view(
                batch_size, queries_len, self.n_embd
            )

            # raise NotImplementedError
        else:
            # BEGIN ASSIGN4_3

            scores = (q @ kT) / (self.attn_hidden_dim ** 0.5)

            if self.causal:
                scores = scores + self.create_causal_mask(
                    batch_size, num_head, queries_len
                )

            mask = zeros(
                (batch_size, 1, 1, kT.shape[-1]),
                backend=self.backend,
            )

            attention_weights = self.dropout(
                scores.attn_softmax(mask)
            )
            out = attention_weights @ v

            result = out.permute(0, 2, 1, 3).contiguous().view(
                batch_size, queries_len, self.n_embd
            )

            # raise NotImplementedError
            # END ASSIGN4_3

        return result

    def forward(self, x):
        """Computes MultiHeadAttention with causal masking if needed.

        Args:
            x : Tensor of shape (batch_size, seq_len, embedding_dim)

        Returns:
            output : Tensor of shape (batch_size, seq_len, embedding_dim)
        """
        batch_size, seq_len, n_embd = x.shape
        # COPY FROM ASSIGN3_3

        q, kT, v = self.project_to_query_key_value(x)

        out = self.self_attention(q, kT, v)
        out = out.contiguous().view(batch_size * seq_len, n_embd)
        out = self.out_projection(out)

        return self.dropout(out).view(batch_size, seq_len, n_embd)

        # raise NotImplementedError

    # ---------------- KV cache (incremental decoding) ----------------

    def init_cache(self, layer_cache):
        """MHA caches full per-head K and V: 2 * n_head * head_dim floats per token."""
        B, T = layer_cache.batch_size, layer_cache.max_len
        # K is stored already transposed so reading it gives kT directly
        layer_cache.alloc("kT", (B, self.n_head, self.attn_hidden_dim, T), seq_axis=3)
        layer_cache.alloc("v", (B, self.n_head, T, self.attn_hidden_dim), seq_axis=2)

    def step(self, x, layer_cache):
        """Attention for new tokens only, reusing cached K/V of earlier tokens.

        Args:
            x : new hidden states (batch_size, n_new, n_embd), at positions
                [layer_cache.length, layer_cache.length + n_new)
            layer_cache : LayerKVCache for this layer (length is advanced by the caller)

        Returns:
            output : (batch_size, n_new, n_embd)
        """
        batch_size, n_new, n_embd = x.shape
        start = layer_cache.length
        if not layer_cache.has("kT"):
            self.init_cache(layer_cache)

        q, kT_new, v_new = self.project_to_query_key_value(x, start)
        layer_cache.write("kT", kT_new, start)
        layer_cache.write("v", v_new, start)

        kT = layer_cache.read("kT", start + n_new)
        v = layer_cache.read("v", start + n_new)

        out = self.cached_attention(q, kT, v, start)
        out = out.contiguous().view(batch_size * n_new, n_embd)
        out = self.out_projection(out)
        return out.view(batch_size, n_new, n_embd)

    def cached_attention(self, q, kT, v, start):
        """softmax(q @ kT / sqrt(d)) @ v where q has n_new rows and kT/v cover
        all start + n_new positions. Only needs a mask when n_new > 1 (prefill)."""
        batch_size, num_head, n_new, _ = q.shape
        total = kT.shape[-1]

        scores = (q @ kT) / (self.attn_hidden_dim ** 0.5)
        if self.causal and n_new > 1:
            scores = scores + causal_mask_for_step(
                start, n_new, self.backend, batch_size, num_head
            )

        if self.use_fused_kernel and total <= 2048:
            pad_mask = zeros((batch_size, 1, 1, total), backend=self.backend)
            attn = scores.attn_softmax(pad_mask)
        else:
            attn = softmax(scores, dim=3)

        out = attn @ v
        return out.permute(0, 2, 1, 3).contiguous().view(batch_size, n_new, self.n_embd)


class FeedForward(Module):
    def __init__(self, n_embd: int, middle_dim: int=256, p_dropout: float=0.1, bias: bool=True, backend: TensorBackend=None):
        super().__init__()
        """The Feed Forward Module.

        Args:
            n_embd     : in_size of first linear layer and out_size of last linear layer
            middle_dim : out_size of first linear layer and in_size of last linear layer
            p_dropout  : Dropout probability
            bias       : If bias should be applied in linear layers

        Attributes:
            linear_in  : first linear layer
            linear_out : second linear layer
            dropout    : dropout layer
        """
        # COPY FROM ASSIGN3_3

        self.linear_in  = Linear(n_embd, middle_dim, bias=bias, backend=backend)
        self.linear_out = Linear(middle_dim, n_embd, bias=bias, backend=backend)
        self.dropout    = Dropout(p_dropout)

        # raise NotImplementedError

    def forward(self, x):
        """A FFN Module in a Pre-LN Transformer with GELU Activation and dropout.

        Args:
            x : Tensor of shape (batch_size x seq_len x n_embd)

        Returns:
            output : Tensor of shape (batch_size x seq_len x n_embd)
        """
        batch_size, seq_len, n_embd = x.shape

        # COPY FROM ASSIGN3_3

        x = GELU(self.linear_in(x.view(batch_size * seq_len, n_embd)))
        x = self.dropout(self.linear_out(x)).view(batch_size, seq_len, n_embd)

        # raise NotImplementedError

        return x

class TransformerLayer(Module):
    def __init__(self, n_embd: int, n_head: int, p_dropout: float=0.1, ln_eps: float=1e-8, bias: bool=True, backend: TensorBackend=None, use_rope: bool=False, use_fused_kernel: bool=False):
        super().__init__()
        """A Transformer Layer in a Pre-LN Transformer.

        Args:
            n_embd : Dimensionality of embeddings and hidden states
            n_head : Number of heads for MultiHeadAttention
            p_dropout : Dropout ratio for dropout layer
            ln_eps : A value added for numerical stability in LayerNorm
            bias : If bias should be added in linear layers

        Attributes:
            ln_1 : First LayerNorm1d layer before MultiHeadAttention
            ln_2 : Second LayerNorm1d layer after MultiHeadAttention
            attention : MultiHeadAttention layer
            ff : FeedForward layer
        """

        # COPY FROM ASSIGN3_3
        # self.attention
        # self.ff

        self.attention = MultiHeadAttention(
            n_embd=n_embd,
            n_head=n_head,
            causal=True,
            p_dropout=p_dropout,
            bias=bias,
            backend=backend,
            use_rope=use_rope,
            use_fused_kernel=use_fused_kernel,
        )
        self.ff = FeedForward(
            n_embd=n_embd,
            middle_dim=256,
            p_dropout=p_dropout,
            bias=bias,
            backend=backend,
        )

        # raise NotImplementedError

        self.use_fused_kernel = use_fused_kernel
        if not self.use_fused_kernel:
            # COPY FROM ASSIGN3_3
            # self.ln_1
            # self.ln_2

            self.ln_1 = LayerNorm1d(n_embd, eps=ln_eps, backend=backend)
            self.ln_2 = LayerNorm1d(n_embd, eps=ln_eps, backend=backend)

            # raise NotImplementedError
        else:
            # BEGIN ASSIGN4_3

            self.ln_1 = LayerNorm1d(n_embd, eps=ln_eps, backend=backend)
            self.ln_2 = LayerNorm1d(n_embd, eps=ln_eps, backend=backend)

            # raise NotImplementedError
            # END ASSIGN4_3

    def forward(self, x):
        """
        The forward function of a Transformer Layer for a PRENORM Transformer.
        Input: the hidden states from previous layers `x` with shape (batch_size, seq_len, x_dim)
        Ouput: the hidden states after the Transformer Layer `x` with shape (batch_size, seq_len, x_dim)
        """
        batch_size, seq_len, x_dim = x.shape

        if not self.use_fused_kernel:
            # COPY FROM ASSIGN3_3

            normalized = self.ln_1(
                x.contiguous().view(batch_size * seq_len, x_dim)
            ).view(batch_size, seq_len, x_dim)

            x = x + self.attention(normalized)

            normalized = self.ln_2(
                x.contiguous().view(batch_size * seq_len, x_dim)
            ).view(batch_size, seq_len, x_dim)

            return x + self.ff(normalized)

            # raise NotImplementedError
        else:
            # BEGIN ASSIGN4_3

            normalized = x.contiguous().view(
                batch_size * seq_len, x_dim
            ).layernorm(
                self.ln_1.weights.value,
                self.ln_1.bias.value,
            ).view(batch_size, seq_len, x_dim)

            x = x + self.attention(normalized)

            normalized = x.contiguous().view(
                batch_size * seq_len, x_dim
            ).layernorm(
                self.ln_2.weights.value,
                self.ln_2.bias.value,
            ).view(batch_size, seq_len, x_dim)

            return x + self.ff(normalized)

            # raise NotImplementedError
            # END ASSIGN4_3

        return x

    def _norm(self, ln, x):
        """LayerNorm over the last dim of a (batch, seq, dim) tensor, fused or not."""
        batch_size, seq_len, x_dim = x.shape
        flat = x.contiguous().view(batch_size * seq_len, x_dim)
        if self.use_fused_kernel:
            out = flat.layernorm(ln.weights.value, ln.bias.value)
        else:
            out = ln(flat)
        return out.view(batch_size, seq_len, x_dim)

    def step(self, x, layer_cache):
        """Same as forward but only for the new tokens, using the KV cache."""
        x = x + self.attention.step(self._norm(self.ln_1, x), layer_cache)
        return x + self.ff(self._norm(self.ln_2, x))


class DecoderLM(Module):
    def __init__(
        self,
        n_vocab: int,
        n_embd: int,
        n_head: int,
        n_positions: int,
        p_dropout: float=0.1,
        ln_eps: float=1e-8,
        bias: bool=True,
        backend: TensorBackend=None,
        use_fused_kernel: bool=False,
        use_rope: bool=False
    ):
        super().__init__()
        """A Full Decoder-only Pre-LN Transformer with 4 Transformer Layers.

        Args:
            n_vocab : Vocabulary size defines the number of different tokens that can be represented by the input.
            n_embd  :  Dimensionality of the embeddings and hidden states.
            n_head  : Number of attention heads for each attention layer in the Transformer.
            n_positions : The maximum sequence length that this model might ever be used with.
            p_dropout : The dropout ratio for any dropout layer.
            ln_eps : The epsilon to use in the layer normalization layers.
            bias : If linear layers should include a bias.

        Attributes:
            token_embeddings : Embedding layer for tokens.
            position_embeddings : Embedding layer for token positions.
            t_layer_1 : 1st Transformer Layer.
            t_layer_2 : 2nd Transformer Layer.
            t_layer_3 : 3rd Transformer Layer.
            t_layer_4 : 4th Transformer Layer.
            dropout : Dropout layer before first transformer layer.
            ln : LayerNorm layer after last transformer layer.
            lm_head : Linear layer for projection from (*, n_embd) to (*, n_vocab)
        """
        self.backend             = backend
        self.n_embd              = n_embd
        self.n_vocab             = n_vocab
        self.n_positions         = n_positions

        # COPY FROM ASSIGN3_3
        # self.token_embeddings    =
        # self.position_embeddings =
        # self.t_layer_1           =
        # self.t_layer_2           =
        # self.t_layer_3           =
        # self.t_layer_4           =
        # self.dropout             =
        # self.lm_head             =

        self.token_embeddings = Embedding(n_vocab, n_embd, backend=backend)
        if not use_rope:
            self.position_embeddings = Embedding(n_positions, n_embd, backend=backend)
        else:
            self.position_embeddings = None

        self.t_layer_1 = TransformerLayer(
            n_embd, n_head, p_dropout, ln_eps, bias, backend, use_rope=use_rope,
            use_fused_kernel=use_fused_kernel,
        )
        self.t_layer_2 = TransformerLayer(
            n_embd, n_head, p_dropout, ln_eps, bias, backend, use_rope=use_rope,
            use_fused_kernel=use_fused_kernel,
        )
        self.t_layer_3 = TransformerLayer(
            n_embd, n_head, p_dropout, ln_eps, bias, backend, use_rope=use_rope,
            use_fused_kernel=use_fused_kernel,
        )
        self.t_layer_4 = TransformerLayer(
            n_embd, n_head, p_dropout, ln_eps, bias, backend, use_rope=use_rope,
            use_fused_kernel=use_fused_kernel,
        )

        self.dropout = Dropout(p_dropout)
        self.lm_head = Linear(n_embd, n_vocab, bias=bias, backend=backend)

        # raise NotImplementedError

        self.use_fused_kernel = use_fused_kernel
        if not self.use_fused_kernel:
            # COPY FROM ASSIGN3_3
            # self.ln                  =

            self.ln = LayerNorm1d(n_embd, eps=ln_eps, backend=backend)

            # raise NotImplementedError
        else:
            # BEGIN ASSIGN4_3

            self.ln = LayerNorm1d(n_embd, eps=ln_eps, backend=backend)

            # raise NotImplementedError
            # END ASSIGN4_3
    
    def embed_tokens(self, idx, start=0):
        x = self.token_embeddings(idx)
        if self.position_embeddings is not None:
            seq_len = idx.shape[1]
            position_ids = tensor_from_numpy(
                np.arange(start, start + seq_len).reshape(1, seq_len),
                backend=self.backend,
            )
            x = x + self.position_embeddings(position_ids)
        return x

    def forward(self, idx):
        """A Forward pass of a Decoder-only Transformer Language model.
        Args:
            idx: input of shape (batch_size, seq_len)

        Returns:
            logits: logits of shape (batch_size, seq_len, n_vocab)
        """

        batch_size, seq_len = idx.shape
        x = self.dropout(self.embed_tokens(idx))

        if not self.use_fused_kernel:
            # COPY FROM ASSIGN3_3

            x = self.t_layer_1(x)
            x = self.t_layer_2(x)
            x = self.t_layer_3(x)
            x = self.t_layer_4(x)

            x = self.ln(x.contiguous().view(batch_size * seq_len, self.n_embd))
            logits = self.lm_head(x)

            return logits.view(batch_size, seq_len, self.n_vocab)

            # raise NotImplementedError
        else:
            # BEGIN ASSIGN4_3

            x = self.t_layer_1(x)
            x = self.t_layer_2(x)
            x = self.t_layer_3(x)
            x = self.t_layer_4(x)

            x = x.contiguous().view(
                batch_size * seq_len, self.n_embd
            ).layernorm(
                self.ln.weights.value,
                self.ln.bias.value,
            )

            logits = self.lm_head(x)

            return logits.view(batch_size, seq_len, self.n_vocab)

            # raise NotImplementedError
            # END ASSIGN4_3

        return x

    # ---------------- KV cache (incremental decoding) ----------------

    def transformer_layers(self):
        return [self.t_layer_1, self.t_layer_2, self.t_layer_3, self.t_layer_4]

    def init_cache(self, batch_size: int, max_len: int) -> KVCache:
        """Empty cache; each attention layer allocates its own buffers on first step."""
        if self.position_embeddings is not None:
            assert max_len <= self.n_positions, (
                f"max_len={max_len} > n_positions={self.n_positions} (learned position embeddings)"
            )
        return KVCache(len(self.transformer_layers()), batch_size, max_len, self.backend)

    def step(self, idx, cache: KVCache):
        """Run only the new tokens through the model, reading/updating the cache.

        Use it for prefill (idx = whole prompt, empty cache) and for decoding
        (idx = one token per sequence).

        Args:
            idx   : new token ids (batch_size, n_new)
            cache : KVCache from init_cache; its length is advanced by n_new

        Returns:
            logits for the new tokens (batch_size, n_new, n_vocab)
        """
        batch_size, n_new = idx.shape
        x = self.embed_tokens(idx, start=cache.length)
        for layer, layer_cache in zip(self.transformer_layers(), cache.layers):
            x = layer.step(x, layer_cache)
        cache.advance(n_new)

        x = x.contiguous().view(batch_size * n_new, self.n_embd)
        if self.use_fused_kernel:
            x = x.layernorm(self.ln.weights.value, self.ln.bias.value)
        else:
            x = self.ln(x)
        logits = self.lm_head(x)
        return logits.view(batch_size, n_new, self.n_vocab)
