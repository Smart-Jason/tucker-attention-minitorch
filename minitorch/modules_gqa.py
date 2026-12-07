# Copy of modules_transformer.py, but with our own GQA implementation

import numpy as np
from .tensor import tensor, tensor_from_numpy
from .tensor_functions import (Function, tensor, tensor_from_numpy, zeros, ones)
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

class GroupedQueryAttention(Module): 
    def __init__(self, 
                 n_embd: int, 
                 n_head: int, 
                 n_kv: int, 
                 causal: bool=False, 
                 p_dropout: float=0.1, 
                 bias: bool=True, 
                 backend: TensorBackend=None, 
                 use_rope: bool=False,
                 use_fused_kernel: bool=False):
        super().__init__()
        """
        Args:
            n_embd    : Dimensionality of embeddings and hidden states
            n_head    : Number of heads
            n_kv : Number of key/value slices we split into
            p_dropout : Dropout ratio for dropout layer
            causal    : If True, then apply a causal mask during self-attention
            bias      : If True, then apply a bias in Linear layers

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
        self.n_kv = n_kv
        self.causal    = causal
        self.attn_hidden_dim = n_embd // n_head
        self.kv_group_amt = n_head // n_kv # nmber of key/value groups that share a head

        # COPY FROM ASSIGN3_3

        # Lets have some sanity base checks: 
        assert n_embd % n_head == 0 # Hidden dim not divisible by # heads
        assert n_head % n_kv == 0 # n_head not divisible by n_kv
        assert n_head > 0
        assert n_kv > 0

        self.use_fused_kernel = use_fused_kernel
        self.use_rope = use_rope
        self.q_projection = Linear(n_embd, n_embd, bias=bias, backend=backend)
        self.k_projection = Linear(n_embd, n_kv * self.attn_hidden_dim, bias=bias, backend=backend)
        self.v_projection = Linear(n_embd, n_kv * self.attn_hidden_dim, bias=bias, backend=backend)
        self.out_projection = Linear(n_embd, n_embd, bias=bias, backend=backend)
        self.dropout = Dropout(p_dropout)


    def create_causal_mask(self, bs, nh, seq_len): # Stays the same
        """
        return a 1x1xTxt triangular causal mask for Q @ K^T (which will get broadcasted to BxHxTxT)
        """
        # mask = -np.finfo(datatype).max * np.triu(np.ones((1, 1, seq_len, seq_len), dtype=datatype), 1) # This should be ok, but may be problematic -> the loss will be NaN in Assignment 3 because the mask will not broadcast correctly in the kernel.
        mask = -np.finfo(datatype).max * np.triu(np.ones((bs, nh, seq_len, seq_len), dtype=datatype), 1) # Correct version for Assignment 3.
        return tensor_from_numpy(mask, backend=self.backend)

    def project_to_query_key_value(self, x, start=0):
        batch_size, seq_len, n_embd = x.shape

        # COPY FROM ASSIGN3_3

        flat_x = x.contiguous().view(batch_size * seq_len, n_embd)

        q = self.q_projection(flat_x).view(
            batch_size, seq_len, self.n_head, self.attn_hidden_dim
        )
        k = self.k_projection(flat_x).view(
            batch_size, seq_len, self.n_kv, self.attn_hidden_dim
        )
        v = self.v_projection(flat_x).view(
            batch_size, seq_len, self.n_kv, self.attn_hidden_dim
        )

        q = q.permute(0, 2, 1, 3).contiguous() # (batch, head, token, embedding // # heads)
        if self.use_rope:
            q = latent_rope(q, start)
            k = latent_rope(k.permute(0, 2, 1, 3), start) # (batch, kv head, token, embedding // # heads)
            kT = k.permute(0, 1, 3, 2).contiguous()
        else:
            kT = k.permute(0, 2, 3, 1).contiguous() # (batch, kv head, embedding // # heads, each token)
        v = v.permute(0, 2, 1, 3).contiguous() # (batch, kv head, embedding // # heads, each token)

        return q, kT, v

    def qKT_fold(self, q, kT): 
        """
        Helper function for self attn and cached attn()
        For the part inside the softmax() of calculating attention, we need to specifically make sure that multiple query heads are attending to the same key/value groups

        Args:
            q  : Queries Tensor of shape (batch_size x num_heads x seq_len x attn_hidden_dim)
            kT : Keys Tensor of shape (batch_size x # kv groups x attn_hidden_dim x each token)

        Returns:
            output : Tensor of shape (batch_size, seq_len, n_embd)
        """
        batch_size, num_head, queries_len, q_dim = q.shape
        
        # what we wanna do is stack queries together into one matrix and multiply by the same kT that they are supposed to use
        reorg_q = q.contiguous().view(batch_size, self.n_kv, self.kv_group_amt * queries_len, q_dim)
        
        # do the multiply, and re-split the resulting matrices
        scores = (reorg_q @ kT).view(batch_size, self.n_head, queries_len, kT.shape[-1])
        
        # do the division as well 
        return scores / (self.attn_hidden_dim ** 0.5)
    
    def smV_fold(self, attention_weights, v): 
        """
        Helper function for softmax() result times Value. Same idea as qkT fold
        For calculating attention, we need to specifically make sure that multiple query heads are attending to the same key/value groups

        Args:
            attention_weights : softmax(qKT/sqrt(d_h) + M) (batch_size x n_heads x queries_len x k_dim)
            v : values (batch_size x # kv groups x len x attn_hidden_dim)

        Returns:
            output : Tensor of shape (batch_size, queries_len, n_embd)
        """
        batch_size, num_head, queries_len, k_dim = attention_weights.shape
        
        # what we wanna do is stack attenion weights together into one matrix and multiply by the same kT that they are supposed to use
        reorg_aw = attention_weights.contiguous().view(batch_size, self.n_kv, self.kv_group_amt * queries_len, k_dim)
        
        # do the multiply, and re-split the resulting matrices
        scores = (reorg_aw @ v).view(batch_size, self.n_head, queries_len, self.attn_hidden_dim)
        
        # combine all heads, get the output matrix of attention layer. 
        return scores.permute(0, 2, 1, 3).contiguous().view(batch_size, queries_len, self.n_embd)   


    def self_attention(self, q, kT, v):
        """Given q, kT, and v of sizes defined above, return the result of MultiHeadAttention as described in the writeup
        softmax((q @ kT) / sqrt(attn_hidden_dim)) @ V.
        NOTE: We have added support for Batch Matrix Multiplication with 4 dimensions.
        This means given tensors A of shape (a, b, m, n) and B of shape (a, b, n, p),
        A @ B will be of the shape (a, b, m, p). Take a moment to consider why we need it.

        Args:
            q  : Queries Tensor of shape (batch_size x num_heads x seq_len x attn_hidden_dim)
            kT : Keys Tensor of shape (batch_size x num kv groups x attn_hidden_dim x seq_len)
            v  : Values Tensor of shape (batch_size x num kv groups x seq_len x attn_hidden_dim)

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

            scores = self.qKT_fold(q, kT)

            if self.causal:
                scores = scores + self.create_causal_mask(
                    batch_size, num_head, queries_len
                )

            attention_weights = self.dropout(softmax(scores, dim=3))
            result = self.smV_fold(attention_weights, v)
        else:
            # BEGIN ASSIGN4_3

            scores = self.qKT_fold(q, kT)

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
            result = self.smV_fold(attention_weights, v)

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
        layer_cache.alloc("kT", (B, self.n_kv, self.attn_hidden_dim, T), seq_axis=3)
        layer_cache.alloc("v", (B, self.n_kv, T, self.attn_hidden_dim), seq_axis=2)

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

        scores = self.qKT_fold(q, kT)
        if self.causal and n_new > 1:
            scores = scores + causal_mask_for_step(
                start, n_new, self.backend, batch_size, num_head
            )

        if self.use_fused_kernel and total <= 2048:
            pad_mask = zeros((batch_size, 1, 1, total), backend=self.backend)
            attn = scores.attn_softmax(pad_mask)
        else:
            attn = softmax(scores, dim=3)

        return self.smV_fold(attn, v)

