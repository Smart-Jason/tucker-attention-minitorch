"""
Plain numpy reference for Tucker attention (Klein et al. 2026), written straight
from the paper's equations. Used as ground truth in the tests, not for speed.

Notation (paper Sec. 2):
  pre-softmax tensor   W  = C  x1 U1  x2 U2  x3 U3      (head, query, key)
  post-softmax tensor  W~ = C~ x1 U1~ x2 U2~ x3 U3~     (head, output, value)
  C  in R^{r1 x r2 x r3},  U1 in R^{H x r1}, U2 in R^{d x r2}, U3 in R^{d x r3}

Forward for X (N x d), per head i:
  Q^_i   = (X U2) G_i            G = C x1 U1, shape (H, r2, r3)
  K      = X U3                  (N, r3)   <- cached, shared by all heads
  P_i    = softmax(Q^_i K^T / sqrt(d_h) + causal mask)
  V      = X U3~                 (N, r3~)  <- cached, shared by all heads
  out    = sum_i (P_i V) G~_i^T U2~^T          G~ = C~ x1 U1~, shape (H, r2~, r3~)

MHA weights in MiniTorch layout (x @ W, head i = columns i*d_h:(i+1)*d_h of
W_q/W_k/W_v and rows i*d_h:(i+1)*d_h of W_o) can be turned into exact Tucker
factors with tucker_from_mha / tucker_from_gqa, which is how we check that
MHA / GQA / MQA are special cases.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class TuckerFactors:
    U1: np.ndarray   # (H, r1)
    U2: np.ndarray   # (d, r2)    query
    U3: np.ndarray   # (d, r3)    key
    C: np.ndarray    # (r1, r2, r3)
    U1t: np.ndarray  # (H, r1~)
    U2t: np.ndarray  # (d, r2~)   output
    U3t: np.ndarray  # (d, r3~)   value
    Ct: np.ndarray   # (r1~, r2~, r3~)

    @property
    def n_head(self) -> int:
        return self.U1.shape[0]

    @property
    def ranks(self) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        return self.C.shape, self.Ct.shape

    def n_params(self) -> int:
        return int(sum(a.size for a in (self.U1, self.U2, self.U3, self.C,
                                         self.U1t, self.U2t, self.U3t, self.Ct)))

    def cache_floats_per_token(self) -> int:
        """K latent (r3) + V latent (r3~), per layer per sequence."""
        return self.U3.shape[1] + self.U3t.shape[1]


def random_factors(n_embd: int, n_head: int, ranks=(8, 32, 32), ranks_post=None,
                   seed: int = 0, scale: float = 1.0) -> TuckerFactors:
    rng = np.random.default_rng(seed)
    r1, r2, r3 = ranks
    s1, s2, s3 = ranks_post or ranks

    def g(*shape):
        return (rng.standard_normal(shape) * scale / np.sqrt(shape[0])).astype(np.float64)

    return TuckerFactors(
        U1=g(n_head, r1), U2=g(n_embd, r2), U3=g(n_embd, r3), C=g(r1, r2, r3),
        U1t=g(n_head, s1), U2t=g(n_embd, s2), U3t=g(n_embd, s3), Ct=g(s1, s2, s3),
    )


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _causal_mask(n_new: int, total: int, start: int) -> np.ndarray:
    # query at absolute position start + i may see keys j <= start + i
    return np.where(np.triu(np.ones((n_new, total)), k=start + 1) > 0, -np.inf, 0.0)


def tucker_attention_cached(x_new: np.ndarray, f: TuckerFactors, K_prev: np.ndarray,
                            V_prev: np.ndarray, d_head: int, causal: bool = True):
    """Attention for new tokens given the cached latents of earlier tokens.

    x_new  : (B, n, d)      K_prev : (B, T, r3)      V_prev : (B, T, r3~)
    returns (out (B, n, d), K (B, T + n, r3), V (B, T + n, r3~))
    """
    start = K_prev.shape[1]
    K = np.concatenate([K_prev, x_new @ f.U3], axis=1)
    V = np.concatenate([V_prev, x_new @ f.U3t], axis=1)

    G = np.einsum("pqr,ip->iqr", f.C, f.U1)        # (H, r2, r3)
    Gt = np.einsum("pqr,ip->iqr", f.Ct, f.U1t)     # (H, r2~, r3~)

    Qh = np.einsum("bnq,iqr->binr", x_new @ f.U2, G)            # (B, H, n, r3)
    scores = np.einsum("binr,btr->bint", Qh, K) / np.sqrt(d_head)
    if causal:
        scores = scores + _causal_mask(x_new.shape[1], K.shape[1], start)
    P = _softmax(scores, axis=-1)                                # (B, H, n, T+n)
    A = np.einsum("bint,bts->bins", P, V)                        # (B, H, n, r3~)
    out = np.einsum("bins,iqs->bnq", A, Gt) @ f.U2t.T            # (B, n, d)
    return out, K, V


def tucker_attention(X: np.ndarray, f: TuckerFactors, d_head: int, causal: bool = True) -> np.ndarray:
    """Full forward over X (B, N, d)."""
    B = X.shape[0]
    empty_k = np.zeros((B, 0, f.U3.shape[1]))
    empty_v = np.zeros((B, 0, f.U3t.shape[1]))
    out, _, _ = tucker_attention_cached(X, f, empty_k, empty_v, d_head, causal)
    return out


# ---------------------------------------------------------------------------
# standard attention, for the special-case checks
# ---------------------------------------------------------------------------


def gqa_attention(X, Wq, Wk, Wv, Wo, n_head: int, n_kv: int, causal: bool = True):
    """GQA in MiniTorch layout (no biases). n_kv = n_head is MHA, n_kv = 1 is MQA.
    Wq, Wo: (d, d).  Wk, Wv: (d, n_kv * d_h)."""
    B, N, d = X.shape
    dh = d // n_head
    group = n_head // n_kv
    q = (X @ Wq).reshape(B, N, n_head, dh).transpose(0, 2, 1, 3)
    k = (X @ Wk).reshape(B, N, n_kv, dh).transpose(0, 2, 1, 3)
    v = (X @ Wv).reshape(B, N, n_kv, dh).transpose(0, 2, 1, 3)
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dh)
    if causal:
        scores = scores + _causal_mask(N, N, 0)
    out = _softmax(scores) @ v                                   # (B, H, N, dh)
    return out.transpose(0, 2, 1, 3).reshape(B, N, d) @ Wo


def tucker_from_gqa(Wq, Wk, Wv, Wo, n_head: int, n_kv: int) -> TuckerFactors:
    """Exact Tucker factors for GQA (paper Sec. 2.2.1): ranks
    (H, d, n_kv*d_h) for both tensors, with U1 = I, U2 = I, U3 = W_k (resp. W_v)."""
    d = Wq.shape[0]
    dh = d // n_head
    group = n_head // n_kv
    rk = n_kv * dh

    C = np.zeros((n_head, d, rk))
    Ct = np.zeros((n_head, d, rk))
    for i in range(n_head):
        g = i // group
        cols = slice(g * dh, (g + 1) * dh)
        head = slice(i * dh, (i + 1) * dh)
        # W_i = Wq_i Wk_i^T = Wq_i E_g^T U3^T with U3 = Wk  ->  C_i[:, cols] = Wq_i
        C[i][:, cols] = Wq[:, head]
        # W~_i = (Wv_i Wo_i)^T = Wo_i^T E_g^T U3~^T with U3~ = Wv  ->  C~_i[:, cols] = Wo_i^T
        Ct[i][:, cols] = Wo[head, :].T
    eye_h, eye_d = np.eye(n_head), np.eye(d)
    return TuckerFactors(U1=eye_h, U2=eye_d, U3=Wk.copy(), C=C,
                         U1t=eye_h, U2t=eye_d, U3t=Wv.copy(), Ct=Ct)


def tucker_from_mha(Wq, Wk, Wv, Wo, n_head: int) -> TuckerFactors:
    return tucker_from_gqa(Wq, Wk, Wv, Wo, n_head, n_kv=n_head)
