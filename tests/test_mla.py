"""
MLA checks on top of the generic ones in test_attention_variants.py:
  - the absorbed computation equals plain MLA in numpy (expand k_h, v_h from the latent)
  - MLA is Tucker attention with ranks (H, d, d_c) and the key/value latent shared
"""
import numpy as np
import numba
import pytest

import minitorch
from minitorch.cpu_ops import CPUTestOps


def _backends():
    params = []
    if numba.cuda.is_available():  # type: ignore
        from minitorch.cuda_kernel_ops import CudaKernelOps
        params.append(pytest.param(minitorch.TensorBackend(CudaKernelOps), id="cuda"))
    params.append(pytest.param(minitorch.TensorBackend(CPUTestOps), id="cpu"))
    return params


BACKENDS = _backends()
D, H, DC = 32, 4, 12
DH = D // H


def _x(arr, backend):
    return minitorch.tensor_from_numpy(np.asarray(arr, dtype=np.float32), backend=backend)


def _weights(mla):
    g = lambda p: p.value.to_numpy().astype(np.float64)
    W = {
        "q": g(mla.q_projection.weights), "o": g(mla.out_projection.weights),
        "dkv": g(mla.kv_down.weights), "uk": g(mla.k_up), "uv": g(mla.v_up),
    }
    if mla.q_projection.bias is not None:
        W["bq"], W["bo"] = g(mla.q_projection.bias), g(mla.out_projection.bias)
    return W


def _reference(X, W):
    """plain (non-absorbed) causal MLA"""
    B, T, _ = X.shape
    c = X @ W["dkv"]
    q = X @ W["q"] + W.get("bq", 0)
    k, v = c @ W["uk"], c @ W["uv"]
    split = lambda a: a.reshape(B, T, H, DH).transpose(0, 2, 1, 3)
    q, k, v = split(q), split(k), split(v)
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(DH)
    s = s + np.triu(np.full((T, T), -1e9), 1)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    o = (p @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
    return o @ W["o"] + W.get("bo", 0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bias", [True, False])
def test_absorbed_matches_plain_mla(backend, bias):
    np.random.seed(0)
    mla = minitorch.MultiHeadLatentAttention(D, H, DC, causal=True, p_dropout=0.0,
                                             bias=bias, backend=backend)
    mla.eval()
    X = np.random.default_rng(1).standard_normal((2, 7, D))
    np.testing.assert_allclose(mla(_x(X, backend)).to_numpy(), _reference(X, _weights(mla)),
                               rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mla_is_tucker_with_shared_latent(backend):
    """ranks (H, d, d_c) pre and post softmax, U1 = I, U2 = I, U3 = U3~ = W_dkv,
    core slices C_h = W_q_h W_uk_h^T and C~_h = (W_uv_h W_o_h)^T"""
    np.random.seed(0)
    mla = minitorch.MultiHeadLatentAttention(D, H, DC, causal=True, p_dropout=0.0,
                                             bias=False, backend=backend)
    W = _weights(mla)
    Wq = W["q"].reshape(D, H, DH)
    Wuk = W["uk"].reshape(DC, H, DH)
    Wuv = W["uv"].reshape(DC, H, DH)
    Wo = W["o"].reshape(H, DH, D)
    C = np.stack([Wq[:, h, :] @ Wuk[:, h, :].T for h in range(H)])          # (H, D, DC)
    Ct = np.stack([(Wuv[:, h, :] @ Wo[h]).T for h in range(H)])             # (H, D, DC)
    factors = {"U1": np.eye(H), "U2": np.eye(D), "U3": W["dkv"], "C": C,
               "U1t": np.eye(H), "U2t": np.eye(D), "U3t": W["dkv"], "Ct": Ct}

    tucker = minitorch.TuckerAttention(D, H, ranks=(H, D, DC), causal=True, p_dropout=0.0,
                                       bias=False, backend=backend)
    tucker.load_tucker_factors({k: v.astype(np.float32) for k, v in factors.items()})
    mla.eval()
    tucker.eval()
    X = np.random.default_rng(2).standard_normal((2, 6, D))
    np.testing.assert_allclose(mla(_x(X, backend)).to_numpy(), tucker(_x(X, backend)).to_numpy(),
                               rtol=1e-4, atol=1e-4)
