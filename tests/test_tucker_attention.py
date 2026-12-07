"""
Tests for the MiniTorch Tucker attention module, checked against the numpy
reference in project/tucker_reference.py. Skipped until the module exists.

What the tests expect from the module (small, so it can match whatever the
implementation looks like; adjust _make / _load below if names differ):

  minitorch.TuckerAttention(n_embd, n_head, ranks=(r1, r2, r3), ranks_post=None,
                            causal=True, p_dropout=0.0, bias=False, backend=...)
      ranks_post defaults to ranks (post-softmax tensor)
  .forward(x)                       x: (batch, seq, n_embd)
  .init_cache(layer_cache) / .step(x, layer_cache)    same contract as MHA
  .load_tucker_factors(d)           d has numpy arrays U1, U2, U3, C, U1t, U2t, U3t, Ct
                                    with the shapes in project/tucker_reference.py
"""
import numpy as np
import numba
import pytest

import minitorch
from minitorch.cpu_ops import CPUTestOps
from minitorch.kv_cache import KVCache, inference_mode
from project.tucker_reference import (
    random_factors,
    tucker_attention,
    tucker_from_mha,
)

pytestmark = pytest.mark.skipif(
    not hasattr(minitorch, "TuckerAttention"), reason="minitorch.TuckerAttention not implemented yet"
)

FACTOR_NAMES = ("U1", "U2", "U3", "C", "U1t", "U2t", "U3t", "Ct")


def _backends():
    params = []
    if numba.cuda.is_available(): # type: ignore
        from minitorch.cuda_kernel_ops import CudaKernelOps
        params.append(pytest.param(minitorch.TensorBackend(CudaKernelOps), id="cuda"))
    params.append(pytest.param(minitorch.TensorBackend(CPUTestOps), id="cpu"))
    return params


BACKENDS = _backends()
D, H = 32, 4
DH = D // H


def _make(backend, ranks, ranks_post=None, use_latent_rope=False):
    return minitorch.TuckerAttention(
        D, H, ranks=ranks, ranks_post=ranks_post,
        causal=True, p_dropout=0.0, bias=False,
        backend=backend, use_latent_rope=use_latent_rope,
    )


def _load(module, f):
    module.load_tucker_factors({k: getattr(f, k).astype(np.float32) for k in FACTOR_NAMES})


def _x(arr, backend):
    return minitorch.tensor_from_numpy(arr.astype(np.float32), backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ranks,ranks_post", [((4, 16, 16), None), ((2, 8, 8), None), ((4, 16, 8), (2, 8, 16))])
def test_forward_matches_reference(backend, ranks, ranks_post):
    f = random_factors(D, H, ranks, ranks_post, seed=0)
    attn = _make(backend, ranks, ranks_post)
    _load(attn, f)
    X = np.random.default_rng(1).standard_normal((2, 10, D))
    attn.eval()
    out = attn(_x(X, backend)).to_numpy()
    np.testing.assert_allclose(out, tucker_attention(X, f, DH), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_full_rank_tucker_equals_minitorch_mha(backend):
    """Tucker with ranks (H, d, d) loaded from MHA weights == MultiHeadAttention."""
    np.random.seed(0)
    mha = minitorch.MultiHeadAttention(D, H, causal=True, p_dropout=0.0, bias=False, backend=backend)
    W = [lin.weights.value.to_numpy().astype(np.float64)
         for lin in (mha.q_projection, mha.k_projection, mha.v_projection, mha.out_projection)]
    f = tucker_from_mha(*W, n_head=H)

    tucker = _make(backend, (H, D, D))
    _load(tucker, f)
    X = np.random.default_rng(2).standard_normal((2, 6, D))
    mha.eval()
    tucker.eval()
    np.testing.assert_allclose(tucker(_x(X, backend)).to_numpy(), mha(_x(X, backend)).to_numpy(),
                               rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("prefill", [1, 4])
def test_step_matches_forward(backend, prefill):
    ranks = (4, 16, 8)
    f = random_factors(D, H, ranks, seed=3)
    attn = _make(backend, ranks)
    _load(attn, f)
    X = np.random.default_rng(4).standard_normal((2, 9, D))
    attn.eval()
    full = attn(_x(X, backend)).to_numpy()

    cache = KVCache(n_layers=1, batch_size=2, max_len=9, backend=backend)
    lc = cache.layers[0]
    outs = []
    for lo, hi in [(0, prefill)] + [(t, t + 1) for t in range(prefill, 9)]:
        outs.append(attn.step(_x(X[:, lo:hi], backend), lc).to_numpy())
        cache.advance(hi - lo)
    np.testing.assert_allclose(np.concatenate(outs, axis=1), full, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("prefill", [1, 4])
def test_step_matches_forward_with_rope(backend, prefill):
    ranks = (4, 16, 8)
    f = random_factors(D, H, ranks, seed=3)
    attn = _make(backend, ranks, use_latent_rope = True)
    _load(attn, f)
    X = np.random.default_rng(4).standard_normal((2, 9, D))
    attn.eval()
    full = attn(_x(X, backend)).to_numpy()

    cache = KVCache(n_layers=1, batch_size=2, max_len=9, backend=backend)
    lc = cache.layers[0]
    outs = []
    for lo, hi in [(0, prefill)] + [(t, t + 1) for t in range(prefill, 9)]:
        outs.append(attn.step(_x(X[:, lo:hi], backend), lc).to_numpy())
        cache.advance(hi - lo)
    np.testing.assert_allclose(np.concatenate(outs, axis=1), full, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("ranks", [(4, 16, 8), (2, 8, 16)])
def test_cache_is_latent_and_param_count(ranks):
    backend = minitorch.TensorBackend(CPUTestOps)
    attn = _make(backend, ranks)
    f = random_factors(D, H, ranks)

    n_params = sum(int(np.prod(p.value.shape)) for p in attn.parameters())
    assert n_params == f.n_params(), "bias=False Tucker should have exactly the factor + core params"

    cache = KVCache(n_layers=1, batch_size=3, max_len=5, backend=backend)
    attn.init_cache(cache.layers[0])
    # K latent (r3) + V latent (r3), 4 bytes each, per token per sequence
    assert cache.bytes_per_token() == 3 * f.cache_floats_per_token() * 4


@pytest.mark.parametrize("backend", BACKENDS)
def test_backward_runs(backend):
    ranks = (4, 16, 16)
    attn = _make(backend, ranks)
    _load(attn, random_factors(D, H, ranks))
    attn.train()
    X = _x(np.random.default_rng(5).standard_normal((2, 6, D)), backend)
    attn(X).sum().backward()
    for p in attn.parameters():
        assert p.value.grad is not None
        g = p.value.grad.to_numpy()
        assert g.shape == p.value.shape and np.isfinite(g).all()


def test_decoder_with_tucker_generates_same_with_and_without_cache(monkeypatch):
    from minitorch.generation import generate_with_cache, generate_without_cache
    from project.benchmark import ATTENTION_BUILDERS, build_model

    backend = minitorch.TensorBackend(CPUTestOps)
    # monkeypatch so the real "tucker" builder comes back after this test (it used to leak
    # into test_attention_variants and turn its dropout off)
    monkeypatch.setitem(ATTENTION_BUILDERS, "tucker", lambda n_embd, n_head, backend, fused, ranks=(4, 16, 16), **kw:
                       minitorch.TuckerAttention(n_embd, n_head, ranks=ranks, causal=True, p_dropout=0.0,
                                                 bias=False, backend=backend))
    np.random.seed(0)
    model = build_model("tucker", n_vocab=50, n_embd=D, n_head=H, n_positions=32, backend=backend, fused=False)
    prompt = np.random.randint(0, 50, size=(2, 5))
    np.testing.assert_array_equal(generate_with_cache(model, prompt, 6), generate_without_cache(model, prompt, 6))
