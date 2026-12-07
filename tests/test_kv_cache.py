"""
KV cache tests: decoding step by step with the cache must give the same
logits as one full forward pass over the whole sequence.

Runs on CUDA (fused and non-fused paths) when a GPU is available, and on the
numba CPU backend otherwise (handy for quick local checks).
"""
import numpy as np
import numba
import pytest

import minitorch
from minitorch.cpu_ops import CPUTestOps
from minitorch.generation import generate_with_cache, generate_without_cache
from minitorch.kv_cache import inference_mode


def _backends():
    params = []
    if numba.cuda.is_available():
        from minitorch.cuda_kernel_ops import CudaKernelOps
        be = minitorch.TensorBackend(CudaKernelOps)
        params.append(pytest.param(be, False, id="cuda"))
        params.append(pytest.param(be, True, id="cuda-fused"))
    params.append(pytest.param(minitorch.TensorBackend(CPUTestOps), False, id="cpu"))
    return params


BACKENDS = _backends()

N_VOCAB, N_EMBD, N_HEAD, N_POS = 50, 32, 4, 32


def _model(backend, fused):
    np.random.seed(0)
    return minitorch.DecoderLM(
        n_vocab=N_VOCAB, n_embd=N_EMBD, n_head=N_HEAD, n_positions=N_POS,
        p_dropout=0.0, backend=backend, use_fused_kernel=fused,
    )


def _ids(arr, backend):
    return minitorch.tensor_from_numpy(arr.astype(np.float32), backend=backend)


@pytest.mark.parametrize("backend,fused", BACKENDS)
@pytest.mark.parametrize("prefill_len", [1, 5])
def test_cached_logits_match_full_forward(backend, fused, prefill_len):
    model = _model(backend, fused)
    batch_size, seq_len = 2, 12
    idx = np.random.randint(0, N_VOCAB, size=(batch_size, seq_len))

    with inference_mode(model):
        full = model(idx=_ids(idx, backend)).to_numpy()

        cache = model.init_cache(batch_size, seq_len)
        chunks = [model.step(_ids(idx[:, :prefill_len], backend), cache).to_numpy()]
        for t in range(prefill_len, seq_len):
            chunks.append(model.step(_ids(idx[:, t:t + 1], backend), cache).to_numpy())
    cached = np.concatenate(chunks, axis=1)

    assert cache.length == seq_len
    np.testing.assert_allclose(cached, full, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend,fused", BACKENDS)
def test_greedy_generation_same_with_and_without_cache(backend, fused):
    model = _model(backend, fused)
    prompt = np.random.randint(0, N_VOCAB, size=(2, 6))
    with_cache = generate_with_cache(model, prompt, max_new_tokens=10)
    without_cache = generate_without_cache(model, prompt, max_new_tokens=10)
    assert with_cache.shape == (2, 16)
    np.testing.assert_array_equal(with_cache, without_cache)


@pytest.mark.parametrize("backend,fused", BACKENDS[-1:])
def test_mha_cache_size(backend, fused):
    model = _model(backend, fused)
    batch_size, n_tokens, max_len = 3, 7, 20
    with inference_mode(model):
        cache = model.init_cache(batch_size, max_len)
        model.step(_ids(np.zeros((batch_size, n_tokens)), backend), cache)

    n_layers, bytes_per_float = 4, 4
    # K and V, every head: 2 * n_head * head_dim = 2 * n_embd floats per token per layer
    expected_per_token = n_layers * 2 * N_EMBD * batch_size * bytes_per_float
    assert cache.bytes_per_token() == expected_per_token
    assert cache.used_bytes() == expected_per_token * n_tokens
    assert cache.allocated_bytes() == expected_per_token * max_len


@pytest.mark.parametrize("backend,fused", BACKENDS[-1:])
def test_inference_mode_restores_training_state(backend, fused):
    model = _model(backend, fused)
    model.train()
    with inference_mode(model):
        assert not model.training
        assert all(not p.value.requires_grad() for p in model.parameters())
    assert model.training
    assert all(p.value.requires_grad() for p in model.parameters())


@pytest.mark.parametrize("backend,fused", BACKENDS[-1:])
def test_cache_overflow_raises(backend, fused):
    model = _model(backend, fused)
    with inference_mode(model):
        cache = model.init_cache(1, 4)
        model.step(_ids(np.zeros((1, 4)), backend), cache)
        with pytest.raises(AssertionError):
            model.step(_ids(np.zeros((1, 1)), backend), cache)
