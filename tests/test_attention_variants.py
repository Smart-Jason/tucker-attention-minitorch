"""
Same checks for every attention variant registered in project/benchmark.py
(ATTENTION_BUILDERS), so GQA / MQA / Tucker get tested the same way as MHA as
soon as their builder is added there. Cases whose variant isn't registered yet
are skipped.

For each variant, in a small DecoderLM with random weights:
  - decoding step by step with the KV cache gives the same logits as one full forward
  - greedy generation is the same with and without the cache
  - the cache holds the expected number of floats per token (see CASES)
  - a training step works: finite loss, every attention weight gets a gradient
  - the attention module uses the dropout it is given (and none in eval mode)

The kwargs in CASES are what `--attn-arg` would pass to the builder (e.g.
`--attn-arg n_kv=2`). If a builder ends up using different names, change them here.
Registered variants that aren't in CASES are still tested with no extra args
(everything except the cache size check).
"""
import numpy as np
import numba
import pytest

import minitorch
from minitorch.cpu_ops import CPUTestOps
from minitorch.generation import generate_with_cache, generate_without_cache
from minitorch.kv_cache import inference_mode
from project.benchmark import ATTENTION_BUILDERS, build_model

N_VOCAB, D, H, N_POS, N_LAYERS = 50, 32, 4, 32, 4
DH = D // H

# (variant, builder kwargs, expected cache floats per token per layer)
CASES = [
    ("mha", {}, 2 * D),
    ("gqa", {"n_kv": 2}, 2 * 2 * DH),
    ("mqa", {}, 2 * DH),
    ("tucker", {"ranks": (4, 16, 16)}, 2 * 16),
    ("tucker", {"ranks": (2, 8, 8)}, 2 * 8),
    ("mla", {"d_c": 16}, 16),
    ("mla", {"d_c": 8}, 8),
]
_known = {name for name, _, _ in CASES}
CASES += [(name, {}, None) for name in sorted(ATTENTION_BUILDERS) if name not in _known]


def _case_id(case):
    name, kw, _ = case
    return name + "".join(f"-{k}={','.join(map(str, v)) if isinstance(v, tuple) else v}" for k, v in kw.items())


def _registered(cases):
    out = []
    for c in cases:
        marks = [] if c[0] in ATTENTION_BUILDERS else [pytest.mark.skip(reason=f"{c[0]} not registered yet")]
        out.append(pytest.param(c, id=_case_id(c), marks=marks))
    return out


def _backends():
    params = []
    if numba.cuda.is_available():
        from minitorch.cuda_kernel_ops import CudaKernelOps
        be = minitorch.TensorBackend(CudaKernelOps)
        params.append(pytest.param(be, False, id="cuda"))
        params.append(pytest.param(be, True, id="cuda-fused"))
    params.append(pytest.param(minitorch.TensorBackend(CPUTestOps), False, id="cpu"))
    return params


VARIANTS = _registered(CASES)
BACKENDS = _backends()
ONE_BACKEND = BACKENDS[:1]  # GPU if there is one; for the checks that don't depend on the backend


def _model(case, backend, fused, p_dropout=0.0):
    name, kw, _ = case
    np.random.seed(0)
    return build_model(name, N_VOCAB, D, H, N_POS, backend=backend, fused=fused, p_dropout=p_dropout, **kw)


def _t(arr, backend):
    return minitorch.tensor_from_numpy(np.asarray(arr, dtype=np.float32), backend=backend)


@pytest.mark.parametrize("backend,fused", BACKENDS)
@pytest.mark.parametrize("case", VARIANTS)
@pytest.mark.parametrize("prefill_len", [1, 5])
def test_cached_logits_match_full_forward(case, backend, fused, prefill_len):
    model = _model(case, backend, fused)
    batch_size, seq_len = 2, 12
    idx = np.random.randint(0, N_VOCAB, size=(batch_size, seq_len))

    with inference_mode(model):
        full = model(idx=_t(idx, backend)).to_numpy()
        cache = model.init_cache(batch_size, seq_len)
        chunks = [model.step(_t(idx[:, :prefill_len], backend), cache).to_numpy()]
        for t in range(prefill_len, seq_len):
            chunks.append(model.step(_t(idx[:, t:t + 1], backend), cache).to_numpy())
    cached = np.concatenate(chunks, axis=1)

    assert cache.length == seq_len
    np.testing.assert_allclose(cached, full, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend,fused", BACKENDS)
@pytest.mark.parametrize("case", VARIANTS)
def test_generation_same_with_and_without_cache(case, backend, fused):
    model = _model(case, backend, fused)
    prompt = np.random.randint(0, N_VOCAB, size=(2, 6))
    with_cache = generate_with_cache(model, prompt, max_new_tokens=10)
    without_cache = generate_without_cache(model, prompt, max_new_tokens=10)
    np.testing.assert_array_equal(with_cache, without_cache)


@pytest.mark.parametrize("backend,fused", ONE_BACKEND)
@pytest.mark.parametrize("case", _registered([c for c in CASES if c[2] is not None]))
def test_cache_size_matches_formula(case, backend, fused):
    model = _model(case, backend, fused)
    batch_size, n_tokens, max_len = 3, 7, 20
    with inference_mode(model):
        cache = model.init_cache(batch_size, max_len)
        model.step(_t(np.zeros((batch_size, n_tokens)), backend), cache)

    per_token = N_LAYERS * case[2] * batch_size * 4  # fp32
    assert cache.bytes_per_token() == per_token
    assert cache.used_bytes() == per_token * n_tokens
    assert cache.allocated_bytes() == per_token * max_len


@pytest.mark.parametrize("backend,fused", BACKENDS[:2])
@pytest.mark.parametrize("case", VARIANTS)
def test_training_step_gives_attention_grads(case, backend, fused):
    model = _model(case, backend, fused, p_dropout=0.1)
    model.train()
    batch_size, seq_len = 2, 10
    idx = np.random.randint(0, N_VOCAB, size=(batch_size, seq_len))
    labels = np.random.randint(0, N_VOCAB, size=(batch_size * seq_len,))

    logits = model(idx=_t(idx, backend))
    loss = minitorch.nn.softmax_loss(
        logits=logits.view(batch_size * seq_len, N_VOCAB), target=_t(labels, backend),
    ).sum() / (batch_size * seq_len)
    loss.backward()
    assert np.isfinite(loss.to_numpy()).all()

    for i, layer in enumerate(model.transformer_layers()):
        params = list(layer.attention.named_parameters())
        assert params, f"layer {i} attention has no parameters"
        total = 0.0
        for pname, p in params:
            assert p.value.grad is not None, f"layer {i} attention {pname} got no gradient"
            g = p.value.grad.to_numpy()
            assert g.shape == p.value.shape and np.isfinite(g).all(), f"layer {i} {pname}"
            total += float(np.abs(g).sum())
        # single biases can legitimately get ~0 grad (e.g. the key bias, since softmax
        # ignores a constant shift), but the attention weights as a whole must not
        assert total > 0, f"layer {i} attention gradients are all zero"


@pytest.mark.parametrize("backend,fused", ONE_BACKEND)
@pytest.mark.parametrize("case", VARIANTS)
def test_attention_uses_its_dropout(case, backend, fused):
    """The builder gets p_dropout like MHA does, so all variants train with the same
    attention dropout. Train mode: two forwards differ. Eval mode: identical."""
    name, kw, _ = case
    np.random.seed(0)
    attn = ATTENTION_BUILDERS[name](D, H, backend, fused, p_dropout=0.5, **kw)
    x = _t(np.random.default_rng(0).standard_normal((2, 8, D)), backend)

    attn.train()
    a, b = attn(x).to_numpy(), attn(x).to_numpy()
    assert not np.allclose(a, b), "dropout doesn't seem to do anything in train mode"
    attn.eval()
    a, b = attn(x).to_numpy(), attn(x).to_numpy()
    np.testing.assert_array_equal(a, b)
