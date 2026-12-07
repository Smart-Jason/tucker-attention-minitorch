"""
Sanity checks for the numpy Tucker reference (project/tucker_reference.py).

The special-case tests are the paper's claim (Sec. 2.2) checked on actual
numbers: MHA, GQA and MQA are Tucker attention with particular ranks.
"""
import numpy as np
import pytest

from project.theory import variants
from project.tucker_reference import (
    gqa_attention,
    random_factors,
    tucker_attention,
    tucker_attention_cached,
    tucker_from_gqa,
)

D, H = 32, 4
DH = D // H


def _gqa_weights(n_kv, seed=0):
    rng = np.random.default_rng(seed)
    s = 1 / np.sqrt(D)
    return (rng.standard_normal((D, D)) * s, rng.standard_normal((D, n_kv * DH)) * s,
            rng.standard_normal((D, n_kv * DH)) * s, rng.standard_normal((D, D)) * s)


@pytest.mark.parametrize("n_kv", [H, 2, 1], ids=["MHA", "GQA-2", "MQA"])
@pytest.mark.parametrize("causal", [True, False])
def test_mha_gqa_mqa_are_special_cases(n_kv, causal):
    X = np.random.default_rng(1).standard_normal((2, 7, D))
    Wq, Wk, Wv, Wo = _gqa_weights(n_kv)
    expected = gqa_attention(X, Wq, Wk, Wv, Wo, H, n_kv, causal)
    f = tucker_from_gqa(Wq, Wk, Wv, Wo, H, n_kv)
    # ranks (H, d, n_kv * d_h) as in the paper
    assert f.C.shape == (H, D, n_kv * DH)
    # cache is the same as GQA's: n_kv*d_h for K plus n_kv*d_h for V
    assert f.cache_floats_per_token() == 2 * n_kv * DH
    np.testing.assert_allclose(tucker_attention(X, f, DH, causal), expected, atol=1e-10)


@pytest.mark.parametrize("ranks", [(4, 16, 16), (2, 8, 8), (4, 32, 8)])
@pytest.mark.parametrize("prefill", [1, 4])
def test_cached_steps_match_full_forward(ranks, prefill):
    f = random_factors(D, H, ranks, seed=2)
    X = np.random.default_rng(3).standard_normal((2, 9, D))
    full = tucker_attention(X, f, DH)

    K = np.zeros((2, 0, f.U3.shape[1]))
    V = np.zeros((2, 0, f.U3t.shape[1]))
    out, K, V = tucker_attention_cached(X[:, :prefill], f, K, V, DH)
    outs = [out]
    for t in range(prefill, X.shape[1]):
        out, K, V = tucker_attention_cached(X[:, t:t + 1], f, K, V, DH)
        outs.append(out)

    assert K.shape == (2, 9, ranks[2])
    np.testing.assert_allclose(np.concatenate(outs, axis=1), full, atol=1e-10)


def test_causal():
    f = random_factors(D, H, (4, 16, 16), seed=4)
    X = np.random.default_rng(5).standard_normal((1, 8, D))
    X2 = X.copy()
    X2[:, 5:] += 1.0  # change the future
    np.testing.assert_allclose(tucker_attention(X, f, DH)[:, :5], tucker_attention(X2, f, DH)[:, :5], atol=1e-12)


@pytest.mark.parametrize("ranks", [(8, 64, 64), (8, 32, 32), (8, 16, 16), (4, 32, 32)])
def test_sizes_match_theory_table(ranks):
    """Param / cache numbers in docs/experiment_plan.md come from project/theory.py."""
    d, h = 256, 8
    f = random_factors(d, h, ranks)
    name = f"Tucker ({ranks[0]},{ranks[1]},{ranks[2]})"
    row = next(v for v in variants(d, h) if v.name == name)
    assert f.n_params() == row.attn_params
    assert f.cache_floats_per_token() == row.cache_floats
