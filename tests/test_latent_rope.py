
import numpy as np
from numpy import ndarray
import pytest

from minitorch.cpu_ops import get_backend
from minitorch.tensor import Tensor
from minitorch.tensor_functions import tensor_from_numpy
from minitorch.rope import latent_rope, rotate_numpy

# -------------------------------------------------------------

@pytest.mark.parametrize("shape", [(2, 5, 8), (2, 4, 5, 8)])
def test_preserves_norm(shape: tuple[int, ...]) -> None:
    x: ndarray = np.random.randn(*shape).astype(np.float32)
    rotated: ndarray = rotate_numpy(x, start = 3)

    np.testing.assert_allclose(
        np.linalg.norm(x, axis = -1),
        np.linalg.norm(rotated, axis = -1),
        atol = 1e-5
    )

def test_position_zero() -> None:
    x: ndarray = np.random.randn(2, 1, 8).astype(np.float32)
    np.testing.assert_allclose(rotate_numpy(x), x, atol = 1e-6)

def test_inverse() -> None:
    x: ndarray = np.random.randn(2, 4, 5, 8).astype(np.float32)
    rotated: ndarray = rotate_numpy(x, start = 7)
    recovered: ndarray = rotate_numpy(rotated, start = 7, inverse = True)
    np.testing.assert_allclose(recovered, x, atol = 1e-5)

def test_position_offset() -> None:
    x: ndarray = np.random.randn(2, 4, 10, 8).astype(np.float32)

    full: ndarray = rotate_numpy(x)
    partial: ndarray = rotate_numpy(x[..., 6:, :], start = 6)

    np.testing.assert_allclose(full[..., 6:, :], partial, atol = 1e-6)

def test_relative_position() -> None:
    q: ndarray = np.random.randn(1, 1, 8).astype(np.float32)
    k: ndarray = np.random.randn(1, 1, 8).astype(np.float32)

    score_1: float = float(np.sum(
        rotate_numpy(q, start = 3) * rotate_numpy(k, start = 7)
    ))
    score_2: float = float(np.sum(
        rotate_numpy(q, start = 13) * rotate_numpy(k, start = 17)
    ))

    np.testing.assert_allclose(score_1, score_2, atol = 1e-5)

def test_backward() -> None:
    backend = get_backend(prefer_cuda = False)

    data: ndarray = np.random.randn(2, 4, 5, 8).astype(np.float32)
    weights: ndarray = np.random.randn(2, 4, 5, 8).astype(np.float32)

    x: Tensor = tensor_from_numpy(
        data, backend = backend, requires_grad = True
    )
    w: Tensor = tensor_from_numpy(weights, backend = backend)

    y: Tensor = latent_rope(x, start = 3)
    (y * w).sum().backward()

    expected: ndarray = rotate_numpy(weights, start = 3, inverse = True)

    assert x.grad is not None
    np.testing.assert_allclose(x.grad.to_numpy(), expected, atol = 1e-5)
