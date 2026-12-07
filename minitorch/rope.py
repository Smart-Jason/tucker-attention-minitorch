
import numpy as np
from numpy import ndarray

from .autodiff import Context
from .tensor import Tensor
from .tensor_functions import Function, tensor_from_numpy

ROPE_BASE: float = 10000.0

# -------------------------------------------------------------

def rotate_numpy(
    x: ndarray, start: int = 0,
    base: float = ROPE_BASE, inverse: bool = False
) -> ndarray:
    '''
    applies rotary position embeddings along the last dimension.
    the second-to-last dimension is the sequence dimension.

    x: (..., T, R)
    start: absolute position of the first token
    inverse: whether to apply the inverse rotation
    '''

    T, R = x.shape[-2:]
    assert R % 2 == 0, "the latent key dimension must be even"

    positions: ndarray = np.arange(start, start + T, dtype = np.float64) # ensure use fp64
    frequencies: ndarray = base ** (
        -np.arange(0, R, 2, dtype = np.float64) / R
    )

    angles: ndarray = positions[:, None] * frequencies[None, :]
    if inverse:
        angles = -angles

    cos: ndarray = np.cos(angles).astype(x.dtype, copy = False)
    sin: ndarray = np.sin(angles).astype(x.dtype, copy = False)

    # rotate adjacent pairs of coordinates
    even: ndarray = x[..., 0::2]
    odd: ndarray = x[..., 1::2]

    result: ndarray = np.empty_like(x)
    result[..., 0::2] = even * cos - odd * sin
    result[..., 1::2] = even * sin + odd * cos

    return result

# -------------------------------------------------------------

def rotate_tensor(
    x: Tensor, start: int = 0, inverse: bool = False
) -> Tensor:
    '''
    dispatches to the custom CUDA kernel when available,
    otherwise uses the CPU implementation
    '''

    cuda_func = x.backend.latent_rope

    if cuda_func is not None:
        return cuda_func(
            x, start = start, base = ROPE_BASE, inverse = inverse
        )

    result: ndarray = rotate_numpy(
        x.to_numpy(), start = start, inverse = inverse
    )
    return tensor_from_numpy(result, backend = x.backend)

class LatentRoPE(Function):

    @staticmethod
    def forward(ctx: Context, x: Tensor, start: Tensor) -> Tensor:
        position: int = int(start.item())
        ctx.save_for_backward(position)
        return rotate_tensor(x, start = position)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> tuple[Tensor, float]:
        position: int = ctx.saved_values[0]

        grad: Tensor = rotate_tensor(
            grad_output, start = position, inverse = True
        )
        return (grad, 0.0)

# -------------------------------------------------------------

def latent_rope(x: Tensor, start: int = 0) -> Tensor:
    '''
    differentiable latent RoPE operation for MiniTorch tensors
    '''
    assert start >= 0
    assert len(x.shape) >= 2
    assert x.shape[-1] % 2 == 0

    position: Tensor = tensor_from_numpy(
        np.array([start], dtype = np.float32),
        backend = x.backend
    )

    return LatentRoPE.apply(x, position)
