"""
CPU backend that works with the transformer code, for local testing without a GPU.

Two problems with using FastOps directly:
  1. TensorBackend expects the fused CUDA kernels (attn_softmax_fw, ...) to exist.
     The non-fused code path never calls them, so None is fine.
  2. FastOps' numba matmul only indexes the first batch dim, so 4D inputs
     like (batch, head, seq, dim) silently give wrong results. We flatten to
     3D first, same as CudaKernelOps does.
"""
import numpy as np

from .fast_ops import FastOps
from .tensor_ops import TensorBackend


class CPUTestOps(FastOps):
    attn_softmax_fw = attn_softmax_bw = layernorm_fw = layernorm_bw = None

    @staticmethod
    def matrix_multiply(a, b):
        if len(a.shape) <= 3 and len(b.shape) <= 3:
            return FastOps.matrix_multiply(a, b)
        batch = a.shape[:-2]
        assert tuple(batch) == tuple(b.shape[:-2]), "4D matmul needs equal batch dims"
        n = int(np.prod(batch))
        out = FastOps.matrix_multiply(
            a.contiguous().view(n, a.shape[-2], a.shape[-1]),
            b.contiguous().view(n, b.shape[-2], b.shape[-1]),
        )
        return out.view(*batch, a.shape[-2], b.shape[-1])


def get_backend(prefer_cuda: bool = True) -> TensorBackend:
    """CudaKernelOps if a GPU is usable, otherwise the CPU test backend."""
    import numba

    if prefer_cuda and numba.cuda.is_available():
        from .cuda_kernel_ops import CudaKernelOps
        return TensorBackend(CudaKernelOps)
    return TensorBackend(CPUTestOps)
