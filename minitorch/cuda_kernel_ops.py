from typing import Callable, Optional

from . import operators
from .tensor import Tensor
from .tensor_data import (
    MAX_DIMS,
    Shape,
    Storage,
    Strides,
    TensorData,
    broadcast_index,
    index_to_position,
    shape_broadcast,
    to_index,
)
from .tensor_ops import MapProto, TensorOps
from .tensor_functions import tensor_from_numpy

import atexit
import ctypes
import numpy as np
import pycuda.driver as cuda
import torch

# Use the device's primary context instead of pycuda.autoinit, which makes a
# separate context. torch and our .so kernels use the primary context, and with
# two contexts torch ops fail with "invalid argument" on some setups
# (seen on WSL2 + RTX 50xx).
cuda.init()
_pycuda_ctx = cuda.Device(0).retain_primary_context()
_pycuda_ctx.push()
atexit.register(_pycuda_ctx.pop)

# Load the shared library
lib = ctypes.CDLL("minitorch/cuda_kernels/combine.so")
lib_softmax = ctypes.CDLL("minitorch/cuda_kernels/softmax_kernel.so")
lib_layernorm = ctypes.CDLL("minitorch/cuda_kernels/layernorm_kernel.so")
datatype = np.float32

# function map
fn_map = {
  operators.add: 1,
  operators.mul: 2,
  operators.id: 3,
  operators.neg: 4,
  operators.lt: 5,
  operators.eq: 6,
  operators.sigmoid: 7,
  operators.relu: 8,
  operators.relu_back: 9,
  operators.log: 10,
  operators.log_back: 11,
  operators.exp: 12,
  operators.inv: 13,
  operators.inv_back: 14,
  operators.is_close: 15,
  operators.max: 16,
  operators.pow: 17,
  operators.tanh: 18
}

THREADS_PER_BLOCK = 32

class CudaKernelOps(TensorOps):
    @staticmethod
    def map(fn: Callable[[float], float]) -> MapProto:
        "See `tensor_ops.py`"
        fn_id = fn_map[fn]

        def ret(a: Tensor, out: Optional[Tensor] = None) -> Tensor:
            if out is None:
                out = a.zeros(a.shape)

            lib.tensorMap.argtypes = [
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),    # out_storage
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # out_shape
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # out_strides
                ctypes.c_int,                                                            # out_size
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),    # in_storage
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # in_shape
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # in_strides
                ctypes.c_int,                                                            # in_size
                ctypes.c_int,                                                            # shape_len
                ctypes.c_int,                                                            # fn_id
            ]

            lib.tensorMap.restype = None

            # assert out.size == a.size, f"zip {out.size}, {a.size}"

            lib.tensorMap(
                out._tensor._storage,
                out._tensor._shape.astype(np.int32),
                out._tensor._strides.astype(np.int32),
                out.size,
                a._tensor._storage,
                a._tensor._shape.astype(np.int32),
                a._tensor._strides.astype(np.int32),
                a.size,
                len(a.shape),
                fn_id
            )
            return out

        return ret

    @staticmethod
    def zip(fn: Callable[[float, float], float]) -> Callable[[Tensor, Tensor], Tensor]:
        fn_id = fn_map[fn]

        def ret(a: Tensor, b: Tensor) -> Tensor:
            c_shape = shape_broadcast(a.shape, b.shape)
            out = a.zeros(c_shape)

            lib.tensorZip.argtypes = [
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),   # out_storage
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # out_shape
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # out_strides
                ctypes.c_int,                                                            # out_size
                ctypes.c_int,                                                            # out_shape_size
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),   # a_storage
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # a_shape
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # a_strides
                ctypes.c_int,                                                            # a_size
                ctypes.c_int,                                                            # a_shape_size
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),    # b_storage
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # b_shape
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # b_strides
                ctypes.c_int,                                                            # b_size
                ctypes.c_int,                                                            # b_shape_size
                ctypes.c_int,                                                            # fn_id
            ]

            lib.tensorZip.restype = None

            # assert out.size == a.size, f"zip {out.size}, {a.size}"
            # assert out.size == b.size, f"zip {out.size}, {b.size}"

            lib.tensorZip(
                out._tensor._storage,
                out._tensor._shape.astype(np.int32),
                out._tensor._strides.astype(np.int32),
                out.size,
                len(out.shape),
                a._tensor._storage,
                a._tensor._shape.astype(np.int32),
                a._tensor._strides.astype(np.int32),
                a.size,
                len(a.shape),
                b._tensor._storage,
                b._tensor._shape.astype(np.int32),
                b._tensor._strides.astype(np.int32),
                b.size,
                len(b.shape),
                fn_id
            )
            return out

        return ret

    @staticmethod
    def reduce(
        fn: Callable[[float, float], float], start: float = 0.0) -> Callable[[Tensor, int], Tensor]:
        fn_id = fn_map[fn]

        def ret(a: Tensor, dim: int) -> Tensor:
            out_shape = list(a.shape)
            out_shape[dim] = 1
            out = a.zeros(tuple(out_shape))

            lib.tensorReduce.argtypes = [
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),  # out_storage
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # out_shape
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # out_strides
                ctypes.c_int,                                                            # out_size
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),  # in_storage
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # in_shape
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # in_strides
                ctypes.c_int,                                                            # reduce_dim
                ctypes.c_float,                                                          # reduce_value
                ctypes.c_int,                                                            # shape_len
                ctypes.c_int,                                                            # fn_id
            ]

            lib.tensorReduce.restype = None

            lib.tensorReduce(
                out._tensor._storage,
                out._tensor._shape.astype(np.int32),
                out._tensor._strides.astype(np.int32),
                out.size,
                a._tensor._storage,
                a._tensor._shape.astype(np.int32),
                a._tensor._strides.astype(np.int32),
                dim,
                start,
                len(a.shape),
                fn_id
            )

            return out

        return ret

    @staticmethod
    def matrix_multiply_cublas(a: Tensor, b: Tensor) -> Tensor:
        both_2d = 0
        if len(a.shape) == 2:
            a = a.contiguous().view(1, a.shape[0], a.shape[1])
            both_2d += 1
        if len(b.shape) == 2:
            b = b.contiguous().view(1, b.shape[0], b.shape[1])
            both_2d += 1
        both_2d = both_2d == 2

        ls = list(shape_broadcast(a.shape[:-2], b.shape[:-2]))
        ls.append(a.shape[-2])
        ls.append(b.shape[-1])
        assert a.shape[-1] == b.shape[-2]

        if len(a.shape) > 3:
            a = a.contiguous().view(np.prod(a.shape[:-2]), a.shape[-2],
                                    a.shape[-1])
        if len(b.shape) > 3:
            b = b.contiguous().view(np.prod(b.shape[:-2]), b.shape[-2],
                                    b.shape[-1])
        assert a.shape[0] == b.shape[0]

        bs, m, n, k = a.shape[0], a.shape[1], b.shape[2], a.shape[2]
        A, B = a.to_numpy(), b.to_numpy()

        # Convert A and B to column-major order
        A_fortran = np.transpose(A, (0, 2, 1))
        B_fortran = np.transpose(B, (0, 2, 1))

        # Flatten A and B for sending to GPU
        A_flat = A_fortran.reshape(bs, -1)
        B_flat = B_fortran.reshape(bs, -1)

        # Allocate memory on GPU
        A_gpu = cuda.mem_alloc(A_flat.nbytes)
        B_gpu = cuda.mem_alloc(B_flat.nbytes)
        C_gpu = cuda.mem_alloc(bs * m * n * A.itemsize)

        # Copy data to GPU
        cuda.memcpy_htod(A_gpu, A_flat)
        cuda.memcpy_htod(B_gpu, B_flat)

        # Prepare arrays of pointers
        A_gpu_ptrs = np.array(
            [int(A_gpu) + i * m * k * A.itemsize for i in range(bs)],
            dtype=np.uint64)
        B_gpu_ptrs = np.array(
            [int(B_gpu) + i * k * n * B.itemsize for i in range(bs)],
            dtype=np.uint64)
        C_gpu_ptrs = np.array(
            [int(C_gpu) + i * m * n * A.itemsize for i in range(bs)],
            dtype=np.uint64)

        # Allocate device memory for arrays of pointers
        A_array_gpu = cuda.mem_alloc(A_gpu_ptrs.nbytes)
        B_array_gpu = cuda.mem_alloc(B_gpu_ptrs.nbytes)
        C_array_gpu = cuda.mem_alloc(C_gpu_ptrs.nbytes)

        # Copy arrays of pointers to device memory
        cuda.memcpy_htod(A_array_gpu, A_gpu_ptrs)
        cuda.memcpy_htod(B_array_gpu, B_gpu_ptrs)
        cuda.memcpy_htod(C_array_gpu, C_gpu_ptrs)

        # Set argument types for the kernel function
        lib_mm.batchedMatMulKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int]

        # Launch kernel
        lib_mm.batchedMatMulKernel(
            int(A_array_gpu), int(B_array_gpu), int(C_array_gpu), m, k, n, bs)

        # Synchronize device to ensure computation is complete
        cuda.Context.synchronize()

        # Copy back the result
        C = np.empty((bs, n, m), dtype=A.dtype)
        cuda.memcpy_dtoh(C, C_gpu)
        C = np.transpose(C, (0, 2, 1))

        c = tensor_from_numpy(
            np.ascontiguousarray(C),
            backend=a.backend, requires_grad=a.requires_grad()).contiguous()

        # Undo 3d if we added it.
        if both_2d:
            c = c.view(c.shape[1], c.shape[2])
        if len(ls) > 3:
            c = c.view(*ls)
        return c

    @staticmethod
    def matrix_multiply(a: Tensor, b: Tensor) -> Tensor:
        both_2d = 0
        if len(a.shape) == 2:
            a = a.contiguous().view(1, a.shape[0], a.shape[1])
            both_2d += 1
        if len(b.shape) == 2:
            b = b.contiguous().view(1, b.shape[0], b.shape[1])
            both_2d += 1
        both_2d = both_2d == 2

        ls = list(shape_broadcast(a.shape[:-2], b.shape[:-2]))
        ls.append(a.shape[-2])
        ls.append(b.shape[-1])
        assert a.shape[-1] == b.shape[-2]
        out = a.zeros(tuple(ls))

        # handle cases with more dimensions [64, 4, 32, 128] x [64, 4, 128, 32]
        more_3d = False
        if len(out.shape) > 3:
            # print(f"Debug in matmul: output shape {ls}")
            more_3d = True
            out = out.view(np.prod(out.shape[:-2]), out.shape[-2], out.shape[-1])
            nshape = out._tensor._shape
            nstrides = out._tensor._strides
            # print(f"Debug in matmul: batched dim [:-2] and get the strides {nshape, nstrides}")
        if len(a.shape) > 3:
            a = a.contiguous().view(np.prod(a.shape[:-2]), a.shape[-2], a.shape[-1])
        if len(b.shape) > 3:
            b = b.contiguous().view(np.prod(b.shape[:-2]), b.shape[-2], b.shape[-1])

        assert a.shape[0] == b.shape[0]
        assert a.shape[0] == out.shape[0]

        lib.MatrixMultiply.argtypes = [
            np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),   # out_storage
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # out_shape
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # out_strides
            np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),   # a_storage
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # a_shape
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # a_strides
            np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),   # b_storage
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # b_shape
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # b_strides
            ctypes.c_int,                                                             # batch_size
            ctypes.c_int,                                                             # out_shape[1], m
            ctypes.c_int                                                              # out_shape[2], p
        ]

        lib.MatrixMultiply.restype = None

        assert len(out._tensor._shape) == 3, f"{len(out._tensor._shape)}"
        assert len(out._tensor._strides) == 3, f"{len(out._tensor._strides)}"
        assert len(a._tensor._shape) == 3
        assert len(a._tensor._strides) == 3
        assert len(b._tensor._shape) == 3
        assert len(b._tensor._strides) == 3

        lib.MatrixMultiply(
            out._tensor._storage,
            out._tensor._shape.astype(np.int32),
            out._tensor._strides.astype(np.int32),
            a._tensor._storage,
            a._tensor._shape.astype(np.int32),
            a._tensor._strides.astype(np.int32),
            b._tensor._storage,
            b._tensor._shape.astype(np.int32),
            b._tensor._strides.astype(np.int32),
            a.shape[0],
            a.shape[1],
            b.shape[2]
        )

        # Undo 3d if we added it.
        if both_2d:
            out = out.view(out.shape[1], out.shape[2])
        if more_3d:
            out = out.view(*ls)
            # print(f"Debug in matmul: output shape {out.shape}")
        return out

    @staticmethod
    def attn_softmax_fw(inp: Tensor, mask: Tensor):
      batch_size, nhead, from_len, to_len = inp.shape
      is_dec_self_attn = False
      stream = torch.cuda.current_stream().cuda_stream

      lib_softmax.launch_attn_softmax.argtypes = [
        np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_bool,
        ctypes.c_void_p
      ]
      lib_softmax.launch_attn_softmax.restype = None

      lib_softmax.launch_attn_softmax(
        inp._tensor._storage,
        mask._tensor._storage,
        batch_size,
        nhead,
        from_len,
        to_len,
        is_dec_self_attn,
        stream
      )

      return inp

    @staticmethod
    def attn_softmax_bw(out_grad: Tensor, soft_inp: Tensor):
        #   BEGIN ASSIGN4_1_2
        assert out_grad.shape == soft_inp.shape

        if out_grad._tensor.is_contiguous():
            grad = Tensor.make(
                out_grad._tensor._storage.copy(),
                out_grad.shape,
                backend=out_grad.backend,
            )
        else:
            grad = out_grad.contiguous()

        soft = soft_inp
        if not soft._tensor.is_contiguous():
            soft = soft.contiguous()

        softmax_len = grad.shape[-1]
        rows = grad.size // softmax_len
        stream = torch.cuda.current_stream().cuda_stream

        lib_softmax.launch_attn_softmax_bw.argtypes = [
            np.ctypeslib.ndpointer(
                dtype=datatype, ndim=1, flags="C_CONTIGUOUS"
            ),
            np.ctypeslib.ndpointer(
                dtype=datatype, ndim=1, flags="C_CONTIGUOUS"
            ),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib_softmax.launch_attn_softmax_bw.restype = None

        lib_softmax.launch_attn_softmax_bw(
            grad._tensor._storage,
            soft._tensor._storage,
            rows,
            softmax_len,
            stream,
        )

        return grad

        # raise("Not implemented")
        #   END ASSIGN4_1_2

    @staticmethod
    def layernorm_fw(inp: Tensor, gamma: Tensor, beta: Tensor):
        #   BEGIN ASSIGN4_2_1

        assert len(inp.shape) == 2

        batch_size, hidden_dim = inp.shape
        assert hidden_dim % 4 == 0
        assert gamma.shape == beta.shape == (hidden_dim,)

        if not inp._tensor.is_contiguous():
            inp = inp.contiguous()
        if not gamma._tensor.is_contiguous():
            gamma = gamma.contiguous()
        if not beta._tensor.is_contiguous():
            beta = beta.contiguous()

        out = inp.zeros(inp.shape)
        var = inp.zeros((batch_size,))
        mean = inp.zeros((batch_size,))

        stream = torch.cuda.current_stream().cuda_stream

        ptr = np.ctypeslib.ndpointer(
            dtype=datatype, ndim=1, flags="C_CONTIGUOUS"
        )

        lib_layernorm.launch_layernorm.argtypes = [
            ptr, ptr, ptr, ptr, ptr, ptr,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib_layernorm.launch_layernorm.restype = None

        lib_layernorm.launch_layernorm(
            out._tensor._storage,
            var._tensor._storage,
            mean._tensor._storage,
            inp._tensor._storage,
            gamma._tensor._storage,
            beta._tensor._storage,
            batch_size,
            hidden_dim,
            stream,
        )

        return out, var, mean

        # raise("Not implemented")
        #   END ASSIGN4_2_1

    @staticmethod
    def layernorm_bw(out_grad: Tensor, inp: Tensor, gamma: Tensor, beta: Tensor, var: Tensor, mean: Tensor):
        #   BEGIN ASSIGN4_2_2

        assert len(inp.shape) == 2
        assert out_grad.shape == inp.shape

        batch_size, hidden_dim = inp.shape
        assert hidden_dim % 4 == 0 and hidden_dim <= 4096
        assert gamma.shape == beta.shape == (hidden_dim,)
        assert var.shape == mean.shape == (batch_size,)

        if not out_grad._tensor.is_contiguous():
            out_grad = out_grad.contiguous()
        if not inp._tensor.is_contiguous():
            inp = inp.contiguous()
        if not gamma._tensor.is_contiguous():
            gamma = gamma.contiguous()
        if not beta._tensor.is_contiguous():
            beta = beta.contiguous()
        if not var._tensor.is_contiguous():
            var = var.contiguous()
        if not mean._tensor.is_contiguous():
            mean = mean.contiguous()

        inp_grad = inp.zeros(inp.shape)
        gamma_grad = gamma.zeros(gamma.shape)
        beta_grad = beta.zeros(beta.shape)

        stream = torch.cuda.current_stream().cuda_stream

        ptr = np.ctypeslib.ndpointer(
            dtype=datatype, ndim=1, flags="C_CONTIGUOUS"
        )

        lib_layernorm.launch_layernorm_bw.argtypes = [
            ptr, ptr, ptr,
            ptr, ptr, ptr, ptr, ptr, ptr,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib_layernorm.launch_layernorm_bw.restype = None

        lib_layernorm.launch_layernorm_bw(
            gamma_grad._tensor._storage,
            beta_grad._tensor._storage,
            inp_grad._tensor._storage,
            out_grad._tensor._storage,
            inp._tensor._storage,
            gamma._tensor._storage,
            beta._tensor._storage,
            var._tensor._storage,
            mean._tensor._storage,
            batch_size,
            hidden_dim,
            stream,
            stream,
        )

        return inp_grad, gamma_grad, beta_grad

        # raise("Not implemented")
        #   END ASSIGN4_2_2

    @staticmethod
    def latent_rope(
        x: Tensor, start: int = 0,
        base: float = 10000.0, inverse: bool = False
    ) -> Tensor:

        from pathlib import Path

        lib_path: Path = Path(__file__).parent / "cuda_kernels" / "latent_rope.so"
        lib_rope = ctypes.CDLL(str(lib_path))

        T, R = x.shape[-2:]
        assert R % 2 == 0

        data: np.ndarray = np.ascontiguousarray(
            x.to_numpy(), dtype = np.float32
        ).reshape(-1)
        result: np.ndarray = np.empty_like(data)

        num_vectors: int = x.size // R

        lib_rope.launch_latent_rope.argtypes = [
            np.ctypeslib.ndpointer(dtype = np.float32, ndim = 1, flags = "C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype = np.float32, ndim = 1, flags = "C_CONTIGUOUS"),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_bool
        ]
        lib_rope.launch_latent_rope.restype = ctypes.c_int

        status: int = lib_rope.launch_latent_rope(
            data, result, num_vectors, T, R, start, base, inverse
        )

        if status != 0:
            raise RuntimeError(f"latent RoPE CUDA kernel failed with error code {status}")

        return tensor_from_numpy(
            result.reshape(x.shape), backend = x.backend
        )

    @staticmethod
    def tucker_decode(
        Q: Tensor, K: Tensor, V: Tensor, scale: float
    ) -> Tensor:
        '''
        fused single-token Tucker attention using the compressed KV cache

        Q: (B, H, 1, key_rank)
        K: (B, T, key_rank)
        V: (B, T, value_rank)
        output: (B, H, 1, value_rank)

        only intended for inference; no backward pass
        '''

        from pathlib import Path

        B, H, Tq, key_rank = Q.shape
        Bk, Tk, Rk = K.shape
        Bv, Tv, value_rank = V.shape

        assert Tq == 1
        assert B == Bk == Bv
        assert Tk == Tv and Tk > 0
        assert key_rank == Rk
        assert 0 < key_rank <= 128
        assert 0 < value_rank <= 128

        lib_path: Path = Path(__file__).parent / "cuda_kernels" / "tucker_decode.so"
        lib_decode = ctypes.CDLL(str(lib_path))

        Q_data: np.ndarray = \
            np.ascontiguousarray(Q.to_numpy(), dtype = np.float32).reshape(-1)
        K_data: np.ndarray = \
            np.ascontiguousarray(K.to_numpy(), dtype = np.float32).reshape(-1)
        V_data: np.ndarray = \
            np.ascontiguousarray(V.to_numpy(), dtype = np.float32).reshape(-1)

        output: np.ndarray = np.empty(B * H * value_rank, dtype = np.float32)

        float_pointer = np.ctypeslib.ndpointer(
            dtype = np.float32, ndim = 1, flags = "C_CONTIGUOUS"
        )

        lib_decode.launch_tucker_decode.argtypes = [
            float_pointer,  # Q
            float_pointer,  # K
            float_pointer,  # V
            float_pointer,  # output
            ctypes.c_int,   # batch_size
            ctypes.c_int,   # n_head
            ctypes.c_int,   # seq_len
            ctypes.c_int,   # key_rank
            ctypes.c_int,   # value_rank
            ctypes.c_float  # scale
        ]
        lib_decode.launch_tucker_decode.restype = ctypes.c_int

        status: int = lib_decode.launch_tucker_decode(
            Q_data, K_data, V_data, output,
            B, H, Tk, key_rank, value_rank, scale
        )

        if status != 0:
            raise RuntimeError(f"Tucker decode CUDA kernel failed with error code {status}")

        return tensor_from_numpy(
            output.reshape(B, H, 1, value_rank),
            backend = Q.backend
        )