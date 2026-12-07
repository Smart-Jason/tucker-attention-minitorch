#!/bin/bash
set -e
mkdir -p minitorch/cuda_kernels
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
nvcc -O3 -o minitorch/cuda_kernels/softmax_kernel.so --shared src/softmax_kernel.cu -Xcompiler -fPIC
nvcc -O3 -o minitorch/cuda_kernels/layernorm_kernel.so --shared src/layernorm_kernel.cu -Xcompiler -fPIC
nvcc -O3 -o minitorch/cuda_kernels/latent_rope.so --shared src/latent_rope.cu -Xcompiler -fPIC
nvcc -O3 -o minitorch/cuda_kernels/tucker_decode.so --shared src/tucker_decode.cu -Xcompiler -fPIC