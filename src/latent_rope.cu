#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

#define THREADS_PER_BLOCK 256

// -------------------------------------------------------------

__global__ void latent_rope_kernel(
    const float* input, float* output,
    int num_vectors, int seq_len, int rank,
    int start, float base, bool inverse
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs_per_vector = rank / 2;
    int num_pairs = num_vectors * pairs_per_vector;

    if (idx >= num_pairs) return;

    int vector_idx = idx / pairs_per_vector;
    int pair_idx = idx % pairs_per_vector;
    int position = start + vector_idx % seq_len;

    // compute the rotation angle in the latent key space
    // Ensure we use higher precision here to avoid errors
    double frequency = pow(static_cast<double>(base), -2.0 * pair_idx / rank);
    double angle = position * frequency;

    if (inverse) angle = -angle;

    double sin_phase, cos_phase;
    sincos(angle, &sin_phase, &cos_phase);
    float sin_angle = static_cast<float>(sin_phase);
    float cos_angle = static_cast<float>(cos_phase);

    int offset = vector_idx * rank + 2 * pair_idx;

    float even = input[offset];
    float odd = input[offset + 1];

    // rotate adjacent coordinates
    output[offset] = even * cos_angle - odd * sin_angle;
    output[offset + 1] = even * sin_angle + odd * cos_angle;
}

// -------------------------------------------------------------

extern "C" int launch_latent_rope(
    const float* input, float* output,
    int num_vectors, int seq_len, int rank,
    int start, float base, bool inverse
) {
    if (rank <= 0 || rank % 2 != 0 || seq_len <= 0 ||
        num_vectors <= 0 || start < 0 || base <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    float* d_input = nullptr;
    float* d_output = nullptr;

    size_t num_bytes = static_cast<size_t>(num_vectors)
                       * rank * sizeof(float);

    int num_pairs = num_vectors * (rank / 2);
    int num_blocks = (num_pairs + THREADS_PER_BLOCK - 1)
                     / THREADS_PER_BLOCK;

    cudaError_t status;

    status = cudaMalloc(&d_input, num_bytes);
    if (status != cudaSuccess) goto cleanup;

    status = cudaMalloc(&d_output, num_bytes);
    if (status != cudaSuccess) goto cleanup;

    status = cudaMemcpy(
        d_input, input, num_bytes,
        cudaMemcpyHostToDevice
    );
    if (status != cudaSuccess) goto cleanup;

    latent_rope_kernel<<<num_blocks, THREADS_PER_BLOCK>>>(
        d_input, d_output,
        num_vectors, seq_len, rank,
        start, base, inverse
    );

    status = cudaGetLastError();
    if (status != cudaSuccess) goto cleanup;

    status = cudaDeviceSynchronize();
    if (status != cudaSuccess) goto cleanup;

    status = cudaMemcpy(
        output, d_output, num_bytes,
        cudaMemcpyDeviceToHost
    );

cleanup:
    if (d_input != nullptr) cudaFree(d_input);
    if (d_output != nullptr) cudaFree(d_output);

    return static_cast<int>(status);
}