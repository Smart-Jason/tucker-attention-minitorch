
#include <cuda_runtime.h>
#include <cmath>
#include "includes/block_reduce.h"

using namespace lightseq::cuda;

constexpr int NUM_LANES = 32;
constexpr int NUM_WARPS = 16;
constexpr int MAX_RANK = 128;
constexpr int ELEMS_PER_LANE = MAX_RANK / NUM_LANES;

// -------------------------------------------------------------

__global__ void tucker_decode_kernel(
    const float* Q, const float* K, const float* V,
    float* output, int n_head, int seq_len,
    int key_rank, int value_rank, float scale
) {

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const int head = blockIdx.x;
    const int batch = blockIdx.y;

    // Q: (B, H, 1, key_rank)
    // K: (B, seq_len, key_rank)
    // V: (B, seq_len, value_rank)
    // output: (B, H, 1, value_rank)

    const float* q = Q + (batch * n_head + head) * key_rank;
    const float* k = K + (size_t)batch * seq_len * key_rank;
    const float* v = V + (size_t)batch * seq_len * value_rank;

    float* out = output + (batch * n_head + head) * value_rank;

    // each warp maintains its own online softmax statistics
    __shared__ float warp_max[NUM_WARPS];
    __shared__ float warp_sum[NUM_WARPS];
    __shared__ float warp_output[NUM_WARPS][MAX_RANK];

    float running_max = REDUCE_FLOAT_INF_NEG;
    float running_sum = 0.0f;

    float q_reg[ELEMS_PER_LANE];
    float acc[ELEMS_PER_LANE];

    // load and scale the query once, keeping it in registers
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_LANE; i++) {
        int coord = lane + i * NUM_LANES;
        q_reg[i] = coord < key_rank ? q[coord] * scale : 0.0f;
        acc[i] = 0.0f;
    }

    // each warp processes a disjoint subset of cached tokens
    for (int token = warp; token < seq_len; token += NUM_WARPS) {

        const float* k_row = k + (size_t)token * key_rank;
        const float* v_row = v + (size_t)token * value_rank;

        // compute the scaled dot product with the current key
        float score = 0.0f;

        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; i++) {
            int coord = lane + i * NUM_LANES;
            if (coord < key_rank) {
                score += q_reg[i] * k_row[coord];
            }
        }

        warpReduce<ReduceType::kSum, 1>(&score);

        // update the online softmax statistics
        // handle the first token explicitly because the HW4 negative
        // infinity constant is finite rather than true negative infinity
        float new_max = running_sum == 0.0f
                        ? score
                        : fmaxf(running_max, score);

        float old_scale = running_sum == 0.0f
                          ? 0.0f
                          : expf(running_max - new_max);

        float new_scale = expf(score - new_max);

        running_sum = running_sum * old_scale + new_scale;

        // rescale the existing weighted sum and incorporate the new value
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; i++) {
            int coord = lane + i * NUM_LANES;
            if (coord < value_rank) {
                acc[i] = acc[i] * old_scale + new_scale * v_row[coord];
            }
        }

        running_max = new_max;
    }

    // write each warp's partial results to shared memory
    if (lane == 0) {
        warp_max[warp] = running_max;
        warp_sum[warp] = running_sum;
    }

    #pragma unroll
    for (int i = 0; i < ELEMS_PER_LANE; i++) {
        int coord = lane + i * NUM_LANES;
        if (coord < value_rank) {
            warp_output[warp][coord] = acc[i];
        }
    }

    __syncthreads();

    // each participating thread produces one output coordinate
    const int coord = warp * NUM_LANES + lane;

    if (coord >= value_rank) return;

    // find the global maximum across nonempty warps
    float block_max = -CUDART_INF_F;

    #pragma unroll
    for (int w = 0; w < NUM_WARPS; w++) {
        if (warp_sum[w] > 0.0f) {
            block_max = fmaxf(block_max, warp_max[w]);
        }
    }

    // merge the partial softmax results using the global maximum
    float denominator = 0.0f;
    float numerator = 0.0f;

    #pragma unroll
    for (int w = 0; w < NUM_WARPS; w++) {
        if (warp_sum[w] > 0.0f) {
            float weight = expf(warp_max[w] - block_max);
            denominator += weight * warp_sum[w];
            numerator += weight * warp_output[w][coord];
        }
    }

    out[coord] = __fdividef(numerator, denominator);
}

// -------------------------------------------------------------

extern "C" int launch_tucker_decode(
    const float* Q, const float* K, const float* V,
    float* output, int batch_size, int n_head,
    int seq_len, int key_rank, int value_rank, float scale
) {

    if (
        batch_size <= 0 || n_head <= 0 || seq_len <= 0 ||
        key_rank <= 0 || key_rank > MAX_RANK ||
        value_rank <= 0 || value_rank > MAX_RANK
    ) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const size_t q_bytes =
        (size_t)batch_size * n_head * key_rank * sizeof(float);
    const size_t k_bytes =
        (size_t)batch_size * seq_len * key_rank * sizeof(float);
    const size_t v_bytes =
        (size_t)batch_size * seq_len * value_rank * sizeof(float);
    const size_t out_bytes =
        (size_t)batch_size * n_head * value_rank * sizeof(float);

    float* d_Q = nullptr;
    float* d_K = nullptr;
    float* d_V = nullptr;
    float* d_output = nullptr;

    dim3 grid(n_head, batch_size);
    dim3 block(NUM_LANES, NUM_WARPS);

    cudaError_t status;

    // allocate device memory
    status = cudaMalloc(&d_Q, q_bytes);
    if (status != cudaSuccess) goto cleanup;

    status = cudaMalloc(&d_K, k_bytes);
    if (status != cudaSuccess) goto cleanup;

    status = cudaMalloc(&d_V, v_bytes);
    if (status != cudaSuccess) goto cleanup;

    status = cudaMalloc(&d_output, out_bytes);
    if (status != cudaSuccess) goto cleanup;

    // transfer compressed tensors without expanding the head dimension
    status = cudaMemcpy(d_Q, Q, q_bytes, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) goto cleanup;

    status = cudaMemcpy(d_K, K, k_bytes, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) goto cleanup;

    status = cudaMemcpy(d_V, V, v_bytes, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) goto cleanup;

    tucker_decode_kernel<<<grid, block>>>(
        d_Q, d_K, d_V, d_output,
        n_head, seq_len, key_rank, value_rank, scale
    );

    status = cudaGetLastError();
    if (status != cudaSuccess) goto cleanup;

    status = cudaDeviceSynchronize();
    if (status != cudaSuccess) goto cleanup;

    status = cudaMemcpy(
        output, d_output, out_bytes, cudaMemcpyDeviceToHost
    );

cleanup:
    if (d_Q != nullptr) cudaFree(d_Q);
    if (d_K != nullptr) cudaFree(d_K);
    if (d_V != nullptr) cudaFree(d_V);
    if (d_output != nullptr) cudaFree(d_output);

    return static_cast<int>(status);
}
