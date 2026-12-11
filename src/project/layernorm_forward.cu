/**
 * @file
 * @brief Normalize each row and apply per-channel scale and bias.
 */
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "launch_config.h"
#include "block_reduce.cuh"

/**
 * @brief Baseline: one thread computes the mean, variance and affine transform for a row.
 *
 * @param[out] out Output tensor [rows, C].
 * @param[in] inp Input tensor [rows, C].
 * @param[in] weight Scale vector of length C.
 * @param[in] bias Bias vector of length C.
 * @param[in] rows Number of independent rows.
 * @param[in] C Number of channels per row.
 * @param[in] eps Stabilizer added to the variance before taking the square root.
 */
__global__ static void layernorm_forward_kernel(float* out, const float* inp,
                                           const float* weight, const float* bias,
                                           int rows, int C, float eps) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* x = inp + static_cast<size_t>(row) * C;
    float* y = out + static_cast<size_t>(row) * C;
    float mean = 0.0f;
    for (int c = 0; c < C; ++c) mean += x[c];
    mean /= C;

    float variance = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float delta = x[c] - mean;
        variance += delta * delta;
    }
    const float inv_std = rsqrtf(variance / C + eps);
    for (int c = 0; c < C; ++c) {
        y[c] = (x[c] - mean) * inv_std * weight[c] + bias[c];
    }
}

/**
 * @brief Optimized: a block owns one token. Adjacent lanes read consecutive channels, and
 * every thread participates in both reductions, even when C is small.
 *
 * @param[out] out Output tensor [rows, C].
 * @param[in] inp Input tensor [rows, C].
 * @param[in] weight Scale vector of length C.
 * @param[in] bias Bias vector of length C.
 * @param[in] C Number of channels per row.
 * @param[in] eps Stabilizer added to the variance before taking the square root.
 */
__global__ static void layernorm_parallel(float* out, const float* inp,
                                          const float* weight, const float* bias, int C, float eps) {
    __shared__ float scratch[33];
    const float* x = inp + static_cast<size_t>(blockIdx.x) * C;
    float* y = out + static_cast<size_t>(blockIdx.x) * C;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += x[c];
    const float mean = block_reduce(sum, 0.0f, scratch, Sum{}) / C;

    // Center the values first to avoid cancellation in E[x^2] - E[x]^2.
    float squared = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float delta = x[c] - mean;
        squared += delta * delta;
    }
    const float inv_std = rsqrtf(block_reduce(squared, 0.0f, scratch, Sum{}) / C + eps);

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        y[c] = (x[c] - mean) * inv_std * weight[c] + bias[c];
    }
}

void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    switch (version) {
        case 1: {
            static const int block = launch_block_size(layernorm_forward_kernel, 128, "layernorm v1");
            const int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        case 2: {
            static const int block = launch_block_size(layernorm_parallel, 128, "layernorm v2");
            layernorm_parallel<<<rows, block>>>(d_out, d_inp, d_weight, d_bias, C, eps);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
