/**
 * @file
 * @brief Compute a stable probability distribution across each row.
 */
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "launch_config.h"
#include "block_reduce.cuh"

/**
 * @brief Baseline: each thread normalizes one row. Subtracting the maximum keeps all
 * exponential arguments nonpositive.
 *
 * @param[out] out Output tensor [rows, C].
 * @param[in] inp Input tensor [rows, C].
 * @param[in] rows Number of independent rows.
 * @param[in] C Number of channels per row.
 */
__global__ static void softmax_forward_kernel(float* out, const float* inp, int rows, int C) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* x = inp + static_cast<size_t>(row) * C;
    float* y = out + static_cast<size_t>(row) * C;
    float maximum = x[0];
    for (int c = 1; c < C; ++c) maximum = fmaxf(maximum, x[c]);

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        y[c] = expf(x[c] - maximum);
        sum += y[c];
    }
    for (int c = 0; c < C; ++c) y[c] /= sum;
}

/**
 * @brief Optimized: one block reduces each row. Threads with no columns contribute negative
 * infinity to the maximum and zero to the sum.
 *
 * @param[out] out Output tensor [rows, C].
 * @param[in] inp Input tensor [rows, C].
 * @param[in] C Number of channels per row.
 */
__global__ static void softmax_parallel(float* out, const float* inp, int C) {
    __shared__ float scratch[33];
    const float* x = inp + static_cast<size_t>(blockIdx.x) * C;
    float* y = out + static_cast<size_t>(blockIdx.x) * C;

    float maximum = -CUDART_INF_F;
    for (int c = threadIdx.x; c < C; c += blockDim.x) maximum = fmaxf(maximum, x[c]);
    maximum = block_reduce(maximum, -CUDART_INF_F, scratch, Maximum{});

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        y[c] = expf(x[c] - maximum);
        sum += y[c];
    }
    // Reuse the exponentials in the output buffer once the row sum is known.
    sum = block_reduce(sum, 0.0f, scratch, Sum{});

    for (int c = threadIdx.x; c < C; c += blockDim.x) y[c] /= sum;
}

void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C) {
    switch (version) {
        case 1: {
            static const int block = launch_block_size(softmax_forward_kernel, 128, "softmax v1");
            const int grid = (rows + block - 1) / block;
            softmax_forward_kernel<<<grid, block>>>(d_out, d_inp, rows, C);
            break;
        }

        case 2: {
            static const int block = launch_block_size(softmax_parallel, 256, "softmax v2");
            softmax_parallel<<<rows, block>>>(d_out, d_inp, C);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
