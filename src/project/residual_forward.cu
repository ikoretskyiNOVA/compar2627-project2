/**
 * @file
 * @brief Add two residual branches element by element.
 */
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include "project.h"
#include "launch_config.h"

/**
 * @brief Baseline: adjacent threads add adjacent elements of the two residual branches.
 *
 * @param[out] out Output tensor [N].
 * @param[in] a First input vector of length N.
 * @param[in] b Second input vector of length N.
 * @param[in] N Number of elements.
 */
__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

/**
 * @brief Optimized: each thread owns four consecutive floats. Vector access reduces the
 * number of load and store instructions while moving the same bytes.
 * @pre All buffers must be aligned for float4 access.
 *
 * @param[out] out Output tensor [N].
 * @param[in] a First input vector of length N.
 * @param[in] b Second input vector of length N.
 * @param[in] N Number of elements.
 */
__global__ static void residual_vectorized(float* out, const float* a, const float* b, int N) {
    const int first = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (first >= N) return;
    if (N - first >= 4) {
        const float4 x = reinterpret_cast<const float4*>(a)[first / 4];
        const float4 y = reinterpret_cast<const float4*>(b)[first / 4];
        reinterpret_cast<float4*>(out)[first / 4] =
            make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    } else {
        // Only the last thread can own a partial vector. Avoid reading past N.
        for (int i = first; i < N; ++i) out[i] = a[i] + b[i];
    }
}

void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    // A sliced device buffer can lose the alignment required by float4.
    const auto alignment = reinterpret_cast<std::uintptr_t>(d_out) |
                           reinterpret_cast<std::uintptr_t>(d_a) |
                           reinterpret_cast<std::uintptr_t>(d_b);
    const int selected = (version == 2 && alignment % alignof(float4) != 0) ? 1 : version;
    switch (selected) {
        case 1: {
            static const int block = launch_block_size(residual_forward_kernel, 256, "residual v1");
            const int grid = (N + block - 1) / block;
            residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            break;
        }

        case 2: {
            static const int block = launch_block_size(residual_vectorized, 256, "residual v2");
            const int vector_grid = (N + 4 * block - 1) / (4 * block);
            residual_vectorized<<<vector_grid, block>>>(d_out, d_a, d_b, N);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());

}
