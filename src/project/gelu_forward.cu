/**
 * @file
 * @brief Apply the GPT-2 GELU approximation element by element.
 */
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include "project.h"
#include "launch_config.h"

/**
 * @brief Evaluate the tanh approximation shared by both GELU kernels.
 * @param[in] x Input activation.
 * @return The transformed activation.
 */
__device__ static float gelu_value(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f *
                                   (x + 0.044715f * x * x * x)));
}

/**
 * @brief Baseline: adjacent threads evaluate the GPT-2 tanh approximation on adjacent
 * inputs.
 *
 * @param[out] out Output tensor [N].
 * @param[in] inp Input tensor [N].
 * @param[in] N Number of elements.
 */
__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = gelu_value(inp[i]);
}

/**
 * @brief Optimized: each thread owns four consecutive floats. Vector access reduces the
 * number of load and store instructions while moving the same bytes.
 * @pre All buffers must be aligned for float4 access.
 *
 * @param[out] out Output tensor [N].
 * @param[in] inp Input tensor [N].
 * @param[in] N Number of elements.
 */
__global__ static void gelu_vectorized(float* out, const float* inp, int N) {
    const int first = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (first >= N) return;
    if (N - first >= 4) {
        const float4 x = reinterpret_cast<const float4*>(inp)[first / 4];
        reinterpret_cast<float4*>(out)[first / 4] =
            make_float4(gelu_value(x.x), gelu_value(x.y), gelu_value(x.z), gelu_value(x.w));
    } else {
        // Only the last thread can own a partial vector. Avoid reading past N.
        for (int i = first; i < N; ++i) out[i] = gelu_value(inp[i]);
    }
}

void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    // A sliced device buffer can lose the alignment required by float4.
    const auto alignment = reinterpret_cast<std::uintptr_t>(d_out) |
                           reinterpret_cast<std::uintptr_t>(d_inp);
    const int selected = (version == 2 && alignment % alignof(float4) != 0) ? 1 : version;
    switch (selected) {
        case 1: {
            static const int block = launch_block_size(gelu_forward_kernel, 256, "gelu v1");
            const int grid = (N + block - 1) / block;
            gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            break;
        }

        case 2: {
            static const int block = launch_block_size(gelu_vectorized, 64, "gelu v2");
            const int vector_grid = (N + 4 * block - 1) / (4 * block);
            gelu_vectorized<<<vector_grid, block>>>(d_out, d_inp, N);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
