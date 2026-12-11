#ifndef COMPAR2627_BLOCK_REDUCE_CUH
#define COMPAR2627_BLOCK_REDUCE_CUH

#include <cuda_runtime.h>

/**
 * @brief Add two partial sums during a reduction.
 */
struct Sum {
    __device__ float operator()(float a, float b) const { return a + b; }
};

/**
 * @brief Select the larger of two partial maxima.
 */
struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

/**
 * @brief Combine values across a full warp using XOR shuffles.
 * @tparam Combine Binary operation used at each shuffle step.
 * @param[in] value Contribution from the calling lane.
 * @param[in] combine Reduction operation.
 * @return The same reduced value in every lane.
 * @pre All 32 lanes must participate because the shuffle mask is full.
 */
template<typename Combine>
__device__ float warp_reduce(float value, Combine combine) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = combine(value, __shfl_xor_sync(0xffffffff, value, offset));
    }
    return value;
}

/**
 * @brief Reduce per-thread contributions using one shared value per warp.
 * @tparam Combine Binary operation used within and across warps.
 * @param[in] value Contribution from the calling thread.
 * @param[in] identity Neutral value for unused lanes in the final warp reduction.
 * @param[out] scratch Shared workspace of at least 33 floats, reusable on return.
 * @param[in] combine Reduction operation.
 * @return The block-wide result in every thread.
 * @pre All threads in a one-dimensional block of whole warps must participate.
 */
template<typename Combine>
__device__ float block_reduce(float value, float identity, float* scratch, Combine combine) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    value = warp_reduce(value, combine);
    if (lane == 0) scratch[warp] = value;
    __syncthreads();

    // Slots 0 through 31 hold one partial per warp. Slot 32 broadcasts the
    // combined result, so no lane overwrites a partial still being read.
    if (warp == 0) {
        value = lane < blockDim.x / 32 ? scratch[lane] : identity;
        value = warp_reduce(value, combine);
        if (lane == 0) scratch[32] = value;
    }
    __syncthreads();

    value = scratch[32];
    __syncthreads();
    return value;
}

#endif
