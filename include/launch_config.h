#ifndef COMPAR2627_LAUNCH_CONFIG_H
#define COMPAR2627_LAUNCH_CONFIG_H

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

/**
 * @brief Read the optional CUDA_BLOCK_SIZE override for a benchmark process.
 * @param[in] default_size Kernel-specific thread count used without an override.
 * @return The selected number of threads per block.
 * @note Invalid overrides terminate the process. Whole warps are required
 *       for the full-mask shuffle reductions.
 */
inline int configured_block_size(int default_size) {
    const char* setting = std::getenv("CUDA_BLOCK_SIZE");
    if (setting == nullptr) return default_size;

    char* end = nullptr;
    const long size = std::strtol(setting, &end, 10);
    if (end == setting || *end != '\0' || size < 32 || size > 1024 || size % 32 != 0) {
        std::fprintf(stderr, "CUDA_BLOCK_SIZE must be a multiple of 32 in [32, 1024]\n");
        std::exit(EXIT_FAILURE);
    }
    return static_cast<int>(size);
}

/**
 * @brief Select a launch size and optionally report theoretical occupancy.
 * @tparam Kernel CUDA kernel pointer type.
 * @param[in] kernel Kernel whose resource limits determine occupancy.
 * @param[in] default_size Thread count used when CUDA_BLOCK_SIZE is unset.
 * @param[in] name Label printed when CUDA_REPORT_OCCUPANCY is set.
 * @return The selected thread count for a kernel using static shared memory.
 */
template<typename Kernel>
int launch_block_size(Kernel kernel, int default_size, const char* name) {
    // Each launcher caches this result before its first timed iteration.
    const int block_size = configured_block_size(default_size);
    if (std::getenv("CUDA_REPORT_OCCUPANCY") == nullptr) return block_size;

    // This estimates resident warps from resource limits. A small grid can
    // leave SMs idle even when the occupancy estimate reaches 100%.
    int device;
    int threads_per_sm;
    int blocks_per_sm;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device)
            != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, block_size, 0)
            != cudaSuccess) {
        std::fprintf(stderr, "%s: could not query occupancy for block size %d\n", name, block_size);
        std::exit(EXIT_FAILURE);
    }
    std::printf("%s: block=%d, theoretical occupancy=%.1f%% (%d blocks/SM)\n",
                name, block_size, 100.0 * blocks_per_sm * block_size / threads_per_sm, blocks_per_sm);
    return block_size;
}

#endif
