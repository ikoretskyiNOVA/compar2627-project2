/**
 * @file
 * @brief Compute causal scaled dot-product attention for each head.
 */
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "launch_config.h"
#include "block_reduce.cuh"

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence

/**
 * @brief Baseline: flatten (batch, head, token) into the thread index. Each thread stores
 * scores only for its query and visits keys up to the query token.
 *
 * @param[out] out Output tensor [B, T, NH, HS].
 * @param[in] q Query tensor [B, T, NH, HS].
 * @param[in] k Key tensor [B, T, NH, HS].
 * @param[in] v Value tensor [B, T, NH, HS].
 * @param[in] B Number of sequences in the batch.
 * @param[in] T Sequence length, at most 256.
 * @param[in] NH Number of heads per token.
 * @param[in] HS Number of channels per head.
 */
__global__ static void attention_forward_kernel(float* out, const float* q, const float* k,
                                           const float* v, int B, int T, int NH, int HS) {
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= B * T * NH) return;
    const int batch = query / (NH * T);
    const int head = query / T % NH;
    const int token = query % T;
    const int channels = NH * HS;
    const size_t head_offset = static_cast<size_t>(batch) * T * channels + head * HS;
    const size_t query_offset = head_offset + static_cast<size_t>(token) * channels;
    const float* query_vector = q + query_offset;
    float scores[MAX_T];
    float maximum = -CUDART_INF_F;
    const float scale = rsqrtf(static_cast<float>(HS));

    for (int key = 0; key <= token; ++key) {
        const float* key_vector = k + head_offset + static_cast<size_t>(key) * channels;
        float dot = 0.0f;
        for (int s = 0; s < HS; ++s) dot += query_vector[s] * key_vector[s];
        scores[key] = dot * scale;
        maximum = fmaxf(maximum, scores[key]);
    }

    float sum = 0.0f;
    for (int key = 0; key <= token; ++key) {
        scores[key] = expf(scores[key] - maximum);
        sum += scores[key];
    }
    for (int key = 0; key <= token; ++key) scores[key] /= sum;

    float* result = out + query_offset;
    for (int s = 0; s < HS; ++s) {
        float value = 0.0f;
        for (int key = 0; key <= token; ++key) {
            value += scores[key] * v[head_offset + static_cast<size_t>(key) * channels + s];
        }
        result[s] = value;
    }
}

/**
 * @brief Compute one causal query per warp for 64-channel heads.
 *
 * Warps reuse tiles of eight keys and values. Each lane maintains two
 * output channels and updates the softmax normalization online.
 *
 * @param[out] out Output tensor [B, T, NH, 64].
 * @param[in] q Query tensor [B, T, NH, 64].
 * @param[in] k Key tensor [B, T, NH, 64].
 * @param[in] v Value tensor [B, T, NH, 64].
 * @param[in] T Sequence length, at most 256.
 * @param[in] NH Number of heads per token.
 */
__global__ static void attention_tiled_64(float* out, const float* q, const float* k,
                                          const float* v, int T, int NH) {
    constexpr int HS = 64;
    constexpr int tile_keys = 8;
    __shared__ float keys[tile_keys][HS];
    __shared__ float values[tile_keys][HS];

    const int warps = blockDim.x / 32;
    // Consecutive blocks cover successive query tiles of the same head.
    const int tiles_per_head = (T + warps - 1) / warps;
    const int batch_head = blockIdx.x / tiles_per_head;
    const int first_query = (blockIdx.x % tiles_per_head) * warps;
    const int token = first_query + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int channels = NH * HS;
    const size_t head_offset = static_cast<size_t>(batch_head / NH) * T * channels
                               + (batch_head % NH) * HS;
    const size_t query_offset = head_offset + static_cast<size_t>(token) * channels;
    // Inactive warps still load tiles and participate in both barriers.
    const bool active = token < T;
    const float q0 = active ? q[query_offset + lane] : 0.0f;
    const float q1 = active ? q[query_offset + lane + 32] : 0.0f;

    float maximum = -CUDART_INF_F;
    float sum = 0.0f;
    float accum0 = 0.0f;
    float accum1 = 0.0f;
    // No warp in this block needs a key beyond its final valid query.
    const int last_query = min(first_query + warps - 1, T - 1);
    for (int first_key = 0; first_key <= last_query; first_key += tile_keys) {
        const int count = min(tile_keys, last_query - first_key + 1);
        for (int i = threadIdx.x; i < count * HS; i += blockDim.x) {
            const int key = i / HS;
            const int channel = i % HS;
            const size_t offset = head_offset + static_cast<size_t>(first_key + key) * channels
                                  + channel;
            keys[key][channel] = k[offset];
            values[key][channel] = v[offset];
        }
        __syncthreads();

        if (active) {
            // Each warp masks future keys independently within the shared tile.
            const int visible = min(count, token - first_key + 1);
            for (int key = 0; key < visible; ++key) {
                const float dot = q0 * keys[key][lane] + q1 * keys[key][lane + 32];
                // The two products per lane cover 64 channels. Scale by 1/sqrt(64).
                const float score = warp_reduce(dot, Sum{}) * 0.125f;
                // Rescale the old numerator and denominator to the new maximum.
                const float next_maximum = fmaxf(maximum, score);
                const float old_scale = expf(maximum - next_maximum);
                const float weight = expf(score - next_maximum);
                sum = sum * old_scale + weight;
                accum0 = accum0 * old_scale + weight * values[key][lane];
                accum1 = accum1 * old_scale + weight * values[key][lane + 32];
                maximum = next_maximum;
            }
        }
        __syncthreads();
    }

    if (active) {
        out[query_offset + lane] = accum0 / sum;
        out[query_offset + lane + 32] = accum1 / sum;
    }
}

void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    if (T > MAX_T) {
        std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                  << ", bump MAX_T in attention_forward.cu" << std::endl;
        std::exit(1);
    }
    const int total = B * NH * T;

    // The tiled kernel keeps exactly two channels per lane.
    const int selected = (version == 2 && HS != 64) ? 1 : version;
    switch (selected) {
        case 1: {
            static const int block = launch_block_size(attention_forward_kernel, 128, "attention v1");
            const int grid = (total + block - 1) / block;
            attention_forward_kernel<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;
        }

        case 2: {
            static const int block = launch_block_size(attention_tiled_64, 256, "attention v2");
            const int queries = block / 32;
            const int tiled_grid = B * NH * ((T + queries - 1) / queries);
            attention_tiled_64<<<tiled_grid, block>>>(d_out, d_q, d_k, d_v, T, NH);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
