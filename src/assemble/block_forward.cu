/**
 * @file
 * @brief Benchmark a pre-LayerNorm transformer block and verify it against the CPU.
 *
 * Usage: @c block_forward followed by optional version, device and pipeline arguments.
 * The device selects CPU timing or GPU timing with an untimed CPU comparison.
 */
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include "project.h"
#include "reference.h"
#include "rng.h"
#include "linear_forward.h"

// Model sizes (the assignment's reference model).
static constexpr int B = 8, T = 128, C = 256, NH = 4, HS = C / NH, FFN = 4 * C;
static constexpr int ROWS = B * T;
static constexpr float EPS = 1e-5f;

// Number of timed GPU forward passes (after one untimed warm-up pass,
// which absorbs one-off costs such as cuBLAS initialization).
static constexpr int GPU_REPS = 10;

/**
 * @brief Choose direct QKV copies, asynchronous copies, or CUDA graph replay.
 */
enum class Pipeline { Baseline, Async, Graph };

// Input and weights, shared by the GPU and CPU pipelines.
namespace {
struct Params {
    float *x;
    float *ln1_w, *ln1_b, *qkv_w, *attn_proj_w;
    float *ln2_w, *ln2_b, *ffn1_w, *ffn2_w;
};
}

static float *to_device(const float *h, std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static float *device_alloc(std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    return d;
}

static float *host_alloc(std::size_t n) {
    return static_cast<float*>(std::malloc(n * sizeof(float)));
}

// ----------------------------------------------------------------------
// Random, untrained input + weights. This checks the pipeline *computes
// the right thing*, not that it produces meaningful text; the same
// values are used on the GPU path and the CPU reference chain so the two
// are directly comparable.
// ----------------------------------------------------------------------
static Params make_host_params() {
    Params h{
        host_alloc(ROWS * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(3 * C * C),
        host_alloc(C * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(FFN * C),
        host_alloc(C * FFN)
    };

    fill_random(h.x, ROWS * C, -1.0f, 1.0f);
    fill_random(h.ln1_w, C, 0.8f, 1.2f);
    fill_random(h.ln1_b, C, -0.1f, 0.1f);
    fill_random(h.qkv_w, 3 * C * C, -0.1f, 0.1f);
    fill_random(h.attn_proj_w, C * C, -0.1f, 0.1f);
    fill_random(h.ln2_w, C, 0.8f, 1.2f);
    fill_random(h.ln2_b, C, -0.1f, 0.1f);
    fill_random(h.ffn1_w, FFN * C, -0.1f, 0.1f);
    fill_random(h.ffn2_w, C * FFN, -0.1f, 0.1f);
    return h;
}

static void free_host_params(const Params &h) {
    std::free(h.x);
    std::free(h.ln1_w);
    std::free(h.ln1_b);
    std::free(h.qkv_w);
    std::free(h.attn_proj_w);
    std::free(h.ln2_w);
    std::free(h.ln2_b);
    std::free(h.ffn1_w);
    std::free(h.ffn2_w);
}

// ----------------------------------------------------------------------
// GPU pipeline
// ----------------------------------------------------------------------

// Intermediate device buffers of the GPU forward pass.
namespace {
struct GpuBuffers {
    float *ln1_out, *qkv, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *gelu_out, *ffn2_out, *resid2;
};
}

static GpuBuffers make_gpu_buffers() {
    GpuBuffers b{
        device_alloc(ROWS * C),
        device_alloc(ROWS * 3 * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * FFN),
        device_alloc(ROWS * FFN),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C)
    };
    return b;
}

static void free_gpu_buffers(const GpuBuffers &b) {
    float *all[] = {
        b.ln1_out, b.qkv, b.q, b.k, b.v, b.attn_out, b.attn_proj_out,
        b.resid1, b.ln2_out, b.ffn1_out, b.gelu_out, b.ffn2_out, b.resid2
    };
    for (float *p: all) CUDA_CHECK(cudaFree(p));
}

/**
 * @brief Enqueue one transformer block on the per-thread CUDA stream.
 * @param[in] version Kernel implementation used by each custom launcher.
 * @param[in] cublas Handle bound to the same stream as the kernels.
 * @param[in] d Device input and weights.
 * @param[in,out] b Device workspace holding the final output in b.resid2.
 * @param[in] pipeline Submission mode controlling the QKV copies.
 * @note Synchronize the stream before reading the result on the host.
 */
static void gpu_forward(int version, cublasHandle_t cublas, const Params &d, const GpuBuffers &b,
                        Pipeline pipeline) {
    layernorm_forward(version, b.ln1_out, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.qkv, b.ln1_out, d.qkv_w, ROWS, C, 3 * C);

    // b.qkv is [ROWS, 3*C] (Q, K, V concatenated per row); attention_forward
    // expects each of Q/K/V as its own contiguous [ROWS, C] buffer, so pull
    // the three C-wide column slices out with a strided 2D device-to-device
    // copy (src pitch 3*C floats/row, dst pitch C floats/row).
    // Queue all three slices before attention on the same stream. Stream order
    // also keeps the copies behind the cuBLAS projection during graph replay.
    float* destinations[] = {b.q, b.k, b.v};
    constexpr size_t width = C * sizeof(float);
    for (int slice = 0; slice < 3; ++slice) {
        const float* source = b.qkv + slice * C;
        if (pipeline == Pipeline::Baseline) {
            CUDA_CHECK(cudaMemcpy2D(destinations[slice], width, source, 3 * width,
                                    width, ROWS, cudaMemcpyDeviceToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(destinations[slice], width, source, 3 * width,
                                         width, ROWS, cudaMemcpyDeviceToDevice,
                                         cudaStreamPerThread));
        }
    }

    attention_forward(version, b.attn_out, b.q, b.k, b.v, B, T, NH, HS);
    linear_forward_cublas(cublas, b.attn_proj_out, b.attn_out, d.attn_proj_w, ROWS, C, C);
    residual_forward(version, b.resid1, d.x, b.attn_proj_out, ROWS * C);
    layernorm_forward(version, b.ln2_out, b.resid1, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.ffn1_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(version, b.gelu_out, b.ffn1_out, ROWS * FFN);
    linear_forward_cublas(cublas, b.ffn2_out, b.gelu_out, d.ffn2_w, ROWS, FFN, C);
    residual_forward(version, b.resid2, b.resid1, b.ffn2_out, ROWS * C);
}

/**
 * @brief Measure device-resident forward passes and copy back the final output.
 *
 * Allocation, host transfers, warm-up and graph construction precede or follow
 * the CUDA event interval. Graph mode measures replay on fixed buffers.
 *
 * @param[in] version Kernel implementation to benchmark.
 * @param[in] pipeline Direct, asynchronous or graph submission.
 * @param[in] h Host input and weights.
 * @param[out] out Host buffer for ROWS times C output values.
 */
static void run_gpu(int version, Pipeline pipeline, const Params &h, float *out) {
    Params d{
        to_device(h.x, ROWS * C),
        to_device(h.ln1_w, C),
        to_device(h.ln1_b, C),
        to_device(h.qkv_w, 3 * C * C),
        to_device(h.attn_proj_w, C * C),
        to_device(h.ln2_w, C),
        to_device(h.ln2_b, C),
        to_device(h.ffn1_w, FFN * C),
        to_device(h.ffn2_w, C * FFN)
    };
    GpuBuffers b = make_gpu_buffers();

    cublasHandle_t cublas;
    // The build uses per-thread default streams for implicit kernel launches.
    // Bind cuBLAS to that stream so capture includes every projection.
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(cublas, cudaStreamPerThread) != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "Failed to initialize cuBLAS on the pipeline stream\n";
        std::exit(EXIT_FAILURE);
    }

    // Warm up cuBLAS before capture and exclude graph construction from timing.
    gpu_forward(version, cublas, d, b, pipeline);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    if (pipeline == Pipeline::Graph) {
        CUDA_CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        gpu_forward(version, cublas, d, b, pipeline);
        CUDA_CHECK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        // Replay uses the device addresses captured above. Keep the buffers alive
        // through the last timed launch and pay first-launch overhead here.
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(executable, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, cudaStreamPerThread));
    for (int i = 0; i < GPU_REPS; ++i) {
        if (pipeline == Pipeline::Graph) {
            CUDA_CHECK(cudaGraphLaunch(executable, cudaStreamPerThread));
        } else {
            gpu_forward(version, cublas, d, b, pipeline);
        }
    }
    CUDA_CHECK(cudaEventRecord(stop, cudaStreamPerThread));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (version %d): %.4f ms/forward pass (avg over %d)\n", version, ms / GPU_REPS, GPU_REPS);

    CUDA_CHECK(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    if (pipeline == Pipeline::Graph) {
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    cublasDestroy(cublas);
    free_gpu_buffers(b);
    float *params[] = {
        d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w,
        d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w
    };
    for (float *p: params) CUDA_CHECK(cudaFree(p));
}

// ----------------------------------------------------------------------
// CPU reference chain: same ops, same order, same weights (reference.h),
// used both as the correctness oracle for the GPU pipeline and as the
// CPU baseline. Result written to `out` (ROWS*C floats).
// ----------------------------------------------------------------------
static void cpu_forward(const Params &h, float *out) {
    float *ln1_out = host_alloc(ROWS * C);
    float *qkv = host_alloc(ROWS * 3 * C);
    float *q = host_alloc(ROWS * C);
    float *k = host_alloc(ROWS * C);
    float *v = host_alloc(ROWS * C);
    float *attn_out = host_alloc(ROWS * C);
    float *attn_proj_out = host_alloc(ROWS * C);
    float *resid1 = host_alloc(ROWS * C);
    float *ln2_out = host_alloc(ROWS * C);
    float *ffn1_out = host_alloc(ROWS * FFN);
    float *gelu_out = host_alloc(ROWS * FFN);
    float *ffn2_out = host_alloc(ROWS * C);

    layernorm_forward_cpu(ln1_out, h.x, h.ln1_w, h.ln1_b, ROWS, C, EPS);
    linear_forward_cpu(qkv, ln1_out, h.qkv_w, ROWS, C, 3 * C);
    for (int r = 0; r < ROWS; r++) {
        std::copy_n(qkv + r * 3 * C + 0 * C, C, q + r * C);
        std::copy_n(qkv + r * 3 * C + 1 * C, C, k + r * C);
        std::copy_n(qkv + r * 3 * C + 2 * C, C, v + r * C);
    }
    attention_forward_cpu(attn_out, q, k, v, B, T, NH, HS);
    linear_forward_cpu(attn_proj_out, attn_out, h.attn_proj_w, ROWS, C, C);
    residual_forward_cpu(resid1, h.x, attn_proj_out, ROWS * C);
    layernorm_forward_cpu(ln2_out, resid1, h.ln2_w, h.ln2_b, ROWS, C, EPS);
    linear_forward_cpu(ffn1_out, ln2_out, h.ffn1_w, ROWS, C, FFN);
    gelu_forward_cpu(gelu_out, ffn1_out, ROWS * FFN);
    linear_forward_cpu(ffn2_out, gelu_out, h.ffn2_w, ROWS, FFN, C);
    residual_forward_cpu(out, resid1, ffn2_out, ROWS * C);

    float *all[] = {
        ln1_out, qkv, q, k, v, attn_out, attn_proj_out,
        resid1, ln2_out, ffn1_out, gelu_out, ffn2_out
    };
    for (float *p: all) std::free(p);
}

static void usage(const char *prog) {
    std::cerr << "Usage: " << prog << " [version] [gpu|cpu] [baseline|async|graph]" << std::endl;
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc > 4) usage(argv[0]);
    const int version = (argc > 1) ? std::stoi(argv[1]) : 1;
    std::string device = (argc > 2) ? argv[2] : "gpu";
    std::transform(device.begin(), device.end(), device.begin(), ::tolower);
    if (device != "gpu" && device != "cpu") usage(argv[0]);
    const std::string mode = (argc > 3) ? argv[3] : "baseline";
    Pipeline pipeline = Pipeline::Baseline;
    if (mode == "async") pipeline = Pipeline::Async;
    else if (mode == "graph") pipeline = Pipeline::Graph;
    else if (mode != "baseline") usage(argv[0]);

    // Keep the pipeline inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)
    Params h = make_host_params();
    float *ref_out = host_alloc(ROWS * C);
    int ok = 1;

    if (device == "cpu") {
        auto t0 = std::chrono::steady_clock::now();
        cpu_forward(h, ref_out);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("CPU: %.4f ms/forward pass\n", ms);
    }
    else {
        float *gpu_out = host_alloc(ROWS * C);
        run_gpu(version, pipeline, h, gpu_out);

        // Correctness check against the CPU reference (untimed).
        // Looser tolerance than the per-kernel tests (1e-3/1e-4): floating-point
        // error compounds across ~10 chained ops here, so some growth in max
        // abs diff is expected and NOT itself a bug. If this fails by orders
        // of magnitude more than that, suspect the QKV split first.
        cpu_forward(h, ref_out);
        ok = check_tensor(gpu_out, ref_out, ROWS * C, 2e-2f, "block_forward (end-to-end)");
        std::free(gpu_out);
    }

    std::free(ref_out);
    free_host_params(h);
    return ok ? 0 : 1;
}
