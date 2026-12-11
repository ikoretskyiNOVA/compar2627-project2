# GPU-accelerated transformer inference in CUDA

Computação Paralela 2026/27 · Project 2 · Igor Koretskyi (77025)

The project report is available as a PDF in the report folder. [Download the report](report/ComPar_Project2_report_77025.pdf)

## Build and validate

The project was built and measured under Ubuntu 24.04 on WSL2 with
CUDA 12.8.93, GCC 13.3 and CMake 3.28.3. Run the following commands
from the repository root with the CUDA toolkit on your PATH.

```sh
git submodule update --init
cmake -S . -B cmake-build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS=-lineinfo
cmake --build cmake-build-release --parallel
cmake --build cmake-build-release --target block_forward --parallel
ctest --test-dir cmake-build-release --output-on-failure
./bin/block_forward 1 cpu
./bin/block_forward 1 gpu baseline
./bin/block_forward 2 gpu graph
```

The five CTest executables check both versions against the CPU reference.
The pipeline accepts `[version] [gpu|cpu] [baseline|async|graph]`. Version 1
uses the scalar CUDA baselines. Version 2 uses vectorized element-wise
operations, cooperative row reductions and tiled attention. Pipeline modes
select direct QKV copies, asynchronous copies, or CUDA graph replay.
For CUDA error checks, configure with `-DCMAKE_CUDA_FLAGS=-DCHECK`.

## Benchmark and profile

The benchmark writes kernel and pipeline timings to CSV files in
`cmake-build-benchmarks/`. Pass a directory as the first argument to change
the output location.

```sh
bash scripts/benchmark.sh
```

The benchmark runs both versions of all five kernels with 32, 64, 128, 256,
and 512 threads per block. Each case checks the CPU reference and reports
CUDA-event time and theoretical occupancy. Run a single setting with
`CUDA_BLOCK_SIZE=256 CUDA_REPORT_OCCUPANCY=1 ./bin/attention_forward_test --gtest_filter='*V2'`.
Without the override, the version 2 defaults are 64 for GELU, 128 for
LayerNorm, and 256 for residual addition, softmax, and attention.
Version 2 attention uses shared-memory K/V tiling for head dimension 64
and the baseline implementation for other head dimensions.

Use Nsight Systems for pipeline traces and Nsight Compute for a representative
launch from each kernel test.

```sh
nsys profile --trace=cuda-sw --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    -o cmake-build-benchmarks/block-v2-graph ./bin/block_forward 2 gpu graph
CUDA_BLOCK_SIZE=256 ncu --launch-count 1 --kernel-name-base function \
    --kernel-name 'regex:^attention_tiled_64$' \
    --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis \
    --export cmake-build-benchmarks/attention-v2 ./bin/attention_forward_test --gtest_filter='*V2'
```

Use the unprofiled CUDA-event measurements for latency comparisons. Nsight
Compute replays the instrumented launch to gather metrics.
