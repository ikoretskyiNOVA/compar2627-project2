#!/usr/bin/env bash
set -euo pipefail

output=${1:-cmake-build-benchmarks}
mkdir -p "$output"
output=$(realpath "$output")
kernels=(gelu residual layernorm softmax attention)
blocks=(32 64 128 256 512)
modes=(baseline async graph)
unset CUDA_BLOCK_SIZE CUDA_REPORT_OCCUPANCY

printf 'kernel,version,threads,trial,ms_per_launch,theoretical_occupancy_pct\n' >"$output/kernel-sweep.csv"
: >"$output/kernel-sweep.log"
for trial in 1 2 3; do
    for block in "${blocks[@]}"; do
        for kernel in "${kernels[@]}"; do
            for version in 1 2; do
                log=$(CUDA_BLOCK_SIZE=$block CUDA_REPORT_OCCUPANCY=1 \
                      "bin/${kernel}_forward_test" "--gtest_filter=*V$version")
                printf '\n%s v%s, block=%s, trial=%s\n%s\n' "$kernel" "$version" "$block" "$trial" "$log" >>"$output/kernel-sweep.log"
                ms=$(awk '/ms\/launch/{print $3}' <<<"$log")
                occ=$(awk -F 'occupancy=' '/theoretical occupancy=/{split($2,v,"%");print v[1]}' <<<"$log")
                printf '%s,%s,%s,%s,%s,%s\n' "$kernel" "$version" "$block" "$trial" "$ms" "$occ" >>"$output/kernel-sweep.csv"
            done
        done
    done
done

printf 'device,version,pipeline,trial,ms_per_forward\n' >"$output/pipeline-timings.csv"
: >"$output/pipeline-timings.log"
for trial in 1 2 3 4 5; do
    log=$(bin/block_forward 1 cpu)
    printf '%s\n' "$log" >>"$output/pipeline-timings.log"
    ms=$(awk '/CPU:/{print $2}' <<<"$log")
    printf 'cpu,1,baseline,%s,%s\n' "$trial" "$ms" >>"$output/pipeline-timings.csv"
    for version in 1 2; do
        for mode in "${modes[@]}"; do
            log=$(bin/block_forward "$version" gpu "$mode")
            printf '\nversion=%s mode=%s trial=%s\n%s\n' "$version" "$mode" "$trial" "$log" >>"$output/pipeline-timings.log"
            ms=$(awk '/ms\/forward/{print $4}' <<<"$log")
            printf 'gpu,%s,%s,%s,%s\n' "$version" "$mode" "$trial" "$ms" >>"$output/pipeline-timings.csv"
        done
    done
done
