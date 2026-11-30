/*
 * Device-side routed-MoE expert hit counter kernel.
 *
 * Accumulates routed expert indices (i32[total_ids]) into per-layer monotonic wrapping
 * u32[n_expert] counters using atomicAdd on an explicit stream. Designed for fixed device
 * counter buffers so decode CUDA Graphs capture stable addresses with zero recaptures
 * across epoch boundaries.
 */
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/moe_heat_tally.h"

namespace {

constexpr int kMaxTotalIds = 1 << 20;
constexpr int kMaxExperts = 4096;

bool aligned4(const void *p) { return ((uintptr_t)p % 4) == 0; }

bool apart(const void *a, size_t ab, const void *b, size_t bb) {
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x <= y ? ab <= y - x : bb <= x - y;
}

__global__ void moe_heat_tally_kernel(const int32_t *__restrict__ ids,
                                      uint32_t *__restrict__ counts, int total_ids,
                                      int n_expert) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_ids) {
        const int32_t e = ids[i];
        if (e >= 0 && e < n_expert) {
            atomicAdd(&counts[e], 1u);
        }
    }
}

}  // namespace

extern "C" int inference_cuda_moe_heat_tally_launch(
    const inference_cuda_moe_heat_tally_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->ids == NULL || args->counts == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (args->total_ids < 1 || args->total_ids > kMaxTotalIds || args->n_expert < 1 ||
            args->n_expert > kMaxExperts) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (!aligned4(args->ids) || !aligned4(args->counts)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t ids_bytes = (size_t)args->total_ids * sizeof(int32_t);
        const size_t counts_bytes = (size_t)args->n_expert * sizeof(uint32_t);
        if (!apart(args->ids, ids_bytes, args->counts, counts_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int block = args->total_ids <= 32 ? 32 : 256;
        const unsigned grid = (unsigned)((args->total_ids + block - 1) / block);
        Failure failure;
        moe_heat_tally_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const int32_t *)args->ids, (uint32_t *)args->counts, args->total_ids,
            args->n_expert);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
