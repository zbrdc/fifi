/*
 * The engine's quantize of f32 activation rows into block_q8_1 on an explicit stream. One thread
 * per value of the padded rows and one warp per 32-value block, the shape of the vendored kernel
 * this unit launched before 2026-11-28 (CUDA_QUANTIZE_BLOCK_SIZE 256, the vendored quantize.cuh);
 * the block rule is resident/q8_1_store.cuh, the writer the fused producers share, in IEEE
 * arithmetic (this TU is in the warnings-into-errors set). Every exported function has C linkage,
 * takes and returns C types only, and wraps its body in try/catch, like the other resident entries.
 */
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/quantize_q8_1.h"
#include "resident/q8_1_store.cuh"

namespace {

/* k is padded up to this before the launch (MATRIX_ROW_PADDING, the matvecs' row padding). */
const int64_t kMatrixRowPadding = 512;

/* Threads per block of the launch: 256 threads cover 8 Q8_1 blocks, so every warp is one block. */
constexpr int kThreads = 256;

__global__ void quantize_q8_1_rounded_k(const float *x, block_q8_1 *y, int k, int64_t blocks) {
    const int64_t r = blockIdx.y;
    const int nwarps = (int)blockDim.x / 32;
    const int warp = (int)threadIdx.x / 32;
    const int lane = (int)threadIdx.x % 32;
    const int64_t b = (int64_t)blockIdx.x * nwarps + warp;
    if (b >= blocks) {
        return;
    }
    const float *xrow = x + r * (int64_t)k;
    block_q8_1 *yrow = y + r * blocks;
    const int i = (int)(b * QK8_1) + lane;
    const float xi = i < k ? xrow[i] : 0.0f;
    store_q8_1_block_rounded(&yrow[b], xi);
}

bool aligned(const void *p, size_t alignment) { return (uintptr_t)p % alignment == 0; }

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

/* Thread i of row `blockIdx.y` quantizes value i of the row's padded width. A value past the live
 * width is read as 0, so the padded tail is written as zero blocks and a later matvec over the
 * padded width never reads stale bytes. The index is 64 bits, as the vendored kernel's was. */
__global__ void __launch_bounds__(kThreads, 1) quantize_rows_q8_1(const float *__restrict__ x,
                                                                   block_q8_1 *__restrict__ y, int k,
                                                                   int blocks_per_row) {
    const int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (i >= (int64_t)blocks_per_row * QK8_1) {
        return;
    }
    const int64_t row = blockIdx.y;
    const float xi = i < k ? x[row * k + i] : 0.0f;
    store_q8_1_block(&y[row * blocks_per_row + i / QK8_1], xi);
}

template <bool RoundedQ8>
int launch_quantize_q8_1(const inference_cuda_quantize_q8_1_args *args, void *stream,
                         int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int k = args->k;
        const int ncols = args->ncols;
        if (args->x == NULL || args->y == NULL || k < 32 || k % QK8_1 != 0 ||
            ncols < 1 || ncols > 64 || !aligned(args->x, sizeof(float)) ||
            !aligned(args->y, sizeof(float))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        // The kernel writes y while it reads x; the guard needs the byte counts and must not
        // wrap (ncols * padded blocks * sizeof(block_q8_1)).
        const int64_t ne0 = (k + kMatrixRowPadding - 1) / kMatrixRowPadding * kMatrixRowPadding;
        const int64_t blocks = ne0 / QK8_1;
        if (blocks > INT64_MAX / (int64_t)sizeof(block_q8_1) ||
            blocks * (int64_t)sizeof(block_q8_1) > INT64_MAX / ncols ||
            !apart(args->y, (size_t)(blocks * (int64_t)sizeof(block_q8_1) * ncols), args->x,
                   (size_t)((int64_t)k * ncols * (int64_t)sizeof(float)))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        // One launch over the padded width; the kernel writes the zero tail itself.
        Failure failure;
        if constexpr (RoundedQ8) {
            const int nwarps = kThreads / 32;
            const dim3 grid((unsigned)((blocks + nwarps - 1) / nwarps), (unsigned)ncols);
            quantize_q8_1_rounded_k<<<grid, kThreads, 0, (cudaStream_t)stream>>>(
                (const float *)args->x, (block_q8_1 *)args->y, k, blocks);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        } else {
            const dim3 grid((unsigned)((blocks * QK8_1 + kThreads - 1) / kThreads),
                            (unsigned)ncols);
            quantize_rows_q8_1<<<grid, dim3(kThreads), 0, (cudaStream_t)stream>>>(
                (const float *)args->x, (block_q8_1 *)args->y, k, (int)blocks);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

}  // namespace

extern "C" int inference_cuda_quantize_q8_1_launch(const inference_cuda_quantize_q8_1_args *args,
                                                   void *stream, int *out_stage) {
    return launch_quantize_q8_1<false>(args, stream, out_stage);
}

extern "C" int inference_cuda_quantize_q8_1_rounded_launch(
    const inference_cuda_quantize_q8_1_args *args, void *stream, int *out_stage) {
    return launch_quantize_q8_1<true>(args, stream, out_stage);
}
