/*
 * The swiglu_q8 kernel and its launch entry. One kernel batches the SwiGLU of the expert slots
 * and the q8_1 quantization of its result: block s handles slot s (grid = slots), reads gate at
 * columns 0..n_ff and up at n_ff..2*n_ff of the slot's row of gu (the strided [slot][gate|up]
 * layout), computes silu(gate) * up with swiglu_pack_k's fast form (x / (1 + __expf(-x)), kept
 * on purpose; the numerics domain of the swiglu_pack doc), and quantizes per 32 values with the
 * vendored quantize_q8_1 block rule in IEEE arithmetic (this TU is in the warnings-into-errors
 * group WITHOUT -use_fast_math, unlike the vendored quantize.cu object), one warp per block over
 * the padded width whose tail is written as zeros. Glue only: every exported function has C
 * linkage, takes and returns C types only, and wraps its body in try/catch, like the projector
 * adapter.
 */
#include <cuda_runtime.h>

#include <cmath>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/swiglu_q8.h"

#include "quant_blocks.h"
#include "resident/q8_1_store.cuh"

namespace {

constexpr int kThreads = 256;              // swiglu_pack_k's block size (ops.cu)
constexpr int kMaxWidth = 32768;
constexpr int64_t kMatrixRowPadding = 512; // common.cuh, the MMVQ activation padding
constexpr int64_t kQk8_1 = 32;             // QK8_1

/* silu with the fast __expf of swiglu_pack_k (ops.cu) or IEEE expf when ExactExp is set. */
template <bool ExactExp>
__device__ __forceinline__ float silu(float x) {
  if constexpr (ExactExp) {
    return x / (1.f + expf(-x));
  } else {
    return x / (1.f + __expf(-x));
  }
}

/* The batched producer: 2D grid (x = Q8 block tiles of 8 warps, y = slot), one warp per
 * 32-value block of the padded width. Scaling grid.x keeps wide dense FFNs (n_ff = 10240..32768)
 * parallel across SMs while narrow MoE slots (n_ff = 512) run 1 block/warp with zero loop.
 * With glu_done set the first half of each slot row already holds the activation (the fused
 * gate+up matvec wrote it), so only the quantize applies. */
template <bool ExactExp, bool RoundedQ8>
__global__ void swiglu_q8_k(const float *__restrict__ gu, int n_ff, int64_t slot_stride,
                            block_q8_1 *__restrict__ y, int glu_done) {
  const int64_t padded =
      ((int64_t)n_ff + kMatrixRowPadding - 1) / kMatrixRowPadding * kMatrixRowPadding;
  const int64_t nblocks = padded / kQk8_1;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t b = (int64_t)blockIdx.x * (kThreads / 32) + warp;
  if (b >= nblocks) {
    return;
  }
  const int64_t slot = blockIdx.y;
  const float *g = gu + slot * slot_stride;
  // Slot s writes its own padded row of padded / 32 blocks: without the offset every slot wrote
  // the first row (the first 4050 run: slot 0 changed with slot 3, replays differed).
  block_q8_1 *row = y + slot * nblocks;
  const int i = (int)(b * kQk8_1) + lane;
  const float xi = i < n_ff ? (glu_done ? g[i] : silu<ExactExp>(g[i]) * g[n_ff + i]) : 0.0f;
  store_q8_1_block_mode<RoundedQ8>(&row[b], xi);
}

bool aligned(const void *p, size_t alignment) { return (uintptr_t)p % alignment == 0; }

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

}  // namespace

extern "C" int inference_cuda_swiglu_q8_launch_mode(const inference_cuda_swiglu_q8_args *args,
                                                    void *stream, int *out_stage, int exact_exp,
                                                    int rounded_q8) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->gu == NULL || args->q8 == NULL ||
            (exact_exp != 0 && exact_exp != 1) || (rounded_q8 != 0 && rounded_q8 != 1)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int n_ff = args->n_ff;
        const int slots = args->slots;
        const int64_t stride = args->y_slot_stride;
        if (n_ff < 32 || n_ff > kMaxWidth || n_ff % 32 != 0 || slots < 1 || slots > 8 ||
            stride < 2 * (int64_t)n_ff || !aligned(args->gu, 4) || !aligned(args->q8, 4) ||
            (args->glu_done != 0 && args->glu_done != 1)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        // The kernel reads the strided footprint ((slots - 1) * stride + 2 * n_ff floats) and
        // writes the padded block rows; both counts must not wrap.
        const int64_t gu_floats = (int64_t)(slots - 1) * stride + 2 * (int64_t)n_ff;
        const int64_t padded =
            ((int64_t)n_ff + kMatrixRowPadding - 1) / kMatrixRowPadding * kMatrixRowPadding;
        const int64_t q8_bytes = padded / kQk8_1 * (int64_t)sizeof(block_q8_1) * slots;
        if (gu_floats > INT64_MAX / (int64_t)sizeof(float) ||
            !apart(args->q8, (size_t)q8_bytes, args->gu,
                   (size_t)(gu_floats * (int64_t)sizeof(float)))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const cudaStream_t s = (cudaStream_t)stream;
        const int64_t nblocks = padded / kQk8_1;
        const unsigned blocks_x = (unsigned)((nblocks + (kThreads / 32) - 1) / (kThreads / 32));
        const dim3 grid(blocks_x, (unsigned)slots);
        if (exact_exp && rounded_q8) {
            swiglu_q8_k<true, true><<<grid, kThreads, 0, s>>>(
                (const float *)args->gu, n_ff, stride, (block_q8_1 *)args->q8, args->glu_done);
        } else if (exact_exp) {
            swiglu_q8_k<true, false><<<grid, kThreads, 0, s>>>(
                (const float *)args->gu, n_ff, stride, (block_q8_1 *)args->q8, args->glu_done);
        } else if (rounded_q8) {
            swiglu_q8_k<false, true><<<grid, kThreads, 0, s>>>(
                (const float *)args->gu, n_ff, stride, (block_q8_1 *)args->q8, args->glu_done);
        } else {
            swiglu_q8_k<false, false><<<grid, kThreads, 0, s>>>(
                (const float *)args->gu, n_ff, stride, (block_q8_1 *)args->q8, args->glu_done);
        }
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_swiglu_q8_launch(const inference_cuda_swiglu_q8_args *args,
                                               void *stream, int *out_stage) {
    return inference_cuda_swiglu_q8_launch_mode(args, stream, out_stage, 0, 0);
}
