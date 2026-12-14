/*
 * The in-house Q5_K decode matvec. No vendored includes: the weights are the file's own
 * 176-byte Q5_K blocks (16-byte header + 32 high-bit bytes + 128 4-bit code bytes), the
 * activation is the shared quantize_q8_1 output (36 bytes per 32 values: fp16 d, fp16 s,
 * 32 int8 quants), and the inner products use integer __dp4a with f32 group accumulation.
 *
 * One warp owns one weight row. Its 32 lanes partition each 256-value block into all 8
 * 32-value groups in parallel (g = lane >> 2, 4 lanes per group, 8 consecutive values per
 * lane via two 4-byte loads). Multi-column calls tile up to 4 columns per pass over the
 * weight row so each decoded weight block is reused across columns while preserving exact
 * per-column block and warp-reduction order (bit-identical to single-column execution).
 *
 * Every exported function has C linkage, takes and returns C types only, and wraps its body
 * in try/catch, like matvec_q.cu.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

#include <string.h>

#include "abi.h"
#include "device.h"
#include "resident/matvec_q5k.h"
#include "resident/k4_scales.cuh"

namespace {

const int kQK = 256;    /* values per Q5_K block */
const int kBlockBytes = 176;
const int kXBlock = 36; /* bytes per q8_1 block of 32 values */
const int kWarps = 8;   /* warps per CTA */

__device__ __forceinline__ float half_at(const unsigned char *p) {
    __half raw;
    memcpy(&raw, p, sizeof(raw));
    return __half2float(raw);
}

/* Unpacks 4 consecutive 5-bit unsigned Q5_K codes (values in 0..31) into four signed int8
 * bytes inside one int32 for __dp4a. `code4` holds 4 packed nibble bytes (`hi_half` selects
 * low vs high nibble), `high4` holds the matching 4 high-bit bytes, and `g` (0..7) is the
 * bit index of this 32-value group within each high-bit byte. */
__device__ __forceinline__ int unpack_q5k_4(uint32_t code4, uint32_t high4, int hi_half, int g) {
    const uint32_t nib4 = hi_half ? ((code4 >> 4) & 0x0f0f0f0fu) : (code4 & 0x0f0f0f0fu);
    const uint32_t hbit4 = ((high4 >> g) & 0x01010101u) << 4;
    return (int)(nib4 | hbit4);
}

/* Accumulates one lane's 8-value slice of group `g` against one column's q8_1 block using
 * exact integer __dp4a for both the weighted dot product and the activation quant sum (never
 * reading q8_1.ds.y, matching the integer reference bit-for-bit across rounded/unrounded q8_1). */
__device__ __forceinline__ void accum_col_slice(const unsigned char *xrow, int b, int g, int t,
                                                int v0, int v1, float mul, float off, float &acc) {
    const unsigned char *xb = xrow + (size_t)(8 * b + g) * kXBlock;
    const float dx = half_at(xb);
    const int *xq = reinterpret_cast<const int *>(xb + 4 + 8 * t);
    const int x0 = __ldg(xq);
    const int x1 = __ldg(xq + 1);
    int dot = __dp4a(v0, x0, 0);
    dot = __dp4a(v1, x1, dot);
    int qsum = __dp4a(0x01010101, x0, 0);
    qsum = __dp4a(0x01010101, x1, qsum);
    acc = fmaf(dx, fmaf(mul, (float)dot, -off * (float)qsum), acc);
}

template <int kTileN>
__global__ void __launch_bounds__(256, 2) matvec_q5k_tiled(const unsigned char *__restrict__ w,
                                                           const unsigned char *__restrict__ x_q8,
                                                           float *__restrict__ y, int rows,
                                                           int ncols, int w_blocks,
                                                           size_t x_row_bytes) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row = blockIdx.x * kWarps + warp;
    if (row >= rows) {
        return;
    }
    const int g = lane >> 2;      /* 0..7: 32-value group within the 256-value block */
    const int t = lane & 3;       /* 0..3: 8-value slice within the 32-value group */
    const int c = g >> 1;         /* 0..3: 64-value code chunk */
    const int hi_half = g & 1;    /* 0: low nibble, 1: high nibble */
    const unsigned char *wrow = w + (size_t)row * w_blocks * kBlockBytes;

    for (int col0 = 0; col0 < ncols; col0 += kTileN) {
        const int live = ncols - col0 < kTileN ? (ncols - col0) : kTileN;
        float acc[kTileN];
        #pragma unroll
        for (int j = 0; j < kTileN; ++j) {
            acc[j] = 0.0f;
        }
        for (int b = 0; b < w_blocks; ++b) {
            const unsigned char *block = wrow + (size_t)b * kBlockBytes;
            const float d = half_at(block);
            const float dmin = half_at(block + 2);
            unsigned sc, mn;
            scale_min_k4(block + 4, g, sc, mn);
            const float mul = d * (float)sc;
            const float off = dmin * (float)mn;
            const uint32_t *hp = reinterpret_cast<const uint32_t *>(block + 16 + 8 * t);
            const uint32_t *cp = reinterpret_cast<const uint32_t *>(block + 48 + 32 * c + 8 * t);
            const uint32_t h0 = __ldg(hp);
            const uint32_t h1 = __ldg(hp + 1);
            const uint32_t c0 = __ldg(cp);
            const uint32_t c1 = __ldg(cp + 1);
            const int v0 = unpack_q5k_4(c0, h0, hi_half, g);
            const int v1 = unpack_q5k_4(c1, h1, hi_half, g);
            #pragma unroll
            for (int j = 0; j < kTileN; ++j) {
                if (j < live) {
                    const unsigned char *xrow = x_q8 + (size_t)(col0 + j) * x_row_bytes;
                    accum_col_slice(xrow, b, g, t, v0, v1, mul, off, acc[j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < kTileN; ++j) {
            if (j < live) {
                float sum = acc[j];
                #pragma unroll
                for (int off_lane = 16; off_lane > 0; off_lane >>= 1) {
                    sum += __shfl_down_sync(0xffffffffu, sum, off_lane);
                }
                if (lane == 0) {
                    y[(size_t)(col0 + j) * rows + row] = sum;
                }
            }
        }
    }
}

bool aligned(const void *p, size_t alignment) { return (uintptr_t)p % alignment == 0; }

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

}  // namespace

extern "C" int inference_cuda_matvec_q5k_launch(const inference_cuda_matvec_q5k_args *args,
                                                size_t x_row_bytes, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || x_row_bytes == 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int k = args->k;
        const int rows = args->rows;
        const int ncols = args->ncols;
        if (k <= 0 || k % kQK != 0 || rows <= 0 || ncols <= 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t w_bytes = (size_t)rows * (size_t)(k / kQK) * kBlockBytes;
        const size_t x_bytes = x_row_bytes * (size_t)ncols;
        const size_t y_bytes = (size_t)rows * (size_t)ncols * sizeof(float);
        if (!aligned(args->w, 4) || !aligned(args->x_q8, 4) || !aligned(args->y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (!apart(args->w, w_bytes, args->y, y_bytes) || !apart(args->x_q8, x_bytes, args->y, y_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int blocks = (rows + kWarps - 1) / kWarps;
        if (ncols == 1) {
            matvec_q5k_tiled<1><<<blocks, kWarps * 32, 0, (cudaStream_t)stream>>>(
                (const unsigned char *)args->w, (const unsigned char *)args->x_q8, args->y, rows,
                ncols, k / kQK, x_row_bytes);
        } else if (ncols == 2) {
            matvec_q5k_tiled<2><<<blocks, kWarps * 32, 0, (cudaStream_t)stream>>>(
                (const unsigned char *)args->w, (const unsigned char *)args->x_q8, args->y, rows,
                ncols, k / kQK, x_row_bytes);
        } else {
            matvec_q5k_tiled<4><<<blocks, kWarps * 32, 0, (cudaStream_t)stream>>>(
                (const unsigned char *)args->w, (const unsigned char *)args->x_q8, args->y, rows,
                ncols, k / kQK, x_row_bytes);
        }
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
