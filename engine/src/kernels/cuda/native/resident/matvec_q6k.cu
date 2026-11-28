/*
 * The in-house Q6_K decode matvec, sibling of matvec_q80.cu, matvec_q4k.cu and matvec_q50.cu.
 * No vendored includes: the weights are the file's own 210-byte Q6_K super-blocks as the CPU
 * oracle of resident/matvec_q/tests.rs reads them: 128 ql bytes, 64 qh bytes, 16 signed
 * scales and an f16 d at 208. Value i of a block sits in half i / 128 and quarter
 * (i % 128) / 32: its low four bits are the low nibble (quarters 0 and 1) or the high nibble
 * (quarters 2 and 3) of ql byte 64 * half + i % 32 + 32 * (quarter & 1), its high two bits are
 * bits 2 * quarter and 2 * quarter + 1 of qh byte 128 + 32 * half + i % 32, and its weight is
 * d * scales[i / 16] * (q - 32). The activation is the shared quantize_q8_1 output (36 bytes
 * per 32 values: an f16 d, an f16 s, 32 int8 quants), and the arithmetic is plain f32.
 *
 * One warp walks whole 256-value super-blocks sequentially across a row, or two/four warps
 * stride super-blocks of the same row (kSharedRowBlocks below): lane l owns ql word l (bytes
 * 4 * l .. 4 * l + 3, contiguous 128 bytes across the 32 lanes of the warp) and the matching
 * 4-byte qh word, decoding two 4-value groups (low nibbles in quarter q, high nibbles in
 * quarter q + 2) without reloading ql or qh across lanes. Each 4-value group forms its exact
 * integer dot with __dp4a, multiplies by its signed int8 scale and activation block scale, and
 * folds with __fmaf_rn into two alternating accumulators before a full xor-tree warp reduce.
 * Every column repeats the same lane arithmetics: column j of an 8-column launch is
 * bit-identical to a 1-column launch over the same bytes.
 *
 * Every exported function has C linkage, takes and returns C types only, and wraps its body
 * in try/catch, like matvec_q40.cu.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

#include <string.h>

#include "abi.h"
#include "device.h"
#include "resident/matvec_q6k.h"

namespace {

const int kQK = 256;         /* values per Q6_K super-block */
const int kBlockBytes = 210;
const int kXBlock = 36;      /* bytes per q8_1 block of 32 values */
const int kWarps = 8;        /* warps per CTA */

__device__ __forceinline__ float half_at(const unsigned char *p) {
    return __half2float(*(const __half *)p);
}

/* A 32-bit word at an even address: two u16 loads build the int. */
__device__ __forceinline__ int word2(const unsigned char *p) {
    const uint16_t *q = (const uint16_t *)p;
    return (int)q[0] | ((int)q[1] << 16);
}

/* Four 256-thread blocks a streaming processor is the ceiling (1024 threads). */
template <int NCols, int WarpsPerRow>
__global__ void __launch_bounds__(256, 4) matvec_q6k(const unsigned char *__restrict__ w,
                                                     const unsigned char *__restrict__ x_q8,
                                                     float *__restrict__ y, int k, int rows,
                                                     size_t x_row_bytes) {
    static_assert(kWarps % WarpsPerRow == 0, "a block's warps divide evenly over its rows");
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row = blockIdx.x * (kWarps / WarpsPerRow) + warp / WarpsPerRow;
    const int share = warp % WarpsPerRow;  /* which of the row's warps this warp is */
    const bool live = row < rows;
    if (!live && WarpsPerRow == 1) {
        return;
    }
    const int nblocks = k / kQK;
    const unsigned char *wrow = w + (size_t)row * (size_t)nblocks * kBlockBytes;
    const int half = lane >> 4;            /* 0 or 1: 128-value half of the super-block */
    const int q_bit = (lane >> 3) & 1;     /* 0 or 1: quarter pair (0,2) or (1,3) */
    const int word = lane & 7;             /* 0..7: 4-value word within a 32-value quarter */
    const int qh_shift = 2 * q_bit;
    const int ql_off = 4 * lane;
    const int qh_off = 128 + 32 * half + 4 * word;
    const int sc_off = 192 + 8 * half + 2 * q_bit + (word >> 2);
    const int q8_base = 4 * half + q_bit;
    float acc0[NCols] = {}, acc1[NCols] = {};
    /* Unroll 4x for 1-2 columns to keep multiple super-blocks in flight; avoid register spills
     * at higher column counts where accumulators fill the 64-register budget. */
    constexpr int kUnroll = (NCols <= 2) ? 4 : 1;
    #pragma unroll kUnroll
    for (int b = live ? share : nblocks; b < nblocks; b += WarpsPerRow) {
        const unsigned char *blk = wrow + (size_t)b * kBlockBytes;
        const int vl = word2(blk + ql_off);
        const int vh = word2(blk + qh_off) >> qh_shift;
        const int v0 = __vsubss4((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020);
        const int v1 = __vsubss4(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030), 0x20202020);
        const int sc0 = (signed char)blk[sc_off];
        const int sc1 = (signed char)blk[sc_off + 4];
        const float d = half_at(blk + 208);
        #pragma unroll
        for (int col = 0; col < NCols; ++col) {
            const unsigned char *act0 =
                x_q8 + (size_t)col * x_row_bytes + (size_t)(8 * b + q8_base) * kXBlock;
            const unsigned char *act1 = act0 + 2 * kXBlock;
            const int a0 = ((const int *)(act0 + 4))[word];
            const int a1 = ((const int *)(act1 + 4))[word];
            const int p0 = __dp4a(v0, a0, 0) * sc0;
            const int p1 = __dp4a(v1, a1, 0) * sc1;
            const float sumf =
                __fmaf_rn(half_at(act0), (float)p0, __fmul_rn(half_at(act1), (float)p1));
            if (b & 1) {
                acc1[col] = __fmaf_rn(d, sumf, acc1[col]);
            } else {
                acc0[col] = __fmaf_rn(d, sumf, acc0[col]);
            }
        }
    }
    __shared__ float warp_sums[kWarps][NCols];
    #pragma unroll
    for (int col = 0; col < NCols; ++col) {
        float acc = acc0[col] + acc1[col];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, o);
        }
        if (lane == 0) {
            if (WarpsPerRow == 1) {
                y[(size_t)col * rows + row] = acc;
            } else {
                warp_sums[warp][col] = acc;
            }
        }
    }
    if (WarpsPerRow > 1) {
        __syncthreads();
        if (lane == 0 && share == 0 && live) {
            #pragma unroll
            for (int col = 0; col < NCols; ++col) {
                float sum = 0;
                #pragma unroll
                for (int s = 0; s < WarpsPerRow; ++s) {
                    sum += warp_sums[warp + s][col];
                }
                y[(size_t)col * rows + row] = sum;
            }
        }
    }
}

bool aligned(const void *p, size_t alignment) { return (uintptr_t)p % alignment == 0; }

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

/* Up to four warps share a row while the one-warp launch would have at most this many blocks,
 * capped by the number of 256-value super-blocks in k. */
constexpr int kSharedRowBlocks = 256;

int warps_per_row_for(int rows, int k) {
    if ((rows + kWarps - 1) / kWarps > kSharedRowBlocks) {
        return 1;
    }
    const int nblocks = k / kQK;
    if (nblocks <= 2) {
        return 1;
    }
    if (nblocks <= 4) {
        return 2;
    }
    return 4;
}

template <int NCols>
void launch_cols(int warps_per_row, int blocks, const inference_cuda_matvec_q6k_args &args,
                 size_t x_row_bytes, cudaStream_t stream) {
    const unsigned char *w = (const unsigned char *)args.w;
    const unsigned char *x_q8 = (const unsigned char *)args.x_q8;
    dim3 grid(blocks), block(kWarps * 32);
#define LAUNCH(SHARES) \
    matvec_q6k<NCols, SHARES><<<grid, block, 0, stream>>>( \
        w, x_q8, args.y, args.k, args.rows, x_row_bytes)
    if (warps_per_row == 1) {
        LAUNCH(1);
    } else if (warps_per_row == 2) {
        LAUNCH(2);
    } else {
        LAUNCH(4);
    }
#undef LAUNCH
}

}  // namespace

extern "C" int inference_cuda_matvec_q6k_launch(const inference_cuda_matvec_q6k_args *args,
                                                size_t x_row_bytes, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || x_row_bytes == 0 || (x_row_bytes & 3u) != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int k = args->k;
        const int rows = args->rows;
        const int ncols = args->ncols;
        if (k <= 0 || k % kQK != 0 || rows <= 0 || ncols <= 0 || ncols > 8) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t w_bytes = (size_t)rows * (size_t)(k / kQK) * kBlockBytes;
        const size_t x_bytes = x_row_bytes * (size_t)ncols;
        const size_t y_bytes = (size_t)rows * (size_t)ncols * sizeof(float);
        /* A 210-byte block starts at an even offset from w and keeps its f16 d at 208, so 2
         * bytes of weight alignment are enough; the q8_1 rows and the f32 out want 4. */
        if (!aligned(args->w, 2) || !aligned(args->x_q8, 4) || !aligned(args->y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (!apart(args->w, w_bytes, args->y, y_bytes) ||
            !apart(args->x_q8, x_bytes, args->y, y_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int warps_per_row = warps_per_row_for(rows, k);
        const int rows_per_block = kWarps / warps_per_row;
        const int blocks = (rows + rows_per_block - 1) / rows_per_block;
#define LAUNCH_COLS(N) \
    case N: \
        launch_cols<N>(warps_per_row, blocks, *args, x_row_bytes, (cudaStream_t)stream); \
        break;
        switch (ncols) {
            LAUNCH_COLS(1);
            LAUNCH_COLS(2);
            LAUNCH_COLS(3);
            LAUNCH_COLS(4);
            LAUNCH_COLS(5);
            LAUNCH_COLS(6);
            LAUNCH_COLS(7);
            LAUNCH_COLS(8);
        }
#undef LAUNCH_COLS
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
