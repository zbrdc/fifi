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
 * Four warps form a 128-thread CTA. All 32 lanes of a warp cooperate on one 256-value
 * super-block per pass: lane l owns ql word l (bytes 4 * l .. 4 * l + 3, contiguous 128 bytes
 * across the warp) and the matching 4-byte qh word, decoding two 4-value groups (low nibbles
 * in quarter q, high nibbles in quarter q + 2) without reloading ql or qh across lanes. Each
 * 4-value group forms its exact integer dot via __dp4a, multiplies by d * scale * dx, and
 * folds with __fmaf_rn before a full xor-tree warp reduce. One, two, or four warps share a row
 * (warps_per_row_for depends only on (rows, k), never on ncols or RowsPerWarp). At ncols >= 4
 * each warp reuses the loaded activations across two adjacent weight rows (RowsPerWarp = 2);
 * at ncols <= 3 each warp owns one row at a time. Every column executes the same lane
 * arithmetics in the same order: column j of any 1..16-column launch is bit-identical to a
 * 1-column launch over the same bytes.
 *
 * Every exported function has C linkage, takes and returns C types only, and wraps its body
 * in try/catch, like matvec_q40.cu.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/matvec_common.cuh"
#include "resident/matvec_q6k.h"

namespace {

constexpr int kQK = 256;          /* values per Q6_K super-block */
constexpr int kBlockBytes = 210;
constexpr int kXBlock = 36;       /* bytes per q8_1 block of 32 values */
constexpr int kWarps = 4;         /* warps per CTA */
constexpr int kSharedRowLimit = 2048;

__device__ __forceinline__ float half_at(const unsigned char *p) {
    return __half2float(*(const __half *)p);
}

__device__ __forceinline__ void load_q6k_row(const unsigned char *base, int b, int ql_off,
                                             int qh_off, int qh_shift, int sc_off, bool evict_first,
                                             int &v0, int &v1, float &ds0, float &ds1) {
    const unsigned char *blk = base + (size_t)b * kBlockBytes;
    const uint32_t vl = fifi_matvec::u32_align2_opt(blk + ql_off, evict_first);
    const uint32_t vh = fifi_matvec::u32_align2_opt(blk + qh_off, evict_first) >> qh_shift;
    v0 = __vsubss4((int)((vl & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u)), 0x20202020);
    v1 = __vsubss4((int)(((vl >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u)), 0x20202020);
    const float d = half_at(blk + 208);
    ds0 = __fmul_rn(d, (float)(signed char)blk[sc_off]);
    ds1 = __fmul_rn(d, (float)(signed char)blk[sc_off + 4]);
}

/* 128-thread CTA: 8 blocks/SM at NCols <= 3 (64 regs/thread budget), 4 blocks/SM at NCols >= 4
 * (128 regs/thread budget so 2-row x NCols accumulators stay spill-free in registers). */
template <int NCols, int WarpsPerRow, int RowsPerWarp, bool EvictFirst>
__global__ void __launch_bounds__(128, (NCols >= 4) ? 4 : 8)
matvec_q6k(const unsigned char *__restrict__ w, const unsigned char *__restrict__ x_q8,
           float *__restrict__ y, int rows, int nblocks, size_t x_row_bytes) {
    static_assert(kWarps % WarpsPerRow == 0, "a block's warps divide evenly over its rows");
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row_group = blockIdx.x * (kWarps / WarpsPerRow) + warp / WarpsPerRow;
    const int row0 = row_group * RowsPerWarp;
    const int share = warp % WarpsPerRow;
    const bool live0 = row0 < rows;
    if constexpr (WarpsPerRow == 1) {
        if (!live0) {
            return;
        }
    }
    const bool live1 = (RowsPerWarp == 2) && (row0 + 1 < rows);
    const size_t row_bytes = (size_t)nblocks * kBlockBytes;
    const unsigned char *w0 = live0 ? (w + (size_t)row0 * row_bytes) : w;
    const unsigned char *w1 = live1 ? (w0 + row_bytes) : w0;
    const int half = lane >> 4;        /* 0 or 1: 128-value half of the super-block */
    const int q_bit = (lane >> 3) & 1; /* 0 or 1: quarter pair (0,2) or (1,3) */
    const int word = lane & 7;         /* 0..7: 4-value word within a 32-value quarter */
    const int qh_shift = 2 * q_bit;
    const int ql_off = 4 * lane;
    const int qh_off = 128 + 32 * half + 4 * word;
    const int sc_off = 192 + 8 * half + 2 * q_bit + (word >> 2);
    const int q8_base = 4 * half + q_bit;
    float acc[RowsPerWarp][NCols] = {};
    constexpr int kUnroll = (NCols <= 2 && RowsPerWarp == 1) ? 4 : 1;
    #pragma unroll kUnroll
    for (int b = live0 ? share : nblocks; b < nblocks; b += WarpsPerRow) {
        int v0_0, v1_0;
        float ds0_0, ds1_0;
        load_q6k_row(w0, b, ql_off, qh_off, qh_shift, sc_off, EvictFirst, v0_0, v1_0, ds0_0, ds1_0);
        int v0_1 = 0, v1_1 = 0;
        float ds0_1 = 0.0f, ds1_1 = 0.0f;
        if constexpr (RowsPerWarp == 2) {
            if (live1) {
                load_q6k_row(w1, b, ql_off, qh_off, qh_shift, sc_off, EvictFirst, v0_1, v1_1, ds0_1, ds1_1);
            }
        }
        const size_t q8_off = (size_t)(8 * b + q8_base) * kXBlock;
        #pragma unroll
        for (int col = 0; col < NCols; ++col) {
            const unsigned char *act0 = x_q8 + (size_t)col * x_row_bytes + q8_off;
            const unsigned char *act1 = act0 + 2 * kXBlock;
            const int a0 = ((const int *)(act0 + 4))[word];
            const int a1 = ((const int *)(act1 + 4))[word];
            const float dx0 = half_at(act0);
            const float dx1 = half_at(act1);
            acc[0][col] = __fmaf_rn(
                __fmul_rn(ds0_0, dx0), (float)__dp4a(v0_0, a0, 0),
                __fmaf_rn(__fmul_rn(ds1_0, dx1), (float)__dp4a(v1_0, a1, 0), acc[0][col]));
            if constexpr (RowsPerWarp == 2) {
                acc[1][col] = __fmaf_rn(
                    __fmul_rn(ds0_1, dx0), (float)__dp4a(v0_1, a0, 0),
                    __fmaf_rn(__fmul_rn(ds1_1, dx1), (float)__dp4a(v1_1, a1, 0), acc[1][col]));
            }
        }
    }
    __shared__ float ws[kWarps][RowsPerWarp][NCols];
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        #pragma unroll
        for (int col = 0; col < NCols; ++col) {
            float v = acc[r][col];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            if (lane == 0) {
                if constexpr (WarpsPerRow == 1) {
                    if (r == 0 || live1) {
                        y[(size_t)col * rows + row0 + r] = v;
                    }
                } else {
                    ws[warp][r][col] = v;
                }
            }
        }
    }
    if constexpr (WarpsPerRow > 1) {
        /* Every warp in the CTA leaves the loop, so the barrier is safe even when a trailing
         * row_group has live0 == false. */
        __syncthreads();
        if (lane == 0 && share == 0 && live0) {
            #pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                if (r == 0 || live1) {
                    #pragma unroll
                    for (int col = 0; col < NCols; ++col) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < WarpsPerRow; ++s) {
                            sum += ws[warp + s][r][col];
                        }
                        y[(size_t)col * rows + row0 + r] = sum;
                    }
                }
            }
        }
    }
}

bool aligned(const void *p, size_t alignment) { return (uintptr_t)p % alignment == 0; }

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

/* Up to four warps share a row while rows <= kSharedRowLimit, capped by the number of 256-value
 * super-blocks in k. Depends ONLY on (rows, k) — never on RowsPerWarp or NCols — so column j of
 * any 1..16-column launch is bit-identical to a 1-column launch. */
int warps_per_row_for(int rows, int k) {
    if (rows > kSharedRowLimit) {
        return 1;
    }
    const int iters = k / kQK;
    if (iters <= 2) {
        return 1;
    }
    if (iters <= 4) {
        return 2;
    }
    return 4;
}

template <int NCols>
void launch_cols(int warps_per_row, const inference_cuda_matvec_q6k_args &args,
                 size_t x_row_bytes, cudaStream_t stream, bool evict_first) {
    constexpr int kRpw = (NCols >= 4) ? 2 : 1;
    const int row_groups = (args.rows - 1) / kRpw + 1;
    const int groups_per_block = kWarps / warps_per_row;
    const int blocks = (row_groups - 1) / groups_per_block + 1;
    const int nblocks = args.k / kQK;
    const unsigned char *w = (const unsigned char *)args.w;
    const unsigned char *x_q8 = (const unsigned char *)args.x_q8;
    dim3 grid(blocks), block(kWarps * 32);
#define LAUNCH(SHARES) \
    do { \
        if (evict_first) { \
            matvec_q6k<NCols, SHARES, kRpw, true><<<grid, block, 0, stream>>>( \
                w, x_q8, args.y, args.rows, nblocks, x_row_bytes); \
        } else { \
            matvec_q6k<NCols, SHARES, kRpw, false><<<grid, block, 0, stream>>>( \
                w, x_q8, args.y, args.rows, nblocks, x_row_bytes); \
        } \
    } while (0)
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
        if (args == NULL || args->w == NULL || args->x_q8 == NULL || args->y == NULL ||
            stream == NULL || x_row_bytes == 0 || (x_row_bytes & 3u) != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int k = args->k;
        const int rows = args->rows;
        const int ncols = args->ncols;
        if (k <= 0 || k % kQK != 0 || rows <= 0 || ncols <= 0 || ncols > 16) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (x_row_bytes < (size_t)(k / 32) * kXBlock ||
            x_row_bytes > SIZE_MAX / (size_t)ncols) {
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
        const bool evict_first = fifi_matvec::matvec_weight_evict_first_enabled();
#define LAUNCH_COLS(N) \
    case N: \
        launch_cols<N>(warps_per_row, *args, x_row_bytes, (cudaStream_t)stream, evict_first); \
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
            LAUNCH_COLS(9);
            LAUNCH_COLS(10);
            LAUNCH_COLS(11);
            LAUNCH_COLS(12);
            LAUNCH_COLS(13);
            LAUNCH_COLS(14);
            LAUNCH_COLS(15);
            LAUNCH_COLS(16);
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
