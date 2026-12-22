/*
 * The in-house Q5_0 decode matvec, sibling of matvec_q80.cu and matvec_q4k.cu. No vendored
 * includes: the weights are the file's own 22-byte Q5_0 blocks as the CPU oracle of
 * resident/matvec_q/tests.rs reads them (an f16 d, a u32 qh and 16 code bytes): value i takes
 * the low nibble of code byte i for i < 16 and the high nibble of code byte i - 16 otherwise,
 * with bit i of qh as its fifth bit, so q runs 0..31 and a weight is d * (q - 16). The
 * activation is the shared quantize_q8_1 output (36 bytes per 32 values: an f16 d, an f16 s,
 * 32 int8 quants), and the arithmetic is plain f32.
 *
 * A block's term is the vendored kernel's exact form, which the test file's reference mirrors:
 * d * (xd * sum(q * xq) - 16 * s), with s the activation block's stored raw input sum, not xd
 * times the quantized sum. The exact quantized form would differ from every served Q5_0
 * output by quantization-level noise, so it is not used.
 *
 * Four warps form a 128-thread CTA. Four lanes cooperate on each 32-value block (8 blocks per
 * warp per pass, 256 values): each lane unpacks 4 low-nibble codes and 4 high-nibble codes
 * with their fifth bits from qh, forms the exact integer dot via __dp4a, and sub-lane 0 adds
 * the -16 * s term once for the block before the full xor-tree warp reduce. One, two, or four
 * warps share a row (warps_per_row_for depends only on (rows, k), never on ncols or
 * RowsPerWarp). At ncols >= 4 each warp reuses the loaded activations across two adjacent
 * weight rows (RowsPerWarp = 2); at ncols <= 3 each warp owns one row at a time. Every column
 * executes the same lane arithmetics in the same order: column j of any 1..16-column launch
 * is bit-identical to a 1-column launch over the same bytes.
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
#include "resident/matvec_q50.h"

namespace {

constexpr int kQK = 32;           /* values per Q5_0 block */
constexpr int kBlockBytes = 22;
constexpr int kXBlock = 36;       /* bytes per q8_1 block of 32 values */
constexpr int kWarps = 4;         /* warps per CTA */
constexpr int kSharedRowLimit = 2048;

__device__ __forceinline__ float half_at(const unsigned char *p) {
    return __half2float(*(const __half *)p);
}

/* 0x10 in byte r when bit r of the four is set: the fifth bit of four codes. */
__device__ __forceinline__ uint32_t fifth_bits_u32(uint32_t bits) {
    return ((bits & 1u) << 4) | ((bits & 2u) << 11) | ((bits & 4u) << 18) | ((bits & 8u) << 25);
}

/* 128-thread CTA: 8 blocks/SM at NCols <= 3 (64 regs/thread budget), 4 blocks/SM at NCols >= 4
 * (128 regs/thread budget so 2-row x NCols accumulators stay spill-free in registers). */
template <int NCols, int WarpsPerRow, int RowsPerWarp, bool EvictFirst>
__global__ void __launch_bounds__(128, (NCols >= 4) ? 4 : 8)
matvec_q50(const unsigned char *__restrict__ w, const unsigned char *__restrict__ x_q8,
           float *__restrict__ y, int rows, int w_blocks, size_t x_row_bytes) {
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
    const size_t row_bytes = (size_t)w_blocks * kBlockBytes;
    const unsigned char *w0 = live0 ? (w + (size_t)row0 * row_bytes) : w;
    const unsigned char *w1 = live1 ? (w0 + row_bytes) : w0;
    const int blk_in_warp = lane >> 2;
    const int sub = lane & 3;
    float acc[RowsPerWarp][NCols] = {};
    constexpr int kUnroll = (NCols <= 2 && RowsPerWarp == 1) ? 4 : 1;
    #pragma unroll kUnroll
    for (int b = live0 ? (blk_in_warp + 8 * share) : w_blocks; b < w_blocks;
         b += 8 * WarpsPerRow) {
        const unsigned char *wb0 = w0 + (size_t)b * kBlockBytes;
        const uint32_t qh0 = fifi_matvec::u32_align2(wb0 + 2);
        const uint32_t c0 = fifi_matvec::u32_align2_opt(wb0 + 6 + 4 * sub, EvictFirst);
        const int q0_0 = (int)((c0 & 0x0F0F0F0Fu) | fifth_bits_u32((qh0 >> (4 * sub)) & 0xFu));
        const int q1_0 =
            (int)(((c0 >> 4) & 0x0F0F0F0Fu) | fifth_bits_u32((qh0 >> (16 + 4 * sub)) & 0xFu));
        const float d0 = half_at(wb0);
        int q0_1 = 0, q1_1 = 0;
        float d1 = 0.0f;
        if constexpr (RowsPerWarp == 2) {
            if (live1) {
                const unsigned char *wb1 = w1 + (size_t)b * kBlockBytes;
                const uint32_t qh1 = fifi_matvec::u32_align2(wb1 + 2);
                const uint32_t c1 = fifi_matvec::u32_align2_opt(wb1 + 6 + 4 * sub, EvictFirst);
                q0_1 = (int)((c1 & 0x0F0F0F0Fu) | fifth_bits_u32((qh1 >> (4 * sub)) & 0xFu));
                q1_1 = (int)(((c1 >> 4) & 0x0F0F0F0Fu) |
                             fifth_bits_u32((qh1 >> (16 + 4 * sub)) & 0xFu));
                d1 = half_at(wb1);
            }
        }
        #pragma unroll
        for (int col = 0; col < NCols; ++col) {
            const unsigned char *act = x_q8 + (size_t)col * x_row_bytes + (size_t)b * kXBlock;
            const int *aq = (const int *)(act + 4);
            const int a0 = aq[sub];
            const int a1 = aq[sub + 4];
            const __half2 ds = *(const __half2 *)act;
            const float dx = __low2float(ds);
            const float s_term = (sub == 0) ? __fmul_rn(-16.0f, __high2float(ds)) : 0.0f;
            const int dp0 = __dp4a(q1_0, a1, __dp4a(q0_0, a0, 0));
            acc[0][col] = __fmaf_rn(d0, __fmaf_rn(dx, (float)dp0, s_term), acc[0][col]);
            if constexpr (RowsPerWarp == 2) {
                const int dp1 = __dp4a(q1_1, a1, __dp4a(q0_1, a0, 0));
                acc[1][col] = __fmaf_rn(d1, __fmaf_rn(dx, (float)dp1, s_term), acc[1][col]);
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
 * warp passes in k. Depends ONLY on (rows, k) — never on RowsPerWarp or NCols — so column j of
 * any 1..16-column launch is bit-identical to a 1-column launch. */
int warps_per_row_for(int rows, int k) {
    if (rows > kSharedRowLimit) {
        return 1;
    }
    const int iters = k / 256;
    if (iters <= 2) {
        return 1;
    }
    if (iters <= 4) {
        return 2;
    }
    return 4;
}

template <int NCols>
void launch_cols(int warps_per_row, const inference_cuda_matvec_q50_args &args,
                 size_t x_row_bytes, cudaStream_t stream, bool evict_first) {
    constexpr int kRpw = (NCols >= 4) ? 2 : 1;
    const int row_groups = (args.rows - 1) / kRpw + 1;
    const int groups_per_block = kWarps / warps_per_row;
    const int blocks = (row_groups - 1) / groups_per_block + 1;
    const int w_blocks = args.k / kQK;
    const unsigned char *w = (const unsigned char *)args.w;
    const unsigned char *x_q8 = (const unsigned char *)args.x_q8;
    dim3 grid(blocks), block(kWarps * 32);
#define LAUNCH(SHARES) \
    do { \
        if (evict_first) { \
            matvec_q50<NCols, SHARES, kRpw, true><<<grid, block, 0, stream>>>( \
                w, x_q8, args.y, args.rows, w_blocks, x_row_bytes); \
        } else { \
            matvec_q50<NCols, SHARES, kRpw, false><<<grid, block, 0, stream>>>( \
                w, x_q8, args.y, args.rows, w_blocks, x_row_bytes); \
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

extern "C" int inference_cuda_matvec_q50_launch(const inference_cuda_matvec_q50_args *args,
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
        /* The f16 d of a 22-byte block starts at an even offset from w, so 2 bytes of weight
         * alignment are enough; the q8_1 rows and the f32 out want 4. */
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
