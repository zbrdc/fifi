/*
 * The in-house Q4_0 decode matvec, aligned with matvec_q80.cu and matvec_common.cuh.
 * Native 18-byte Q4_0 blocks (f16 scale d + 16 nibble bytes; value i is d * (q_i - 8),
 * low nibbles for 0..15 and high nibbles for 16..31) against q8_1 activations (36 bytes
 * per 32 values).
 *
 * Four warps form a 128-thread CTA. Four lanes cooperate on each 32-value block (8 blocks
 * per warp per pass, 256 values): each lane reads 4 code bytes via two u16 loads (safe for
 * 2-byte-aligned 18-byte blocks), subtracts 8 bytewise with __vsub4 (exact signed int8 -8..7,
 * no sum_x term needed), and pairs both low and high nibbles via __dp4a with the matching
 * q8_1 words. Columns tile inside the weight loop (RowsPerWarp=2 at ncols>=4) so weights
 * are read once per launch. Column j of any 1..8-column launch is bit-identical to a
 * 1-column launch over the same bytes.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/matvec_common.cuh"
#include "resident/matvec_q40.h"

namespace {

constexpr int kQK = 32;     /* values per Q4_0 block */
constexpr int kBlockBytes = 18;
constexpr int kXBlock = fifi_matvec::kQ81BlockBytes;
constexpr int kWarps = 4;   /* warps per CTA */
constexpr int kSharedRowLimit = 2048;

template <int NCols, int WarpsPerRow, int RowsPerWarp, bool EvictFirst>
__global__ void __launch_bounds__(128, (NCols >= 4) ? 4 : 8)
matvec_q40(const unsigned char *__restrict__ w, const unsigned char *__restrict__ x_q8,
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
        const uint32_t c0 = fifi_matvec::u32_align2_ldg_opt(wb0 + 2 + 4 * sub, EvictFirst);
        const int v0_0 = (int)__vsub4(c0 & 0x0F0F0F0Fu, 0x08080808u);
        const int v1_0 = (int)__vsub4((c0 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        const float dw0 = fifi_matvec::half_at_ldg(wb0);
        int v0_1 = 0, v1_1 = 0;
        float dw1 = 0.0f;
        if constexpr (RowsPerWarp == 2) {
            if (live1) {
                const unsigned char *wb1 = w1 + (size_t)b * kBlockBytes;
                const uint32_t c1 = fifi_matvec::u32_align2_ldg_opt(wb1 + 2 + 4 * sub, EvictFirst);
                v0_1 = (int)__vsub4(c1 & 0x0F0F0F0Fu, 0x08080808u);
                v1_1 = (int)__vsub4((c1 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                dw1 = fifi_matvec::half_at_ldg(wb1);
            }
        }
        #pragma unroll
        for (int col = 0; col < NCols; ++col) {
            const unsigned char *act = x_q8 + (size_t)col * x_row_bytes + (size_t)b * kXBlock;
            const int *aq = reinterpret_cast<const int *>(act + 4);
            const int a0 = __ldg(&aq[sub]);
            const int a1 = __ldg(&aq[sub + 4]);
            const float dx = fifi_matvec::half_at_ldg(act);
            const int dp0 = __dp4a(v1_0, a1, __dp4a(v0_0, a0, 0));
            acc[0][col] = __fmaf_rn(__fmul_rn(dw0, dx), (float)dp0, acc[0][col]);
            if constexpr (RowsPerWarp == 2) {
                const int dp1 = __dp4a(v1_1, a1, __dp4a(v0_1, a0, 0));
                acc[1][col] = __fmaf_rn(__fmul_rn(dw1, dx), (float)dp1, acc[1][col]);
            }
        }
    }
    __shared__ float ws[kWarps][RowsPerWarp][NCols];
    fifi_matvec::finish_cta_rows<kWarps, WarpsPerRow, RowsPerWarp, NCols>(
        acc, ws, warp, lane, share, row0, rows, live0, live1, y);
}

/* Depends ONLY on (rows, k) so column j of any 1..8-column launch is bit-identical to ncols=1. */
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
void launch_cols(int warps_per_row, const inference_cuda_matvec_q40_args &args,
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
            matvec_q40<NCols, SHARES, kRpw, true><<<grid, block, 0, stream>>>( \
                w, x_q8, args.y, args.rows, w_blocks, x_row_bytes); \
        } else { \
            matvec_q40<NCols, SHARES, kRpw, false><<<grid, block, 0, stream>>>( \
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

extern "C" int inference_cuda_matvec_q40_launch(const inference_cuda_matvec_q40_args *args,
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
        if (k <= 0 || k % kQK != 0 || rows <= 0 || ncols <= 0 || ncols > 8) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (x_row_bytes < (size_t)(k / 32) * kXBlock ||
            x_row_bytes > SIZE_MAX / (size_t)ncols) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int w_blocks = k / kQK;
        const size_t w_bytes = (size_t)rows * (size_t)w_blocks * kBlockBytes;
        const size_t x_bytes = x_row_bytes * (size_t)ncols;
        const size_t y_bytes = (size_t)rows * (size_t)ncols * sizeof(float);
        if (!fifi_matvec::aligned(args->w, 2) || !fifi_matvec::aligned(args->x_q8, 4) ||
            !fifi_matvec::aligned(args->y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (!fifi_matvec::apart(args->w, w_bytes, args->y, y_bytes) ||
            !fifi_matvec::apart(args->x_q8, x_bytes, args->y, y_bytes)) {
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
