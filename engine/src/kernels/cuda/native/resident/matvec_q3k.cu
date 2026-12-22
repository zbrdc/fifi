/*
 * The in-house Q3_K decode matvec, aligned with matvec_q4k.cu and matvec_common.cuh.
 * Native 110-byte Q3_K blocks (32 hmask, 64 qs, 12 packed 6-bit scales, f16 d at +108)
 * against q8_1 activations (36 bytes per 32 values).
 *
 * Four warps form a 128-thread CTA. Sixteen lanes cooperate on one 256-value super-block
 * (two super-blocks per warp per pass, 512 values): each lane reads 4 contiguous qs bytes
 * and 4 matching hmask bytes via two u16 loads (safe for 2-byte-aligned 110-byte blocks),
 * keeping them packed across all four 2-bit quarters j=0..3 so qs is read once per super-block
 * and hmask/scales/d are halved versus 32 lanes/SB. Each quarter decodes to exact signed
 * int8 (-4..3) via __vsub4 and dots via __dp4a against its q8_1 block. Columns tile inside
 * the weight loop (RowsPerWarp=2 at ncols>=4) with bit-exact column-invariance across 1..8.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/matvec_common.cuh"
#include "resident/matvec_q3k.h"

namespace {

constexpr int kQK = 256;    /* values per Q3_K block */
constexpr int kBlockBytes = 110;
constexpr int kXBlock = fifi_matvec::kQ81BlockBytes;
constexpr int kWarps = 4;   /* warps per CTA */
constexpr int kSharedRowLimit = 2048;

__device__ __forceinline__ int q3k_scale_of(uint32_t s0, uint32_t s1, uint32_t s2, int is) {
    const int row = is >> 2;
    const int byte = is & 3;
    const uint32_t lo_w = (row & 1) ? s1 : s0;
    const int lo = ((lo_w >> (8 * byte + 4 * (row >> 1))) & 0x0Fu);
    const int hi = ((s2 >> (8 * byte + 2 * row)) & 0x03u) << 4;
    return lo | hi;
}

__device__ __forceinline__ void load_q3k_row(const unsigned char *base, int b, int half,
                                             int grp, int w4, bool evict_first,
                                             uint32_t &qs_w, uint32_t &hm_w,
                                             float (&ds)[4]) {
    const unsigned char *blk = base + (size_t)b * kBlockBytes;
    qs_w = fifi_matvec::u32_align2_ldg_opt(blk + 32 + 32 * half + 16 * grp + 4 * w4, evict_first);
    hm_w = fifi_matvec::u32_align2_ldg(blk + 16 * grp + 4 * w4);
    const uint32_t s0 = fifi_matvec::u32_align2_ldg(blk + 96);
    const uint32_t s1 = fifi_matvec::u32_align2_ldg(blk + 100);
    const uint32_t s2 = fifi_matvec::u32_align2_ldg(blk + 104);
    const float d = fifi_matvec::half_at_ldg(blk + 108);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        ds[j] = __fmul_rn(d, (float)(q3k_scale_of(s0, s1, s2, 8 * half + 2 * j + grp) - 32));
    }
}

__device__ __forceinline__ int decode_q3k_quarter(uint32_t qs_w, uint32_t hm_w, int half, int j) {
    const uint32_t q = (qs_w >> (2 * j)) & 0x03030303u;
    const uint32_t m = (~(hm_w >> (4 * half + j))) & 0x01010101u;
    return (int)__vsub4(q, m << 2);
}

template <int NCols, int WarpsPerRow, int RowsPerWarp, bool EvictFirst>
__global__ void __launch_bounds__(128, (NCols >= 4) ? 4 : 8)
matvec_q3k(const unsigned char *__restrict__ w, const unsigned char *__restrict__ x_q8,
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
    const int sb_in_warp = lane >> 4;
    const int tid = lane & 15;
    const int half = tid >> 3;
    const int grp = (tid >> 2) & 1;
    const int w4 = tid & 3;
    const int x_word = 4 * grp + w4;
    const int q8_base = 4 * half;
    float acc[RowsPerWarp][NCols] = {};
    constexpr int kUnroll = (NCols == 1 && RowsPerWarp == 1) ? 4 : 1;
    #pragma unroll kUnroll
    for (int b = live0 ? (sb_in_warp + 2 * share) : nblocks; b < nblocks;
         b += 2 * WarpsPerRow) {
        uint32_t qs0 = 0u, hm0 = 0u;
        float ds0[4] = {};
        load_q3k_row(w0, b, half, grp, w4, EvictFirst, qs0, hm0, ds0);
        uint32_t qs1 = 0u, hm1 = 0u;
        float ds1[4] = {};
        if constexpr (RowsPerWarp == 2) {
            if (live1) {
                load_q3k_row(w1, b, half, grp, w4, EvictFirst, qs1, hm1, ds1);
            }
        }
        const size_t q8_off = (size_t)(8 * b + q8_base) * kXBlock;
        #pragma unroll
        for (int col = 0; col < NCols; ++col) {
            const unsigned char *act_base = x_q8 + (size_t)col * x_row_bytes + q8_off;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned char *act = act_base + (size_t)j * kXBlock;
                const int a = __ldg(reinterpret_cast<const int *>(act + 4) + x_word);
                const float dx = fifi_matvec::half_at_ldg(act);
                const int v0 = decode_q3k_quarter(qs0, hm0, half, j);
                acc[0][col] = __fmaf_rn(__fmul_rn(ds0[j], dx), (float)__dp4a(v0, a, 0), acc[0][col]);
                if constexpr (RowsPerWarp == 2) {
                    const int v1 = decode_q3k_quarter(qs1, hm1, half, j);
                    acc[1][col] = __fmaf_rn(__fmul_rn(ds1[j], dx), (float)__dp4a(v1, a, 0), acc[1][col]);
                }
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
    const int iters = k / 512;
    if (iters <= 2) {
        return 1;
    }
    if (iters <= 4) {
        return 2;
    }
    return 4;
}

template <int NCols>
void launch_cols(int warps_per_row, const inference_cuda_matvec_q3k_args &args,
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
            matvec_q3k<NCols, SHARES, kRpw, true><<<grid, block, 0, stream>>>( \
                w, x_q8, args.y, args.rows, nblocks, x_row_bytes); \
        } else { \
            matvec_q3k<NCols, SHARES, kRpw, false><<<grid, block, 0, stream>>>( \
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

extern "C" int inference_cuda_matvec_q3k_launch(const inference_cuda_matvec_q3k_args *args,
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
        const size_t w_bytes = (size_t)rows * (size_t)(k / kQK) * kBlockBytes;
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
