/*
 * The in-house Q4_K decode matvec, sibling of matvec_q80.cu. No vendored includes: the
 * weights are the file's own 144-byte Q4_K super-blocks as the CPU oracle of
 * resident/matvec_q/tests.rs reads them (an f16 d, an f16 dmin, 12 packed scale bytes, 128
 * code bytes): group g of a block (32 values) takes the low nibbles of the 32 code bytes at
 * 32 * (g / 2) for an even g and the high nibbles for an odd g, and a weight is
 * d * sc * q - dmin * m with the 6-bit scale sc and minimum m of the group (resident/k4_scales.cuh,
 * the one home of the rule). The activation is the shared quantize_q8_1 output (36 bytes per
 * 32 values), and the arithmetic is plain f32.
 *
 * Four warps form a 128-thread CTA. Sixteen lanes cooperate on one 256-value super-block (two
 * super-blocks per warp per pass, 512 values): each lane reads 8 contiguous code bytes (one
 * 8-byte uint2 load when w is 8-byte aligned, two u16-assembled u32 words otherwise), decoding
 * 8 low-nibble values and 8 high-nibble values for the same chunk, and pairs them via __dp4a
 * with the matching q8_1 activation words. One, two, or four warps share a row (warps_per_row_for
 * depends only on (rows, k), never on ncols or RowsPerWarp). At ncols >= 4 each warp reuses the
 * loaded activations across two adjacent weight rows (RowsPerWarp = 2); at ncols <= 3 each warp
 * owns one row at a time. Every column executes the same lane arithmetics in the same order:
 * column j of any 1..16-column launch is bit-identical to a 1-column launch over the same bytes.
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
#include "resident/k4_scales.cuh"
#include "resident/matvec_common.cuh"
#include "resident/matvec_q4k.h"

namespace {

constexpr int kQK = 256;          /* values per Q4_K super-block */
constexpr int kBlockBytes = 144;
constexpr int kXBlock = 36;       /* bytes per q8_1 block of 32 values */
constexpr int kWarps = 4;         /* warps per CTA */
constexpr int kSharedRowLimit = 2048;

__device__ __forceinline__ float half_at(const unsigned char *p) {
    return __half2float(*(const __half *)p);
}

template <bool Wide, bool AlignedTile>
__device__ __forceinline__ void load_q4k_row(const unsigned char *base, int sb, int tid, int chunk,
                                             bool evict_first,
                                             int &ql0, int &ql1, int &qh0, int &qh1, float &ds0,
                                             float &dm0, float &ds1, float &dm1) {
    const unsigned char *blk = base + (size_t)sb * kBlockBytes;
    unsigned sc0, mn0, sc1, mn1;
    uint4 head{};
    if constexpr (AlignedTile) {
        head = *(const uint4 *)blk;
        scale_min_k4(head, 2 * chunk, sc0, mn0);
        scale_min_k4(head, 2 * chunk + 1, sc1, mn1);
    } else {
        scale_min_k4(blk + 4, 2 * chunk, sc0, mn0);
        scale_min_k4(blk + 4, 2 * chunk + 1, sc1, mn1);
    }
    const unsigned char *code = blk + 16 + 8 * tid;
    uint32_t u0, u1;
    if constexpr (Wide) {
        /* Launch entry chooses Wide only when w is 8-byte aligned; 144 and 16 + 8*tid are
         * multiples of 8, so code is always 8-byte aligned here. */
        const uint2 p = fifi_matvec::ld_u2_opt((const uint2 *)code, evict_first);
        u0 = p.x;
        u1 = p.y;
    } else {
        u0 = fifi_matvec::u32_align2_opt(code, evict_first);
        u1 = fifi_matvec::u32_align2_opt(code + 4, evict_first);
    }
    ql0 = (int)(u0 & 0x0F0F0F0Fu);
    ql1 = (int)(u1 & 0x0F0F0F0Fu);
    qh0 = (int)((u0 >> 4) & 0x0F0F0F0Fu);
    qh1 = (int)((u1 >> 4) & 0x0F0F0F0Fu);
    const float d = AlignedTile ? __half2float(__ushort_as_half((unsigned short)head.x)) : half_at(blk);
    const float dmin = AlignedTile ? __half2float(__ushort_as_half((unsigned short)(head.x >> 16)))
                                   : half_at(blk + 2);
    ds0 = __fmul_rn(d, (float)sc0);
    dm0 = -__fmul_rn(dmin, (float)mn0);
    ds1 = __fmul_rn(d, (float)sc1);
    dm1 = -__fmul_rn(dmin, (float)mn1);
}

/* 128-thread CTA: 8 blocks/SM at NCols <= 3 (64 regs/thread budget), 4 blocks/SM at NCols >= 4
 * (128 regs/thread budget so 2-row x NCols accumulators stay spill-free in registers). */
template <int NCols, int WarpsPerRow, int RowsPerWarp, bool Wide, int TileK = 0,
          bool EvictFirst = false>
__global__ void __launch_bounds__(128, (NCols >= 4) ? 4 : 8)
matvec_q4k(const unsigned char *__restrict__ w, const unsigned char *__restrict__ x_q8,
           float *__restrict__ y, int rows, int nblocks, size_t x_row_bytes) {
    static_assert(kWarps % WarpsPerRow == 0, "a block's warps divide evenly over its rows");
    constexpr bool AlignedTile = TileK != 0;
    if constexpr (AlignedTile) {
        static_assert((TileK == 4096 || TileK == 12288) && Wide && NCols == 8 &&
                      WarpsPerRow == 1 && RowsPerWarp == 2);
        nblocks = TileK / kQK;
        x_row_bytes = TileK / 32 * kXBlock;
    }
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
    const int chunk = tid >> 2;
    const int pair = tid & 3;
    float acc[RowsPerWarp][NCols] = {};
    constexpr int kUnroll = (NCols <= 2 && RowsPerWarp == 1) ? 4 : 1;
    #pragma unroll kUnroll
    for (int sb = live0 ? (sb_in_warp + 2 * share) : nblocks; sb < nblocks;
         sb += 2 * WarpsPerRow) {
        int ql0_0, ql1_0, qh0_0, qh1_0;
        float ds0_0, dm0_0, ds1_0, dm1_0;
        load_q4k_row<Wide, AlignedTile>(w0, sb, tid, chunk, EvictFirst, ql0_0, ql1_0, qh0_0, qh1_0, ds0_0, dm0_0, ds1_0,
                           dm1_0);
        int ql0_1 = 0, ql1_1 = 0, qh0_1 = 0, qh1_1 = 0;
        float ds0_1 = 0.0f, dm0_1 = 0.0f, ds1_1 = 0.0f, dm1_1 = 0.0f;
        if constexpr (RowsPerWarp == 2) {
            if (AlignedTile || live1) {
                load_q4k_row<Wide, AlignedTile>(w1, sb, tid, chunk, EvictFirst, ql0_1, ql1_1, qh0_1, qh1_1, ds0_1, dm0_1,
                                   ds1_1, dm1_1);
            }
        }
        const size_t g_off = (size_t)(8 * sb + 2 * chunk) * kXBlock;
        #pragma unroll
        for (int col = 0; col < NCols; ++col) {
            const unsigned char *act0 = x_q8 + (size_t)col * x_row_bytes + g_off;
            const unsigned char *act1 = act0 + kXBlock;
            const int *aq0 = (const int *)(act0 + 4);
            const int *aq1 = (const int *)(act1 + 4);
            const int a0 = aq0[2 * pair];
            const int a1 = aq0[2 * pair + 1];
            int a2, a3;
            if constexpr (AlignedTile) {
                // Each pair starts on 72 bytes; the second group's codes start at +40.
                const int2 words = ((const int2 *)aq1)[pair];
                a2 = words.x;
                a3 = words.y;
            } else {
                a2 = aq1[2 * pair];
                a3 = aq1[2 * pair + 1];
            }
            const float dx0 = half_at(act0);
            const float dx1 = half_at(act1);
            const float sum0 = (float)__dp4a(a1, 0x01010101, __dp4a(a0, 0x01010101, 0));
            const float sum1 = (float)__dp4a(a3, 0x01010101, __dp4a(a2, 0x01010101, 0));
            const float dot0_0 = (float)__dp4a(ql1_0, a1, __dp4a(ql0_0, a0, 0));
            const float dot1_0 = (float)__dp4a(qh1_0, a3, __dp4a(qh0_0, a2, 0));
            const float t0_0 = __fmaf_rn(ds0_0, dot0_0, __fmul_rn(dm0_0, sum0));
            const float t1_0 = __fmaf_rn(ds1_0, dot1_0, __fmul_rn(dm1_0, sum1));
            acc[0][col] = __fmaf_rn(dx1, t1_0, __fmaf_rn(dx0, t0_0, acc[0][col]));
            if constexpr (RowsPerWarp == 2) {
                const float dot0_1 = (float)__dp4a(ql1_1, a1, __dp4a(ql0_1, a0, 0));
                const float dot1_1 = (float)__dp4a(qh1_1, a3, __dp4a(qh0_1, a2, 0));
                const float t0_1 = __fmaf_rn(ds0_1, dot0_1, __fmul_rn(dm0_1, sum0));
                const float t1_1 = __fmaf_rn(ds1_1, dot1_1, __fmul_rn(dm1_1, sum1));
                acc[1][col] = __fmaf_rn(dx1, t1_1, __fmaf_rn(dx0, t0_1, acc[1][col]));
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

/* Up to four warps share a row while rows <= kSharedRowLimit, capped by the number of 512-value
 * warp passes in k. Depends ONLY on (rows, k) — never on RowsPerWarp or NCols — so column j of
 * any 1..16-column launch is bit-identical to a 1-column launch. */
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
void launch_cols(int warps_per_row, const inference_cuda_matvec_q4k_args &args,
                 size_t x_row_bytes, cudaStream_t stream, bool evict_first) {
    constexpr int kRpw = (NCols >= 4) ? 2 : 1;
    const int row_groups = (args.rows - 1) / kRpw + 1;
    const int groups_per_block = kWarps / warps_per_row;
    const int blocks = (row_groups - 1) / groups_per_block + 1;
    const int nblocks = args.k / kQK;
    const unsigned char *w = (const unsigned char *)args.w;
    const unsigned char *x_q8 = (const unsigned char *)args.x_q8;
    const bool wide = aligned(args.w, 8);
    dim3 grid(blocks), block(kWarps * 32);
#define LAUNCH(SHARES, WIDE) \
    do { \
        if (evict_first) { \
            matvec_q4k<NCols, SHARES, kRpw, WIDE, 0, true><<<grid, block, 0, stream>>>( \
                w, x_q8, args.y, args.rows, nblocks, x_row_bytes); \
        } else { \
            matvec_q4k<NCols, SHARES, kRpw, WIDE, 0, false><<<grid, block, 0, stream>>>( \
                w, x_q8, args.y, args.rows, nblocks, x_row_bytes); \
        } \
    } while (0)
    if (warps_per_row == 1) {
        if (wide) {
            LAUNCH(1, true);
        } else {
            LAUNCH(1, false);
        }
    } else if (warps_per_row == 2) {
        if (wide) {
            LAUNCH(2, true);
        } else {
            LAUNCH(2, false);
        }
    } else {
        if (wide) {
            LAUNCH(4, true);
        } else {
            LAUNCH(4, false);
        }
    }
#undef LAUNCH
}

#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
template <int K, int Rows>
bool try_tile(const inference_cuda_matvec_q4k_args &args, size_t x_row_bytes, void *stream,
              bool evict_first) {
    // Alignment holds across all rows: weight blocks are 144 B, input block pairs 72 B.
    static_assert(Rows % (2 * kWarps) == 0 && Rows > kSharedRowLimit);
    if (args.ncols != 8 || args.k != K || args.rows != Rows ||
        x_row_bytes != K / 32 * kXBlock || !aligned(args.w, 16) || !aligned(args.x_q8, 8)) {
        return false;
    }
    if (evict_first) {
        matvec_q4k<8, 1, 2, true, K, true><<<Rows / (2 * kWarps), kWarps * 32, 0, (cudaStream_t)stream>>>(
            (const unsigned char *)args.w, (const unsigned char *)args.x_q8, args.y,
            Rows, K / kQK, x_row_bytes);
    } else {
        matvec_q4k<8, 1, 2, true, K, false><<<Rows / (2 * kWarps), kWarps * 32, 0, (cudaStream_t)stream>>>(
            (const unsigned char *)args.w, (const unsigned char *)args.x_q8, args.y,
            Rows, K / kQK, x_row_bytes);
    }
    return true;
}
#endif

template <bool TryTile, bool TryLongK = false>
int launch(const inference_cuda_matvec_q4k_args *args, size_t x_row_bytes, void *stream,
           int *out_stage) {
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
        /* The f16 scales of a 144-byte block start at an even offset from w, so 2 bytes of
         * weight alignment are enough; the q8_1 rows and the f32 out want 4. */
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
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
        if (!(TryTile && try_tile<4096, 12288>(*args, x_row_bytes, stream, evict_first)) &&
            !(TryLongK && try_tile<12288, 4096>(*args, x_row_bytes, stream, evict_first)))
#endif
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

}  // namespace

extern "C" int inference_cuda_matvec_q4k_launch(const inference_cuda_matvec_q4k_args *args,
                                                size_t x_row_bytes, void *stream, int *out_stage) {
    return launch<false>(args, x_row_bytes, stream, out_stage);
}

#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
extern "C" int inference_cuda_matvec_q4k_tile_launch(const inference_cuda_matvec_q4k_args *args,
                                                     size_t x_row_bytes, void *stream, int *out_stage) {
    return launch<true>(args, x_row_bytes, stream, out_stage);
}

extern "C" int inference_cuda_matvec_q4k_tiles_launch(const inference_cuda_matvec_q4k_args *args,
                                                      size_t x_row_bytes, void *stream, int *out_stage) {
    return launch<true, true>(args, x_row_bytes, stream, out_stage);
}
#endif
