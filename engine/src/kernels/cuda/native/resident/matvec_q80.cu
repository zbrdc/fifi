/*
 * The in-house Q8_0 decode matvec, sibling of matvec_q40.cu. No vendored includes:
 * the weights are the file's own 34-byte Q8_0 blocks (an f16 scale d, then 32 int8
 * quants; value i of the block is d * q_i), the activation is the shared quantize_q8_1
 * output (36 bytes per 32 values: fp16 d, fp16 s, 32 int8 quants), and the arithmetic is
 * plain f32.
 *
 * The geometry is the simplest of the family: one 32-value weight block faces exactly one
 * q8_1 block, so lane l owns value l of every block — one int8 weight quant, one int8
 * activation quant, one fma per block. One warp owns one weight row, or four share it (below),
 * and a warp walks every activation column in turn, so a row's blocks stay hot in cache across
 * columns.
 *
 * Unlike the vendored mul_mat_vec_q launcher, whose launch geometry changes with the column
 * count (columns then differ between an ncols launch and single-column launches — the row
 * that fails at 5e-4 relative), this kernel computes every (row, column) dot with the same
 * lane arithmetics regardless of ncols: column j of an 8-column launch is bit-identical to
 * a 1-column launch over the same bytes.
 *
 * A launch of few blocks puts four warps on a row (kSharedRowBlocks says how few): a block then
 * covers two rows, each warp takes the blocks b, lane + 32 * share, lane + 32 * share + 128, ...,
 * and the row's first warp adds the four warp sums in share order through shared memory. The
 * one-warp launch keeps the fold above.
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
#include "resident/matvec_q80.h"

namespace {

const int kQK = 32;     /* values per Q8_0 block */
const int kBlockBytes = 34;
const int kXBlock = 36; /* bytes per q8_1 block of 32 values */
const int kWarps = 8;   /* warps per CTA */

__device__ __forceinline__ float half_at(const unsigned char *p) {
    return __half2float(*(const __half *)p);
}

/* Four weight quants as one dp4a operand. The 34-byte Q8_0 block puts its quants
 * at offset 2, so only 2-byte alignment holds; two u16 loads build the int. */
__device__ __forceinline__ int quants4_w(const unsigned char *q, int group) {
    const uint16_t *p = (const uint16_t *)(q + group * 4);
    return (int)p[0] | ((int)p[1] << 16);
}

template <int NCols, int WarpsPerRow>
__global__ void __launch_bounds__(256, 4) matvec_q80(const unsigned char *__restrict__ w,
                                                     const unsigned char *__restrict__ x_q8,
                                                     float *__restrict__ y, int k, int rows,
                                                     int w_blocks, size_t x_row_bytes) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    static_assert(kWarps % WarpsPerRow == 0, "a block's warps divide evenly over its rows");
    const int row = blockIdx.x * (kWarps / WarpsPerRow) + warp / WarpsPerRow;
    const int share = warp % WarpsPerRow;  /* which of the row's warps this warp is */
    const bool live = row < rows;
    /* A warp past the last row has no work. When multiple warps share a row it still has to reach
     * the block's barrier below, so only a warp that owns its row alone returns here. */
    if (!live && WarpsPerRow == 1) {
        return;
    }
    const unsigned char *wrow = w + (size_t)row * w_blocks * kBlockBytes;
    /* One warp per row, one LANE per 32-value block: the lane chains eight dp4a
     * over the whole block (an exact integer dot), folds the two f16 scales in
     * once, and accumulates in block order with the b&32 split; the reduce is a
     * full xor tree. Every column repeats the same sequence, so the results do
     * not depend on how many columns share the launch. The column count is a
     * template parameter so the accumulators stay in registers; __fmaf_rn pins the
     * fused form, as a runtime-column loop over local arrays would otherwise emit
     * a multiply and an add (two roundings). */
    float acc0[NCols] = {}, acc1[NCols] = {};
    for (int b = live ? lane + 32 * share : w_blocks; b < w_blocks; b += 32 * WarpsPerRow) {
        const unsigned char *wb = wrow + (size_t)b * kBlockBytes;
        int v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = quants4_w(wb + 2, i);
        }
        const float d_w = half_at(wb);
        #pragma unroll
        for (int col = 0; col < NCols; ++col) {
            const unsigned char *act = x_q8 + (size_t)col * x_row_bytes + (size_t)b * kXBlock;
            const int *a = (const int *)(act + 4);
            int d0 = 0, d1 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d0 = __dp4a(v[i], a[i], d0);
                d1 = __dp4a(v[i + 4], a[i + 4], d1);
            }
            const float s = d_w * half_at(act);
            if (b & 32) {
                acc1[col] = __fmaf_rn(s, (float)(d0 + d1), acc1[col]);
            } else {
                acc0[col] = __fmaf_rn(s, (float)(d0 + d1), acc0[col]);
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
        /* Every thread of the block has left the loop, a warp without a row included, so the
         * barrier is safe for a block whose second row is past the end. */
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
 * capped by the number of warps that actually have work in k (matvec_q4k.cu). */
constexpr int kSharedRowBlocks = 256;

int warps_per_row_for(int rows, int k) {
    if ((rows + kWarps - 1) / kWarps > kSharedRowBlocks) {
        return 1;
    }
    const int blocks = k / kQK;
    if (blocks <= 32) {
        return 1;
    }
    if (blocks <= 64) {
        return 2;
    }
    return 4;
}

template <int NCols>
void launch_cols(int warps_per_row, int blocks, const inference_cuda_matvec_q80_args &args,
                 int w_blocks, size_t x_row_bytes, cudaStream_t stream) {
    const unsigned char *w = (const unsigned char *)args.w;
    const unsigned char *x_q8 = (const unsigned char *)args.x_q8;
    dim3 grid(blocks), block(kWarps * 32);
#define LAUNCH(SHARES) \
    matvec_q80<NCols, SHARES><<<grid, block, 0, stream>>>( \
        w, x_q8, args.y, args.k, args.rows, w_blocks, x_row_bytes)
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

extern "C" int inference_cuda_matvec_q80_launch(const inference_cuda_matvec_q80_args *args,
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
        const int w_blocks = k / kQK;
        const size_t w_bytes = (size_t)rows * (size_t)w_blocks * kBlockBytes;
        const size_t x_bytes = x_row_bytes * (size_t)ncols;
        const size_t y_bytes = (size_t)rows * (size_t)ncols * sizeof(float);
        /* The f16 scale of a 34-byte block starts at an even offset from w, so 2 bytes of
         * weight alignment are enough; the q8_1 rows and the f32 out want 4. */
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
        launch_cols<N>(warps_per_row, blocks, *args, w_blocks, x_row_bytes, \
                       (cudaStream_t)stream); \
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
