/*
 * The in-house dequantizing prefill GEMM. y = W . x: the weight is the file's own native
 * quant blocks, decoded into shared memory one 64 x 64 tile at a time by the per-type
 * decoder (gemm_dq_decoders.cuh) and multiplied against an f16 activation tile, f32
 * accumulation. No repack, no f16 copy of the weights, no vendored code.
 *
 * Tile: BM = BN = BK = 64, 256 threads (eight warps). Per k-step of 64 values: threads 0..63
 * each decode one weight-tile row — a single decode_chunk call writes that row's 64
 * dequantized values straight into shared memory, no local staging — while threads 64..255
 * load the activation tile; then each warp multiplies its 16 x 32 slice of the output tile on
 * the tensor cores (16 x 16 x 16 half fragments, f32 accumulators) from shared memory. The A
 * and B tiles carry a +8-half row-stride pad, so a fragment load spreads over the banks, and
 * keep every fragment pointer 32-byte aligned. The accumulators go through shared memory to
 * the output so that a warp writes consecutive rows of one column together.
 *
 * The 64-value k-step is the decoder's natural slice for the K-quants (a Q5_K chunk is
 * exactly 64 values), which is why BK is 64 for every type. Tail rows and columns are
 * bounds-checked (zero-filled loads, guarded stores), so any positive rows/ncols works.
 *
 * Every exported function has C linkage, takes and returns C types only, and wraps its body
 * in try/catch, like matvec_q5k.cu.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <climits>
#include <cstdlib>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "l2_policy.cuh"
#include "prefill/gemm_dq.h"
#include <string.h>

#include "prefill/gemm_dq_decoders.cuh"

namespace {

const int kBM = 64;
const int kBK = 64;
const int kThreads = 256; /* eight warps */
/* Row strides of the shared tiles in halves: a multiple of 8 (the fragment loads need 16-byte
 * rows) that is not a multiple of 64, so the rows of a fragment fall on different banks. */
const int kAStride = kBK + 8;
/* The activation tile is stored column-major (a column of the output is a contiguous run of k
 * values), so that a thread loads four consecutive k of one activation row as one float4 and
 * stores them as one 8-byte word; kBTStride is its column stride in halves. */
const int kBTStride = kBK + 8;

/* Shared bytes of the weight and activation tiles; the output tile of the epilogue reuses them. */
__host__ __device__ constexpr int tile_region_bytes(int bn) {
    const int tiles = kBM * kAStride * 2 + bn * kBTStride * 2;
    const int out = kBM * bn * 4;
    return tiles > out ? tiles : out;
}

/* Tri-state L2 streaming load hint for single-N-tile dense weight loads (zero cross-CTA reuse).
 * Uses shared l2_policy.cuh (L1::evict_last + L2::evict_first on sm_80+). Automatically enabled on
 * qualified sm_86; set FIFI_CUDA_GEMM_DQ_EVICT_FIRST=0 to roll back to __ldg everywhere, or =1 to
 * opt in on other devices. Cached once per process/device. */
inline bool gemm_dq_weight_evict_first_enabled() {
    static const int env_mode = []() {
        const char *env = std::getenv("FIFI_CUDA_GEMM_DQ_EVICT_FIRST");
        if (env == nullptr || env[0] == '\0') {
            return -1; /* unset: follow qualified default (sm_86) */
        }
        if (strcmp(env, "0") == 0) {
            return 0;
        }
        if (strcmp(env, "1") == 0) {
            return 1;
        }
        return 0;
    }();
    if (env_mode >= 0) {
        return env_mode == 1;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return false;
    }
    static int sm86_cache[64] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    };
    int cached = __atomic_load_n(&sm86_cache[dev], __ATOMIC_RELAXED);
    if (cached < 0) {
        int major = 0, minor = 0, integrated = 0;
        const bool ok =
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess;
        if (!ok) {
            (void)cudaGetLastError();
            return false;
        }
        cached = (major == 8 && minor == 6 && integrated == 0) ? 1 : 0;
        __atomic_store_n(&sm86_cache[dev], cached, __ATOMIC_RELAXED);
    }
    return cached == 1;
}

/* Coalesced warp-per-row staging of one tile's raw chunk bytes (`kChunkBytes` per row, covering
 * `kChunkBlocks` blocks). Each warp streams 8 rows (`row = warp, warp + 8, ...`) with contiguous
 * lane loads — 16-byte `uint4` when `kChunkBytes % 16 == 0`, otherwise 2-byte `uint16_t` (every
 * GGUF block size is even and entry checks >= 2-byte alignment) — with zero integer divisions and
 * 100% coalesced 32-byte L2 sectors. Tail rows beyond `rows` stage zeros. */
template <int kBlockBytes, int kChunkBytes, bool kEvictFirst>
__device__ __forceinline__ void stage_blocks(const unsigned char *w, int tile_m, int rows,
                                             int w_blocks, int chunk_block_off,
                                             unsigned char *stage) {
    static_assert(kChunkBytes % 2 == 0, "all GGUF chunk sizes must be 2-byte aligned");
    const size_t row_bytes = (size_t)w_blocks * kBlockBytes;
    const size_t chunk_off = (size_t)chunk_block_off * kBlockBytes;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int kWarps = kThreads / 32;
    if constexpr ((kChunkBytes & 15) == 0 && (kBlockBytes & 15) == 0) {
        constexpr int kQuads = kChunkBytes / 16;
        #pragma unroll
        for (int row = warp; row < kBM; row += kWarps) {
            const int grow = tile_m + row;
            const uint4 *src = grow < rows
                ? reinterpret_cast<const uint4 *>(w + (size_t)grow * row_bytes + chunk_off)
                : nullptr;
            uint4 *dst = reinterpret_cast<uint4 *>(stage + (size_t)row * kChunkBytes);
            #pragma unroll
            for (int q = lane; q < kQuads; q += 32) {
                dst[q] = src ? (kEvictFirst ? fifi_l2::ld_u4_nc_evict_first(src + q)
                                            : __ldg(src + q))
                             : make_uint4(0, 0, 0, 0);
            }
        }
    } else {
        constexpr int kShorts = kChunkBytes / 2;
        #pragma unroll
        for (int row = warp; row < kBM; row += kWarps) {
            const int grow = tile_m + row;
            const uint16_t *src = grow < rows
                ? reinterpret_cast<const uint16_t *>(w + (size_t)grow * row_bytes + chunk_off)
                : nullptr;
            uint16_t *dst = reinterpret_cast<uint16_t *>(stage + (size_t)row * kChunkBytes);
            #pragma unroll
            for (int j = lane; j < kShorts; j += 32) {
                dst[j] = src ? (kEvictFirst ? fifi_l2::ld_u16_nc_evict_first(src + j)
                                            : __ldg(src + j))
                             : 0u;
            }
        }
    }
}

template <class D>
constexpr int stage_bytes_of = kBM * D::kChunkBlocks * D::kBlockBytes;

bool aligned(const void *p, size_t alignment) { return (uintptr_t)p % alignment == 0; }

/* An activation as f16, saturated at the largest finite half: an f32 beyond 65504 would
 * otherwise become infinity and turn every output of its column into infinity or NaN. NaN stays
 * NaN. */
__device__ __forceinline__ __half to_half_saturated(float v) {
    return __float2half(v > 65504.0f ? 65504.0f : (v < -65504.0f ? -65504.0f : v));
}

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

/* The grouped (per-expert) launch: the compact columns of expert e are the entries
 * expert_bounds[e] .. expert_bounds[e + 1] of ids_dst, each the token slot whose activation row
 * and output row the column reads and writes. Slot s reads activation row s / x_div and writes
 * output row s. */
struct GroupedArgs {
    const int *ids_dst;
    const int *bounds;
    size_t expert_stride; /* bytes between the weights of consecutive experts */
    int n_experts;
    int x_div;
};

/* Tile `tile` of the grouped launch: tiles are numbered expert after expert, ceil(n_e / bn)
 * for expert e. One warp finds the expert and the tile inside it (out[0] = -1 when `tile` is
 * past the last): each lane totals the tiles of its own run of experts, a shuffle scan gives
 * the run starts, and the lane whose run holds `tile` walks it. */
__device__ void find_tile(const int *bounds, int n_experts, int bn, int tile, int *out) {
    const int lane = (int)threadIdx.x;
    const int per = (n_experts + 31) / 32;
    const int e0 = min(lane * per, n_experts);
    const int e1 = min(e0 + per, n_experts);
    int count = 0;
    for (int e = e0; e < e1; ++e) {
        count += (bounds[e + 1] - bounds[e] + bn - 1) / bn;
    }
    int inclusive = count;
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inclusive, off);
        if (lane >= off) {
            inclusive += v;
        }
    }
    const int exclusive = inclusive - count;
    const unsigned owner = __ballot_sync(0xffffffffu, tile >= exclusive && tile < inclusive);
    if (owner == 0) {
        if (lane == 0) {
            out[0] = -1;
        }
        return;
    }
    if (lane == __ffs(owner) - 1) {
        int t = tile - exclusive;
        for (int e = e0; e < e1; ++e) {
            const int tiles = (bounds[e + 1] - bounds[e] + bn - 1) / bn;
            if (t < tiles) {
                out[0] = e;
                out[1] = t;
                return;
            }
            t -= tiles;
        }
    }
}

/* One 64 x BN output tile of y = W . x (BN 64, or 128 for the grouped launch). Dense: tile
 * (blockIdx.x, blockIdx.y) of the rows x ncols product. Grouped: blockIdx.x is the row tile and
 * blockIdx.y a tile number of the grouped launch (find_tile); the weights are that expert's, the
 * columns its compact columns, and the activation and output rows are addressed through the
 * token slots (GroupedArgs). A wider tile decodes each weight tile once for twice the columns. */
template <class D, bool kGrouped, int BN, bool kEvictFirst = false>
__global__ void __launch_bounds__(kThreads, 2)
    gemm_dq_kernel(const unsigned char *w, const __half *x, float *y, int k, int rows, int ncols,
                   int w_blocks, int x_col_stride, int y_col_stride, int x_f32,
                   gguf::Tab<D::kTabWords> tab, GroupedArgs grouped) {
    constexpr int kFrags = BN / 32; /* 16-column fragments per warp */
    constexpr int kDecodeThreads = kBM * D::kParts;
    constexpr int kLoadBThreads = kThreads - kDecodeThreads;
    static_assert(kLoadBThreads >= 64, "remaining threads load activation tile B in parallel");
    constexpr int kChunksPerBlock = D::kQK > 64 ? D::kQK / 64 : 1;
    static_assert((kChunksPerBlock & (kChunksPerBlock - 1)) == 0,
                  "kChunksPerBlock must be a power of two");
    extern __shared__ __align__(128) __half smem[]; /* A [kBM][kAStride], B [BN][kBTStride], raw blocks, table */
    __half *a = smem;                  /* the decoded weight tile */
    __half *b = smem + kBM * kAStride; /* the activation tile, column-major */
    unsigned char *stage = reinterpret_cast<unsigned char *>(smem) + tile_region_bytes(BN);
    /* The type's lookup table (a 4-word dummy for the K-quant decoders), after the raw blocks. */
    uint32_t *stab = reinterpret_cast<uint32_t *>(stage + stage_bytes_of<D>);
    const int tile_m = blockIdx.x * kBM;
    int tile_n = blockIdx.y * BN;
    __shared__ int s_xoff[kGrouped ? BN : 1]; /* grouped: per tile column, its activation row offset or -1 */
    __shared__ int s_yoff[kGrouped ? BN : 1]; /* grouped: its output row offset */
    __shared__ int s_tile[2];
    if constexpr (kGrouped) {
        if (threadIdx.x < 32) {
            find_tile(grouped.bounds, grouped.n_experts, BN, (int)blockIdx.y, s_tile);
        }
        __syncthreads();
        const int expert = s_tile[0];
        if (expert < 0) {
            return; /* uniform: exit before staging the lookup table */
        }
        const int lo = grouped.bounds[expert];
        const int count = grouped.bounds[expert + 1] - lo;
        tile_n = s_tile[1] * BN;
        w += (size_t)expert * grouped.expert_stride;
        for (int col = (int)threadIdx.x; col < BN; col += kThreads) {
            const int j = tile_n + col;
            if (j < count) {
                const int slot = grouped.ids_dst[lo + j];
                s_xoff[col] = (slot / grouped.x_div) * x_col_stride;
                s_yoff[col] = slot * y_col_stride;
            } else {
                s_xoff[col] = -1;
                s_yoff[col] = 0;
            }
        }
        ncols = count;
    }
    gguf::stage_table<D::kTabWords, kThreads>(tab, stab);
    const int tx = threadIdx.x;      /* 0..255 */
    const int warp = tx / 32;
    const int warp_r = warp % 4;     /* rows 16 * warp_r .. +16 of the tile */
    const int warp_c = warp / 4;     /* columns BN / 2 * warp_c .. +BN / 2 of the tile */
    const bool dense_f32_vec = !kGrouped && x_f32 != 0 && x_col_stride != 0 &&
                               (x_col_stride & 3) == 0 && ((uintptr_t)x & 15u) == 0;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[kFrags];
    #pragma unroll
    for (int f = 0; f < kFrags; ++f) {
        nvcuda::wmma::fill_fragment(acc[f], 0.0f);
    }
    const int chunks = k / 64;
    for (int c = 0; c < chunks; ++c) {
        /* Stage raw weight blocks only once per super-block (every 4 chunks for 256-value types).
         * `stage` is untouched during WMMA and synchronized after the previous decode_chunk, so
         * overwriting it here does not race with the previous step's WMMA on `a`/`b`. */
        if (kChunksPerBlock == 1 || (c & (kChunksPerBlock - 1)) == 0) {
            stage_blocks<D::kBlockBytes, D::kChunkBlocks * D::kBlockBytes, kEvictFirst>(
                w, tile_m, rows, w_blocks, D::chunk_block_off(c), stage);
        }
        /* Synchronizes: (1) previous WMMA done reading `a`/`b`, (2) `stage_blocks` done writing
         * `stage`, and on c == 0 (3) `stage_table` done writing `stab` and `s_xoff` ready. */
        __syncthreads();
        /* Overlap A decode (threads 0..kDecodeThreads-1) with B load (remaining threads). */
        if (tx < kDecodeThreads) {
            const int row = tx % kBM;
            D::decode_chunk(stage + (size_t)row * D::kChunkBlocks * D::kBlockBytes, c,
                            a + row * kAStride, stab, tx / kBM);
        } else {
            const int b_tx = tx - kDecodeThreads;
            if constexpr (kGrouped) {
                for (int q = b_tx; q < BN * (kBK / 4); q += kLoadBThreads) {
                    const int col = q / (kBK / 4);
                    const int kq = q % (kBK / 4);
                    const int xoff = s_xoff[col];
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (xoff >= 0) {
                        v = __ldg(reinterpret_cast<const float4 *>(
                            reinterpret_cast<const float *>(x) + (size_t)xoff + c * 64 + 4 * kq));
                    }
                    const __half2 lo = __halves2half2(to_half_saturated(v.x), to_half_saturated(v.y));
                    const __half2 hi = __halves2half2(to_half_saturated(v.z), to_half_saturated(v.w));
                    uint2 packed;
                    packed.x = *reinterpret_cast<const unsigned *>(&lo);
                    packed.y = *reinterpret_cast<const unsigned *>(&hi);
                    *reinterpret_cast<uint2 *>(b + col * kBTStride + 4 * kq) = packed;
                }
            } else if (dense_f32_vec) {
                for (int q = b_tx; q < BN * (kBK / 4); q += kLoadBThreads) {
                    const int col_in = q / (kBK / 4);
                    const int kq = q % (kBK / 4);
                    const int col = tile_n + col_in;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (col < ncols) {
                        v = __ldg(reinterpret_cast<const float4 *>(
                            reinterpret_cast<const float *>(x) + (size_t)col * x_col_stride +
                            c * 64 + 4 * kq));
                    }
                    const __half2 lo = __halves2half2(to_half_saturated(v.x), to_half_saturated(v.y));
                    const __half2 hi = __halves2half2(to_half_saturated(v.z), to_half_saturated(v.w));
                    uint2 packed;
                    packed.x = *reinterpret_cast<const unsigned *>(&lo);
                    packed.y = *reinterpret_cast<const unsigned *>(&hi);
                    *reinterpret_cast<uint2 *>(b + col_in * kBTStride + 4 * kq) = packed;
                }
            } else {
                for (int idx = b_tx; idx < kBK * BN; idx += kLoadBThreads) {
                    const int r = idx / BN;
                    const int col_in = idx % BN;
                    const int col = tile_n + col_in;
                    const int row_k = c * 64 + r;
                    const size_t x_at = x_col_stride ? (size_t)col * x_col_stride + row_k
                                                     : (size_t)row_k * ncols + col;
                    b[col_in * kBTStride + r] =
                        (row_k < k && col < ncols)
                            ? (x_f32 ? to_half_saturated(reinterpret_cast<const float *>(x)[x_at])
                                     : x[x_at])
                            : __float2half(0.0f);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < kBK / 16; ++kk) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half,
                                   nvcuda::wmma::row_major>
                fa;
            nvcuda::wmma::load_matrix_sync(fa, a + warp_r * 16 * kAStride + kk * 16, kAStride);
            #pragma unroll
            for (int f = 0; f < kFrags; ++f) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half,
                                       nvcuda::wmma::col_major>
                    fb;
                nvcuda::wmma::load_matrix_sync(
                    fb, b + (warp_c * (BN / 2) + f * 16) * kBTStride + kk * 16, kBTStride);
                nvcuda::wmma::mma_sync(acc[f], fa, fb, acc[f]);
            }
        }
    }
    /* The accumulators to shared memory, column-major (element [row][col] at col * 64 + row, over
     * the A and B tiles, which no warp reads any more), then out with consecutive threads on
     * consecutive rows of one column. */
    __syncthreads();
    float *tile_out = reinterpret_cast<float *>(smem);
    static_assert(kBM * BN * sizeof(float) <= tile_region_bytes(BN),
                  "the output tile reuses the A and B tiles");
    #pragma unroll
    for (int f = 0; f < kFrags; ++f) {
        nvcuda::wmma::store_matrix_sync(tile_out + (warp_c * (BN / 2) + f * 16) * kBM + warp_r * 16,
                                        acc[f], kBM, nvcuda::wmma::mem_col_major);
    }
    __syncthreads();
    for (int idx = tx; idx < kBM * BN; idx += kThreads) {
        const int col_in = idx / kBM;
        const int row = tile_m + idx % kBM;
        if (row >= rows) {
            continue;
        }
        if constexpr (kGrouped) {
            if (s_xoff[col_in] >= 0) {
                y[(size_t)s_yoff[col_in] + row] = tile_out[idx];
            }
        } else {
            const int col = tile_n + col_in;
            if (col < ncols) {
                y[y_col_stride ? (size_t)col * y_col_stride + row
                               : (size_t)row * ncols + col] = tile_out[idx];
            }
        }
    }
}

template <class D>
int launch(const inference_cuda_gemm_dq_args *args, void *stream, int *out_stage,
           const void *table = NULL, size_t table_bytes = 0) {
    const int k = args->k;
    const int rows = args->rows;
    const int ncols = args->ncols;
    const int x_col_stride = args->x_col_stride;
    const int y_col_stride = args->y_col_stride;
    const int x_f32 = args->x_f32;
    if (k <= 0 || k % D::kQK != 0 || k % 64 != 0 || rows < 1 || ncols < 1) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    if (args->x_col_stride != 0 &&
        (args->x_col_stride < k || (long long)ncols * args->x_col_stride > INT_MAX)) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    if (args->y_col_stride != 0 &&
        (args->y_col_stride < rows || (long long)ncols * args->y_col_stride > INT_MAX)) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    const int w_blocks = k / D::kQK;
    const size_t w_bytes = (size_t)w_blocks * (size_t)rows * D::kBlockBytes;
    const size_t x_elems =
        args->x_col_stride ? (size_t)(ncols - 1) * args->x_col_stride + k
                           : (size_t)k * (size_t)ncols;
    if (args->x_f32 != 0 && args->x_f32 != 1) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    const size_t y_elems =
        args->y_col_stride ? (size_t)(ncols - 1) * args->y_col_stride + rows
                           : (size_t)rows * (size_t)ncols;
    const size_t x_unit = args->x_f32 ? sizeof(float) : sizeof(__half);
    if (!apart(args->y, y_elems * sizeof(float), args->w, w_bytes) ||
        !apart(args->y, y_elems * sizeof(float), args->x, x_elems * x_unit)) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    gguf::Tab<D::kTabWords> tab;
    memset(&tab, 0, sizeof(tab));
    if (table_bytes > sizeof(tab) || (table_bytes != 0 && table == NULL)) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    if (table_bytes != 0) {
        memcpy(&tab, table, table_bytes);
    }
    // The lookup table rides a kernel argument, never a per-TU __constant__ array (see
    // native/constant_bank_guard.rs). Narrow dense batches (`ncols <= 32`, e.g. batched scoring
    // tiles and small prefills) use BN=32 to halve B-tile loads, WMMA B fragments and smem.
    if (ncols <= 32) {
        const dim3 grid((unsigned)((rows + kBM - 1) / kBM), 1u);
        const size_t smem = (size_t)tile_region_bytes(32) + (size_t)stage_bytes_of<D> +
                            4 * (size_t)D::kTabWords;
        if (gemm_dq_weight_evict_first_enabled()) {
            gemm_dq_kernel<D, false, 32, true><<<grid, kThreads, smem, (cudaStream_t)stream>>>(
                (const unsigned char *)args->w, (const __half *)args->x, args->y, k, rows, ncols,
                w_blocks, x_col_stride, y_col_stride, x_f32, tab, GroupedArgs{});
        } else {
            gemm_dq_kernel<D, false, 32, false><<<grid, kThreads, smem, (cudaStream_t)stream>>>(
                (const unsigned char *)args->w, (const __half *)args->x, args->y, k, rows, ncols,
                w_blocks, x_col_stride, y_col_stride, x_f32, tab, GroupedArgs{});
        }
    } else {
        const dim3 grid((unsigned)((rows + kBM - 1) / kBM), (unsigned)((ncols + 63) / 64));
        const size_t smem = (size_t)tile_region_bytes(64) + (size_t)stage_bytes_of<D> +
                            4 * (size_t)D::kTabWords;
        if (grid.y == 1u && gemm_dq_weight_evict_first_enabled()) {
            gemm_dq_kernel<D, false, 64, true><<<grid, kThreads, smem, (cudaStream_t)stream>>>(
                (const unsigned char *)args->w, (const __half *)args->x, args->y, k, rows, ncols,
                w_blocks, x_col_stride, y_col_stride, x_f32, tab, GroupedArgs{});
        } else {
            gemm_dq_kernel<D, false, 64, false><<<grid, kThreads, smem, (cudaStream_t)stream>>>(
                (const unsigned char *)args->w, (const __half *)args->x, args->y, k, rows, ncols,
                w_blocks, x_col_stride, y_col_stride, x_f32, tab, GroupedArgs{});
        }
    }
    Failure failure;
    const cudaError_t err = cudaGetLastError();
    gguf::note_argument_failure(err, sizeof(tab));
    failure.record(err, INFERENCE_CUDA_STAGE_LAUNCH);
    report_stage(out_stage, failure.stage);
    return (int)failure.err;
}

/* The tag a type switch hands to its callback. */
template <class D>
struct DecoderTag {
    using Type = D;
};

/* Calls f(DecoderTag<decoder>) for the GGUF type `type`: the K-quant and Q4_0 decoders of
 * gemm_dq_decoders.cuh, or the window decoder of every codebook type, Q2_K and IQ4_XS. */
template <class F>
int with_decoder(int type, F &&f) {
    using namespace gguf;
    using namespace gemm_dq;
    switch (type) {
    case kQ4_0: return f(DecoderTag<Q40Decoder>());
    case kQ3K: return f(DecoderTag<Q3kDecoder>());
    case kQ4K: return f(DecoderTag<Q4kDecoder>());
    case kQ5K: return f(DecoderTag<Q5kDecoder>());
    case kQ5_0: return f(DecoderTag<WindowDecoder<Q5_0>>());
    case kQ8_0: return f(DecoderTag<WindowDecoder<Q8_0>>());
    case kQ6K: return f(DecoderTag<WindowDecoder<Q6K>>());
    case kIq2Xxs: return f(DecoderTag<WindowDecoder<Iq2Xxs>>());
    case kIq2Xs: return f(DecoderTag<WindowDecoder<Iq2Xs>>());
    case kIq2S: return f(DecoderTag<WindowDecoder<Iq2S>>());
    case kIq3Xxs: return f(DecoderTag<WindowDecoder<Iq3Xxs>>());
    case kIq3S: return f(DecoderTag<WindowDecoder<Iq3S>>());
    case kIq4Nl: return f(DecoderTag<WindowDecoder<Iq4Nl>>());
    case kMxfp4: return f(DecoderTag<WindowDecoder<Mxfp4>>());
    case kIq4Xs: return f(DecoderTag<WindowDecoder<Iq4Xs>>());
    case kQ2K: return f(DecoderTag<WindowDecoder<Q2K>>());
    case kIq1S: return f(DecoderTag<WindowDecoder<Iq1S>>());
    case kIq1M: return f(DecoderTag<WindowDecoder<Iq1M>>());
    case kQ2_0: return f(DecoderTag<WindowDecoder<Q2_0>>());
    default: return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
}

/* Launches the grouped kernel at column tile BN. The tables of the larger types push a 128-wide
 * tile past the default 48 KiB of dynamic shared memory, so the limit is raised once per
 * instantiation. */
template <class D, int BN>
int launch_grouped_tile(const inference_cuda_gemm_dq_mmid_args *args,
                        const gguf::Tab<D::kTabWords> &tab, const GroupedArgs &grouped,
                        void *stream) {
    const long long tiles = ((long long)args->total_cols + BN - 1) / BN + args->n_experts;
    if (tiles > 65535) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    const size_t smem = (size_t)tile_region_bytes(BN) + (size_t)stage_bytes_of<D> +
                        4 * (size_t)D::kTabWords;
    static bool raised = false;
    if (!raised && smem > 48 * 1024) {
        const cudaError_t e = cudaFuncSetAttribute(gemm_dq_kernel<D, true, BN>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   (int)smem);
        if (e != cudaSuccess) {
            return (int)e;
        }
        raised = true;
    }
    const dim3 grid((unsigned)((args->rows + kBM - 1) / kBM), (unsigned)tiles);
    gemm_dq_kernel<D, true, BN><<<grid, kThreads, smem, (cudaStream_t)stream>>>(
        (const unsigned char *)args->w, (const __half *)args->x, args->y, args->k, args->rows, 0,
        args->k / D::kQK, args->x_row_stride, args->y_row_stride, 1, tab, grouped);
    return 0;
}

/* The grouped launch of decoder D: one block per (row tile, tile of the grouped columns). The
 * tile count is bounded by ceil(total_cols / BN) + n_experts (every expert adds at most one
 * partial tile); blocks past the real count return at once. The column tile is the caller's
 * (64 or 128) or, left at 0, chosen from the expected columns of an expert: 128 once an expert
 * holds at least 96 on average, so a wide tile is mostly full. */
template <class D>
int launch_grouped(const inference_cuda_gemm_dq_mmid_args *args, const void *table,
                   size_t table_bytes, void *stream, int *out_stage) {
    const int k = args->k;
    const int rows = args->rows;
    if (k <= 0 || k % D::kQK != 0 || k % 64 != 0 || rows < 1 || args->n_experts < 1 ||
        args->total_cols < 1 || args->x_div < 1 || args->x_row_stride < k ||
        args->y_row_stride < rows || args->x_row_stride % 4 != 0 ||
        (args->col_tile != 0 && args->col_tile != 64 && args->col_tile != 128)) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    if ((long long)args->total_cols * args->y_row_stride > INT_MAX ||
        (long long)args->total_cols * args->x_row_stride > INT_MAX) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    if (table_bytes != 4 * (size_t)D::kHostTabWords || (table_bytes != 0 && table == NULL)) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    gguf::Tab<D::kTabWords> tab;
    memset(&tab, 0, sizeof(tab));
    if (table_bytes != 0) {
        memcpy(&tab, table, table_bytes);
    }
    GroupedArgs grouped;
    grouped.ids_dst = args->ids_dst;
    grouped.bounds = args->expert_bounds;
    grouped.expert_stride = (size_t)args->expert_stride;
    grouped.n_experts = args->n_experts;
    grouped.x_div = args->x_div;
    int col_tile = args->col_tile;
    if (col_tile == 0) {
        col_tile = args->total_cols >= 96 * args->n_experts ? 128 : 64;
    }
    const int status = col_tile == 128 ? launch_grouped_tile<D, 128>(args, tab, grouped, stream)
                                       : launch_grouped_tile<D, 64>(args, tab, grouped, stream);
    if (status != 0) {
        return status;
    }
    Failure failure;
    const cudaError_t err = cudaGetLastError();
    gguf::note_argument_failure(err, sizeof(tab));
    failure.record(err, INFERENCE_CUDA_STAGE_LAUNCH);
    report_stage(out_stage, failure.stage);
    return (int)failure.err;
}

}  // namespace

extern "C" int inference_cuda_gemm_dq_q5k_launch(const inference_cuda_gemm_dq_args *args,
                                                 void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->w == NULL || args->x == NULL ||
            args->y == NULL || !aligned(args->w, 16) || !aligned(args->x, 2) ||
            !aligned(args->y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return launch<gemm_dq::Q5kDecoder>(args, stream, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_gemm_dq_q4k_launch(const inference_cuda_gemm_dq_args *args,
                                                 void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->w == NULL || args->x == NULL ||
            args->y == NULL || !aligned(args->w, 16) || !aligned(args->x, 2) ||
            !aligned(args->y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return launch<gemm_dq::Q4kDecoder>(args, stream, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_gemm_dq_q6k_launch(const inference_cuda_gemm_dq_args *args,
                                                 void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->w == NULL || args->x == NULL ||
            args->y == NULL || !aligned(args->w, 2) || !aligned(args->x, 2) ||
            !aligned(args->y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return launch<gemm_dq::Q6kDecoder>(args, stream, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_gemm_dq_q3k_launch(const inference_cuda_gemm_dq_args *args,
                                                 void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->w == NULL || args->x == NULL ||
            args->y == NULL || !aligned(args->w, 2) || !aligned(args->x, 2) ||
            !aligned(args->y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return launch<gemm_dq::Q3kDecoder>(args, stream, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_gemm_dq_q40_launch(const inference_cuda_gemm_dq_args *args,
                                                 void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->w == NULL || args->x == NULL ||
            args->y == NULL || !aligned(args->w, 2) || !aligned(args->x, 2) ||
            !aligned(args->y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return launch<gemm_dq::Q40Decoder>(args, stream, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}


/* The decoders of the decode matvec (resident/gguf_decode.cuh) behind the same GEMM, for every
 * codebook type, Q2_K and IQ4_XS. The host passes the lookup table of the type as the exact
 * words of weights/gguf_tables.rs (none for Q2_0 and Q2_K); they ride the launch by value. */
extern "C" int inference_cuda_gemm_dq_codebook_launch(const inference_cuda_gemm_dq_args *args,
                                                      int type, const void *table,
                                                      size_t table_bytes, void *stream,
                                                      int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        const size_t w_align = 2;
        if (args == NULL || stream == NULL || args->w == NULL || args->x == NULL ||
            args->y == NULL || !aligned(args->w, w_align) || !aligned(args->x, 2) ||
            !aligned(args->y, 4) || type == gguf::kQ4_0 || type == gguf::kQ3K ||
            type == gguf::kQ4K || type == gguf::kQ5K) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return with_decoder(type, [&](auto tag) {
            using D = typename decltype(tag)::Type;
            if (table_bytes != 4 * (size_t)D::kHostTabWords) {
                return (int)INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            return launch<D>(args, stream, out_stage, table, table_bytes);
        });
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

/* The grouped (per-expert) launch of the same GEMM for every type the dequantizing GEMM
 * serves. w holds n_experts stacked weights expert_stride bytes apart (each rows x k of the
 * type), x f32 token rows, y f32 slot rows. */
extern "C" int inference_cuda_gemm_dq_mmid_launch(const inference_cuda_gemm_dq_mmid_args *args,
                                                  int type, const void *table,
                                                  size_t table_bytes, void *stream,
                                                  int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        /* Q4_K and Q5_K stage 16-byte words of their blocks; every other type stages 2-byte words. */
        const size_t w_align = (type == gguf::kQ5K || type == gguf::kQ4K) ? 16 : 2;
        if (args == NULL || stream == NULL || args->w == NULL || args->x == NULL ||
            args->y == NULL || args->ids_dst == NULL || args->expert_bounds == NULL ||
            !aligned(args->w, w_align) || !aligned(args->x, 16) || !aligned(args->y, 4) ||
            !aligned(args->ids_dst, 4) || !aligned(args->expert_bounds, 4) ||
            args->expert_stride % w_align != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return with_decoder(type, [&](auto tag) {
            using D = typename decltype(tag)::Type;
            return launch_grouped<D>(args, table, table_bytes, stream, out_stage);
        });
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
