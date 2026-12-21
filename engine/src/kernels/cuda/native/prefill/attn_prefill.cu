/* The kernels and the launch entry of attn_prefill, the flash-style chunked-prefill
 * attention. The split rule, the visible/cache_row span rules and the combine pattern restate
 * the resident attn_decode of this tree; the kernels run the online-softmax recurrence over
 * query tiles of 8 tokens x 8 GQA heads = 64 rows and key tiles of 32; the sm_80+ part
 * kernel's head_dim split with a fixed-order exchange, cp.async with an XOR swizzle, Q in
 * registers and ldmatrix follow written descriptions of Strata's micro-architecture and
 * llama.cpp's MMA kernel (nothing read or copied). The device checks p0/m again and ORs mask 8
 * of the prefill status word. Contract: prefill/attn_prefill.h. */
#include "prefill/attn_prefill.h"

#include <cuda_fp16.h>

#include <math.h>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "mma_f16.cuh"
#include "prefill/attn_prefill_plan.h"

namespace {

constexpr int kHeadDim = 256;   // legacy geometry; launch templates select the head size
constexpr int kGroup = 8;       // head lanes packed into an MMA tile
constexpr int kTile = 32;       // keys per tile (the granule of a key range)
constexpr int kQTile = 8;       // tokens per query tile: the compiled tile
constexpr int kRows = kQTile * kGroup;  // 64 rows per query tile
constexpr int kMaxGridY = 65535;
constexpr int kMaxRows = (1 << 30) - 1;
constexpr int kMaxSplits = 128;
constexpr int kMaxMinKeys = 1 << 20;
/* D256 dsplit shared memory: 96 KB = 98,304 B, above the 48 KB default.
 * The single-buffer SIMT arm uses contiguous Q, K and V tiles and needs 64 KB.
 * The launch picks an arm from the model geometry and actual device opt-in limit. */
constexpr int kSmemBytes = kRows * kHeadDim * 2 + 2 * (2 * kTile * kHeadDim * 2);
/* The head_dim-quarter kernel: 16 warps, two cp.async stages of K and V (16 KB planes of 32
 * keys x 512 B) and a 2 KB exchange slot per warp, the same 98,304 B request. */
constexpr int kThreadsD = 512;
constexpr int kPlaneBytes = kTile * kHeadDim * 2;
constexpr int kStageBytes = 2 * kPlaneBytes;
static_assert(2 * kStageBytes + (kThreadsD / 32) * 2048 == kSmemBytes, "dsplit shared memory");

struct Args {
    const float *q;
    const float *proj;  // NULL (no gate) or [m][ld]
    const float *sinks; // NULL or raw per-query-head logits
    const __half *k_cache;
    const __half *v_cache;
    const unsigned int *block_table;  // NULL (contiguous) or device u32[max_blocks]
    float *part;
    float *out;
    int *status;
    int ld, p0, m, n_head, n_kv_head, head_dim, cache_rows, max_splits, min_keys, window, ring;
    int max_blocks, block_tokens;
    float scale;
    int mode, key_origin, key_rows, part_index; // 0 full, 1 segment part, 2 all-slot combine, 3 slot merge
};

/* Key range plan from the number of keys alone: attn_decode's split_plan verbatim
 * (attn_decode.cu:66-72). n_split splits of `chunk` keys (a multiple of the tile) cover
 * n_keys; only n_active splits hold keys. Every block and the combine recompute it from the
 * launch arguments, so no device word carries it. */
__device__ inline void split_plan(int n_keys, int max_splits, int min_keys, int &chunk,
                                  int &n_active) {
    const int want = (n_keys + min_keys - 1) / min_keys;
    const int n_split = min(max(want, 1), max_splits);
    chunk = (((n_keys + n_split - 1) / n_split) + kTile - 1) / kTile * kTile;
    n_active = (n_keys + chunk - 1) / chunk;
}

/* The split plan of a call at head_dim kHeadDim over `count` visible keys. The head_dim 512 path
 * splits at a fixed absolute stride: split s holds the keys of [(s0 + s) * min_keys,
 * (s0 + s + 1) * min_keys), s0 being the stride index of the first visible key (see visible()),
 * whatever the query tile, so the partials a row receives, and the order the combine sums them
 * in, are the same for a row whichever chunk carries it, over the same cache bytes (a split the row
 * cannot see is a neutral partial). The other head dimensions keep the per-tile plan. */
template <int kHeadDim>
__device__ inline void plan_splits(const Args &a, int count, int &chunk, int &n_active) {
    if (kHeadDim == 512) {
        chunk = a.min_keys;
        n_active = min((count + chunk - 1) / chunk, a.max_splits);
    } else {
        split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
    }
}

/* Visible keys of the query tile whose rows sit at positions p_first .. n_keys - 1: the union
 * of the rows' windows (attn_decode.cu:81-84 per row), from the first row's oldest visible
 * position to the last row's own; first is the position of visible key 0. sees() then cuts
 * each row to its own window. At head_dim 512 first is rounded down to a multiple of the split
 * stride, so the splits and the key tiles inside them sit at the same absolute positions for
 * every tile of every chunking; the keys before the window are masked by sees(). */
template <int kHeadDim>
__device__ inline void visible(const Args &a, int p_first, int n_keys, int &first, int &count) {
    first = a.window > 0 ? max(0, p_first + 1 - a.window) : 0;
    if (kHeadDim == 512 && a.min_keys > 0) first = first / a.min_keys * a.min_keys;
    count = n_keys - first;
}

/* Whether the row at position p sees the key at position pos: causal, and with a window,
 * among the row's last `window` positions. p - window cannot overflow: p >= 0. */
__device__ inline bool sees(const Args &a, int pos, int p) {
    return pos <= p && (a.window == 0 || pos > p - a.window) &&
           (a.mode != 1 || pos < a.key_origin + a.key_rows);
}

/* Cache row of the i-th visible key (attn_decode.cu:87-89). */
__device__ inline int cache_row(const Args &a, int first, int i) {
    if (a.mode == 1) return first + i - a.key_origin;
    return a.ring > 0 ? (first + i) % a.ring : first + i;
}

/* The device re-check of the launch arguments: block-uniform, before the first barrier. ORs mask 8
 * once; the caller's writes (or their absence) are the callers'. */
__device__ inline bool bounds_ok(const Args &a) {
    const long long end = (long long)a.p0 + a.m;
    if (a.block_table != NULL) {
        if (a.max_blocks < 1 || a.block_tokens != 128 || a.cache_rows < a.block_tokens)
            return false;
        const long long paged_limit =
            min((long long)a.max_blocks * a.block_tokens, (long long)kMaxRows);
        if (a.mode == 4) {
            return a.p0 >= 128 && (a.p0 % 128) == 0 && a.m >= 1 &&
                   (long long)a.p0 <= paged_limit;
        }
        return a.p0 >= 0 && a.m >= 1 && end <= paged_limit;
    }
    if (a.p0 < 0 || a.m < 1 || end > (a.mode == 0 && a.ring == 0 ? a.cache_rows : kMaxRows)) return false;
    return a.mode != 1 ||
           (a.key_origin >= 0 && a.key_rows > 0 && a.key_rows <= a.cache_rows &&
            (long long)a.key_origin + a.key_rows <= end &&
            a.part_index >= 0 && a.part_index < a.max_splits);
}

__device__ inline void report_bound_violation(const Args &a) {
    if (a.status && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.x == 0)
        atomicOr(a.status, INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION);
}

/* One block's share of the work: query tile `tile` (rows t0 .. tile_end - 1 of the chunk) of one
 * kv head, the keys k_begin .. k_end - 1 of the tile's visible span (visible key i at position
 * first + i), and its partial cell. */
struct Block {
    int t0, tile_end, n_keys, first, k_begin, k_end, max_p;
    float *stats, *accs;
};

/* Poison only visible scores; a NaN normalizer remains sticky across later healthy tiles. */
__device__ inline float normalizer_weight(bool visible, float score, float weight) {
    return visible && !isfinite(score) ? NAN : weight;
}

/* Partial output buffer pointers for one (tile, kvh, split) cell. Shared by `block_of` and
 * epilogue-only recomputation (keeps partial pointers out of main-loop live registers). */
template <int kHeadDim, int kGroup>
__device__ inline void block_part_ptrs(const Args &a, int s, int kvh, int tile, float *&stats,
                                       float *&accs) {
    const int kRows = kQTile * (kGroup == 0 ? a.n_head / a.n_kv_head : kGroup);
    const size_t n_cells = (size_t)((a.m + kQTile - 1) / kQTile) * a.n_kv_head * a.max_splits;
    const int slot = a.mode == 1 ? a.part_index : s;
    const size_t cell = ((size_t)tile * a.n_kv_head + kvh) * a.max_splits + slot;
    stats = a.part + cell * (kRows * 2);
    accs = a.part + n_cells * (kRows * 2) + cell * ((size_t)kRows * kHeadDim);
}

/* Computes the tile's position bounds, partial slice pointers, and the starting cache position
 * `first` and visible range [k_begin, k_end). Returns false if this tile/split covers zero keys
 * of the tile (the block then exits before any barrier). */
template <int kHeadDim, int kGroup>
__device__ inline bool block_of(const Args &a, int s, int kvh, int tile, Block &b) {
    b.t0 = tile * kQTile;
    b.tile_end = min(a.m, b.t0 + kQTile);
    b.n_keys = a.p0 + b.tile_end;  // keys 0..p0 + tile_end - 1 exist for this tile
    b.max_p = b.n_keys - 1;
    block_part_ptrs<kHeadDim, kGroup>(a, s, kvh, tile, b.stats, b.accs);
    if (a.mode == 1) {
        b.first = a.key_origin;
        b.k_begin = 0;
        b.k_end = max(0, min(b.n_keys, a.key_origin + a.key_rows) - b.first);
        // Even an empty tile runs the existing zero-key recurrence and writes neutral partials.
        return true;
    }
    if (a.mode == 4) {
        b.n_keys = a.p0;
        b.max_p = a.p0 - 1;
        b.first = 0;
        int chunk, n_active;
        plan_splits<kHeadDim>(a, a.p0, chunk, n_active);
        if (s >= n_active) return false;
        b.k_begin = s * chunk;
        b.k_end = min(a.p0, b.k_begin + chunk);
        return true;
    }
    int count;
    visible<kHeadDim>(a, a.p0 + b.t0, b.n_keys, b.first, count);
    int chunk, n_active;
    plan_splits<kHeadDim>(a, count, chunk, n_active);
    if (s >= n_active) return false;
    b.k_begin = s * chunk;
    b.k_end = min(count, b.k_begin + chunk);
    return true;
}

#if __CUDA_ARCH__ >= 750
using inference::mma::bar_row_group;
using inference::mma::cp_async16;
using inference::mma::cp_async_commit;
using inference::mma::cp_async_wait_all;
using inference::mma::ldsm_x4;
using inference::mma::ldsm_x4_trans;
using inference::mma::mma_16816;
using inference::mma::smem_addr;
#endif
/* The Q tile in shared memory, rounded to fp16 once (128 threads): rows past the chunk's end
 * (m not a multiple of 8) hold zeros; their partials are written but never read. */
template <int kHeadDim, int kGroup>
__device__ inline void load_q_tile(const Args &a, const Block &b, int kvh, int hg, __half *sq) {
    for (int i = threadIdx.x; i < kRows * kHeadDim; i += 128) {
        const int r = i / kHeadDim, d = i % kHeadDim;
        const int t = b.t0 + (r >> 3), g = r & 7;
        const int qg = hg * 8 + g;
        sq[i] = t < b.tile_end && qg < kGroup
                    ? __float2half(a.q[((size_t)t * a.n_head + kvh * kGroup + qg) * kHeadDim + d])
                    : __half(0);
    }
}

/* Loads the key tile at visible index base into sk/sv (128 threads). Keys beyond the range
 * hold zeros, so a masked or out-of-range key contributes exactly nothing (0 * V = 0) and a
 * NaN cell no row may read never enters the tile. */
template <int kHeadDim>
__device__ inline void load_kv_tile(const Args &a, const Block &b, int kvh, int base, __half *sk,
                                    __half *sv) {
    const int nvalid = min(kTile, b.k_end - base);
    for (int i = threadIdx.x; i < kTile * kHeadDim; i += 128) {
        const int j = i / kHeadDim, d = i % kHeadDim;
        __half k = __half(0), v = __half(0);
        if (j < nvalid) {
            const size_t at = ((size_t)cache_row(a, b.first, base + j) * a.n_kv_head + kvh) * kHeadDim + d;
            k = a.k_cache[at];
            v = a.v_cache[at];
        }
        sk[i] = k;
        sv[i] = v;
    }
}


/* The fp32 SIMT kernel, the same block and partial cell as
 * attn_prefill_part_dsplit_k: 128 threads, two per row (each owning one half of the row's 256
 * dims), the same loaders, masking and part layout; the score halves join with one shuffle, so both
 * halves of a row see the same statistics in the same order. Compiled for all architectures so
 * an sm_80+ device whose actual opt-in limit cannot fit dsplit can also choose this arm. It is
 * compile-only on sm_72; RTX 2080 Ti runs are recorded in the change's
 * measurements. */
template <int kHeadDim, int kGroup>
__global__ void __launch_bounds__(128) attn_prefill_part_simt_k(Args a) {
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        return;  // no partial
    }
    extern __shared__ __half smem[];
    __half *sq = smem;  // Q rows followed by one K tile and one V tile, with no unused stage.
    __half *sk = smem + kRows * kHeadDim, *sv = sk + kTile * kHeadDim;
    constexpr int kSub = kGroup > 8 ? kGroup / 8 : 1;
    constexpr int kTileHeads = kGroup > 8 ? 8 : kGroup;
    const int s = blockIdx.x, sub_y = blockIdx.y, tile = blockIdx.z;
    const int kvh = kSub == 1 ? sub_y : sub_y / kSub;
    const int hg = kSub == 1 ? 0 : sub_y % kSub;
    Block b;
    if (!block_of<kHeadDim, kGroup>(a, s, kvh, tile, b)) return;
    load_q_tile<kHeadDim, kGroup>(a, b, kvh, hg, sq);
    const int row = threadIdx.x >> 1, half = threadIdx.x & 1;
    const int p_row = a.p0 + b.t0 + (row >> 3);
    float o_acc[kHeadDim / 2];
#pragma unroll
    for (int e = 0; e < kHeadDim / 2; ++e) o_acc[e] = 0.f;
    float m_run = -INFINITY, l_run = 0.f;
    for (int base = b.k_begin; base < b.k_end && b.first + base <= b.max_p; base += kTile) {
        load_kv_tile<kHeadDim>(a, b, kvh, base, sk, sv);
        __syncthreads();
        const __half *K = sk, *V = sv;
        const int nvalid = min(kTile, b.k_end - base);
        for (int j = 0; j < nvalid; ++j) {
            const bool vis = sees(a, b.first + base + j, p_row);
            float dot = 0.f;
#pragma unroll 8
            for (int e = 0; e < kHeadDim / 2; ++e)
                dot = fmaf(__half2float(sq[row * kHeadDim + half * (kHeadDim / 2) + e]),
                           __half2float(K[j * kHeadDim + half * (kHeadDim / 2) + e]), dot);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            const float s = vis ? dot * a.scale : -INFINITY;
            const float m_new = fmaxf(m_run, s);
            const float m_ref = m_new == -INFINITY ? 0.f : m_new;  // the MMA arm's no-key-yet rule
            const float p = expf(s - m_ref);
            const float corr = expf(m_run - m_ref);
            l_run = l_run * corr + normalizer_weight(vis, s, p);
            m_run = m_new;
            const float ph = __half2float(__float2half(p));
#pragma unroll 8
            for (int e = 0; e < kHeadDim / 2; ++e)
                o_acc[e] = fmaf(ph, __half2float(V[j * kHeadDim + half * (kHeadDim / 2) + e]),
                                o_acc[e] * corr);
        }
        __syncthreads();
    }
    if ((row & 7) >= kTileHeads) return;
    const int out_row = (row >> 3) * kGroup + hg * 8 + (row & 7);
    if (half == 0) {
        b.stats[out_row * 2] = m_run;
        b.stats[out_row * 2 + 1] = l_run;
    }
#pragma unroll 8
    for (int e = 0; e < kHeadDim / 2; ++e)
        b.accs[(size_t)out_row * kHeadDim + half * (kHeadDim / 2) + e] = o_acc[e];
}

#if __CUDA_ARCH__ >= 750
constexpr float kLog2e = 1.4426950408889634f;

__device__ inline float exp_score_delta(float delta) {
    return exp2f(__fmul_rn(delta, kLog2e));
}

/* The primitives of the head_dim-quarter kernel (sm_80+ only, so no device pass sees one
 * unreferenced). Stage planes are [32 keys][512 B]; the 16-byte chunk j of key k sits at
 * byte k * 512 + ((j ^ (k & 7)) << 4): the XOR stays inside a warp's 8-chunk quarter, and
 * the 8 row addresses of every 8x8 ldmatrix hit 8 distinct chunks of one 128-byte span. */
template <int kHeadDim>
__device__ inline unsigned swz(int key, int chunk) {
    return key * (2 * kHeadDim) + ((chunk ^ (key & 7)) << 4);
}

/* Issues the K and V of the key tile at visible index base into the stage at byte `stage`
 * (512 threads; thread i copies keys (i >> 5) + {0, 16}, chunk i & 31). A key at or past
 * k_end copies src-size 0 (zeros, no global read) from the tile's first key row, a valid
 * row, so a cell no row may read never enters the tile. */
template <int kHeadDim>
__device__ inline void issue_kv_tile(const Args &a, const Block &b, int kvh, int base,
                                     unsigned stage) {
    constexpr int kPlaneBytes = kTile * kHeadDim * 2;
#pragma unroll
    for (int i = threadIdx.x; i < kTile * (kHeadDim / 8); i += kThreadsD) {
        const int key = i / (kHeadDim / 8), chunk = i % (kHeadDim / 8);
        const bool valid = base + key < b.k_end;
        const size_t row = (size_t)cache_row(a, b.first, base + (valid ? key : 0));
        const size_t at = (row * a.n_kv_head + kvh) * kHeadDim + chunk * 8;
        const unsigned dst = stage + swz<kHeadDim>(key, chunk);
        cp_async16(dst, a.k_cache + at, valid ? 16 : 0);
        cp_async16(dst + kPlaneBytes, a.v_cache + at, valid ? 16 : 0);
    }
    cp_async_commit();
}

/* The lane's Q̂ A-fragments for rows r0 = 16 rg + g (token t0 + 2 rg) and r1 = r0 + 8 (the next
 * token), head G kvh + g, dims (D/4) dq + 16 ks + {c, c+1, c+8, c+9}: rounded to fp16 once (q̂); a
 * token at or past tile_end loads zeros and reads no q. */
template <int kHeadDim, int kGroup>
__device__ inline void load_q_frags(const Args &a, const Block &b, int kvh, int rg, int dq,
                                    unsigned (&qf)[4][4], int hg = 0) {
    const int lane = threadIdx.x & 31, g = lane >> 2, c = (lane & 3) * 2;
    const int qg = hg * 8 + g;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = b.t0 + 2 * rg + i;
#pragma unroll
        for (int ks = 0; ks < kHeadDim / 64; ++ks)
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                float2 v = make_float2(0.f, 0.f);
                if (t < b.tile_end && qg < kGroup) {
                    const float *q = a.q + ((size_t)t * a.n_head + kvh * kGroup + qg) * kHeadDim +
                                     (kHeadDim / 4) * dq + c;
                    v = *reinterpret_cast<const float2 *>(q + 16 * ks + 8 * hi);
                }
                const __half2 h = __floats2half2_rn(v.x, v.y);
                qf[ks][i + 2 * hi] = *reinterpret_cast<const unsigned *>(&h);
            }
    }
}
#endif

/* One block of the head_dim-quarter kernel (sm_80+): one query tile of 64 rows, one kv head and one
 * split's keys, with the same partial cell as the other part kernels, over 16 warps. Warp w holds
 * row group rg = w >> 2 (rows 16 rg .. +15) and head_dim quarter dq = w & 3 (D/4 dimensions each):
 * Q̂ in registers, its quarter of S = Q̂·K^T, and O for its rows and dims. The four quarter
 * partials of S are summed through shared memory in one fixed order, so the four warps of a row
 * group hold identical statistics and P̂. K and V arrive by cp.async into two swizzled stages (one
 * block barrier per tile) and reach the MMAs by ldmatrix. Grid (q_tiles, n_kv_head, max_splits),
 * the heaviest causal tiles first; an sm_72 build traps here. */
template <int kHeadDim, int kGroup, bool SingleStage = false>
__global__ void __launch_bounds__(kThreadsD, 1) attn_prefill_part_dsplit_k(Args a) {
#if __CUDA_ARCH__ >= 750
#if __CUDA_ARCH__ < 800
    if constexpr (!SingleStage) {
        __trap();
        return;
    }
#endif
    constexpr int kPlaneBytes = kTile * kHeadDim * 2;
    constexpr int kStageBytes = 2 * kPlaneBytes;
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        return;  // no partial
    }
    extern __shared__ __align__(16) unsigned char dsmem[];
    constexpr int kSub = kGroup > 8 ? kGroup / 8 : 1;
    const int q_tiles = (a.m + kQTile - 1) / kQTile;
    const int tile = q_tiles - 1 - (int)blockIdx.x, sub_y = blockIdx.y, s = blockIdx.z;
    const int kvh = kSub == 1 ? sub_y : sub_y / kSub;
    const int hg = kSub == 1 ? 0 : sub_y % kSub;
    Block b;
    if (!block_of<kHeadDim, kGroup>(a, s, kvh, tile, b)) return;
    const unsigned stages = smem_addr(dsmem);
    float4 *const xch = reinterpret_cast<float4 *>(dsmem + (SingleStage ? 1 : 2) * kStageBytes);
    if constexpr (!SingleStage) {
        if (b.k_begin < b.k_end) issue_kv_tile<kHeadDim>(a, b, kvh, b.k_begin, stages);
    }

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rg = warp >> 2, dq = warp & 3;
    const int g = lane >> 2, c = (lane & 3) * 2;
    unsigned qf[4][4];
    load_q_frags<kHeadDim, kGroup>(a, b, kvh, rg, dq, qf, hg);
    const int p_row0 = a.p0 + b.t0 + 2 * rg, p_row1 = p_row0 + 1;  // rows r0, r1
    /* Raw sinks and real-key maxima share natural units; convert only normalized deltas.
     * Keep score products explicitly rounded in both mask paths. */
    const float score_scale = a.scale;
    /* ldmatrix lane roles: matrix mi = lane >> 3, row rr = lane & 7. K: key 16 np + 8 (mi >> 1)
     * + rr, chunk 8 dq + 2 ks + (mi & 1). V: key 16 ks + 8 (mi & 1) + rr, chunk 8 dq + 2 jp +
     * (mi >> 1). */
    const int mi = lane >> 3, rr = lane & 7;
    const int k_key = 8 * (mi >> 1) + rr, k_chunk = (kHeadDim / 32) * dq + (mi & 1);
    const int v_key = 8 * (mi & 1) + rr, v_chunk = (kHeadDim / 32) * dq + (mi >> 1);

    float o[kHeadDim / 32][4];
#pragma unroll
    for (int j = 0; j < kHeadDim / 32; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[j][e] = 0.f;
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};

    int n = 0;
    for (int base = b.k_begin; base < b.k_end && b.first + base <= b.max_p; base += kTile, ++n) {
        if constexpr (SingleStage) {
            __syncthreads();  // every row group finished reading the previous K/V tile
            issue_kv_tile<kHeadDim>(a, b, kvh, base, stages);
            __syncthreads();  // synchronous Turing copies are visible to every warp
        } else {
            cp_async_wait_all();
            __syncthreads();
            const int next = base + kTile;
            if (next < b.k_end && b.first + next <= b.max_p)
                issue_kv_tile<kHeadDim>(a, b, kvh, next, stages + ((n + 1) & 1) * kStageBytes);
        }
        const unsigned kst = stages + (SingleStage ? 0 : (n & 1) * kStageBytes);
        const unsigned vst = kst + kPlaneBytes;

        /* This quarter's S: 4 k16 steps x 4 n8 key blocks. */
        float sq[4][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb)
#pragma unroll
            for (int e = 0; e < 4; ++e) sq[nb][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < kHeadDim / 64; ++ks)
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned kb[4];
                ldsm_x4(kst + swz<kHeadDim>(16 * np + k_key, k_chunk + 2 * ks), kb);
                mma_16816(sq[2 * np], qf[ks], kb[0], kb[1]);
                mma_16816(sq[2 * np + 1], qf[ks], kb[2], kb[3]);
            }

        /* The exchange, one softmax per row group (design 3.10). Warp dq owns key block dq
         * (keys 8 dq .. +7) of its row group: it stores only the three blocks its siblings own
         * (X[w][nb != dq]) and keeps its own in registers. The row group's other regions sit
         * in own-block slots, which hold no S: the row maxima in X[4 rg][0], the row-sum
         * partials in X[4 rg + 1][1], and P̂ in X[4 rg + 2] bytes 0..1,279 (16 rows of 80 B).
         * P̂ covers X[4 rg + 2][0..1] and the first 256 B of X[4 rg + 2][2], the dq = 2 warp's
         * own-block slot: safe, because that slot holds no S and every S read is over before
         * X2, so after X2 only xmax and xsum must stay clear of P̂. */
        float4 own = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            const float4 v = make_float4(sq[nb][0], sq[nb][1], sq[nb][2], sq[nb][3]);
            if (nb == dq)
                own = v;
            else
                xch[(warp * 4 + nb) * 32 + lane] = v;
        }
        float *const xmax = reinterpret_cast<float *>(xch + (16 * rg) * 32);          // X[4rg][0]
        float *const xsum = reinterpret_cast<float *>(xch + (16 * rg + 5) * 32);      // X[4rg+1][1]
        unsigned char *const xp = reinterpret_cast<unsigned char *>(xch + (16 * rg + 8) * 32);
        bar_row_group(rg);  // X1: the S partials are in place
        /* The own block summed over the four quarters in quarter order ((S0 + S1) + S2) + S3:
         * the same values and order as the per-warp sum, so p and P̂ are bit-identical to it. */
        float4 sum4 = dq == 0 ? own : xch[((4 * rg) * 4 + dq) * 32 + lane];
#pragma unroll
        for (int q = 1; q < 4; ++q) {
            const float4 v = q == dq ? own : xch[((4 * rg + q) * 4 + dq) * 32 + lane];
            sum4.x += v.x;
            sum4.y += v.y;
            sum4.z += v.z;
            sum4.w += v.w;
        }
        /* Scale and mask in natural units; the fully visible tile skips the mask. */
        const bool full = b.first + base + kTile - 1 <= a.p0 + b.t0 &&
                          (a.window == 0 || b.first + base > b.max_p - a.window) &&
                          (a.mode != 1 || base + kTile <= b.k_end);
        const int pos = b.first + base + dq * 8 + c;
        const bool visible[4] = {full || sees(a, pos, p_row0), full || sees(a, pos + 1, p_row0),
                                 full || sees(a, pos, p_row1), full || sees(a, pos + 1, p_row1)};
        float s2[4];
        if (full) {
            s2[0] = __fmul_rn(sum4.x, score_scale);
            s2[1] = __fmul_rn(sum4.y, score_scale);
            s2[2] = __fmul_rn(sum4.z, score_scale);
            s2[3] = __fmul_rn(sum4.w, score_scale);
        } else {
            s2[0] = visible[0] ? __fmul_rn(sum4.x, score_scale) : -INFINITY;
            s2[1] = visible[1] ? __fmul_rn(sum4.y, score_scale) : -INFINITY;
            s2[2] = visible[2] ? __fmul_rn(sum4.z, score_scale) : -INFINITY;
            s2[3] = visible[3] ? __fmul_rn(sum4.w, score_scale) : -INFINITY;
        }
        float bm[2] = {fmaxf(s2[0], s2[1]), fmaxf(s2[2], s2[3])};
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            bm[0] = fmaxf(bm[0], __shfl_xor_sync(0xffffffffu, bm[0], o2));
            bm[1] = fmaxf(bm[1], __shfl_xor_sync(0xffffffffu, bm[1], o2));
        }
        if (c == 0) {
            xmax[g * 4 + dq] = bm[0];
            xmax[(g + 8) * 4 + dq] = bm[1];
        }
        bar_row_group(rg);  // X2: the block maxima are in place
        const float4 mq0 = *reinterpret_cast<const float4 *>(xmax + g * 4);
        const float4 mq1 = *reinterpret_cast<const float4 *>(xmax + (g + 8) * 4);
        const float mx[2] = {fmaxf(fmaxf(mq0.x, mq0.y), fmaxf(mq0.z, mq0.w)),
                             fmaxf(fmaxf(mq1.x, mq1.y), fmaxf(mq1.z, mq1.w))};
        const float m_new[2] = {fmaxf(m_run[0], mx[0]), fmaxf(m_run[1], mx[1])};
        /* The no-key-yet rule: exponentiate against 0 while the max is still -inf, so p = 0 and
         * corr = 0 instead of NaN (exp2f(-inf) = 0). */
        const float m_ref[2] = {m_new[0] == -INFINITY ? 0.f : m_new[0],
                                m_new[1] == -INFINITY ? 0.f : m_new[1]};
        const float p[4] = {exp_score_delta(s2[0] - m_ref[0]), exp_score_delta(s2[1] - m_ref[0]),
                            exp_score_delta(s2[2] - m_ref[1]), exp_score_delta(s2[3] - m_ref[1])};
        float ps[2] = {normalizer_weight(visible[0], s2[0], p[0]) + normalizer_weight(visible[1], s2[1], p[1]),
                       normalizer_weight(visible[2], s2[2], p[2]) + normalizer_weight(visible[3], s2[3], p[3])};
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            ps[0] += __shfl_xor_sync(0xffffffffu, ps[0], o2);
            ps[1] += __shfl_xor_sync(0xffffffffu, ps[1], o2);
        }
        if (c == 0) {
            xsum[g * 4 + dq] = ps[0];
            xsum[(g + 8) * 4 + dq] = ps[1];
        }
        *reinterpret_cast<__half2 *>(xp + g * 80 + 16 * dq + 2 * c) = __floats2half2_rn(p[0], p[1]);
        *reinterpret_cast<__half2 *>(xp + (g + 8) * 80 + 16 * dq + 2 * c) =
            __floats2half2_rn(p[2], p[3]);
        const float corr[2] = {exp_score_delta(m_run[0] - m_ref[0]), exp_score_delta(m_run[1] - m_ref[1])};
        bar_row_group(rg);  // X3: the sum partials and P̂ are in place
        const float4 sq0 = *reinterpret_cast<const float4 *>(xsum + g * 4);
        const float4 sq1 = *reinterpret_cast<const float4 *>(xsum + (g + 8) * 4);
        l_run[0] = l_run[0] * corr[0] + (((sq0.x + sq0.y) + sq0.z) + sq0.w);
        l_run[1] = l_run[1] * corr[1] + (((sq1.x + sq1.y) + sq1.z) + sq1.w);
        m_run[0] = m_new[0];
        m_run[1] = m_new[1];

        /* O = O * corr + P̂·V̂ over this quarter's 64 dims: P̂ (16 rows x 32 keys) by ldmatrix
         * as A-fragments (matrix mi: rows 8 (mi & 1) .., keys 16 ks + 8 (mi >> 1) ..), V by
         * ldmatrix.trans, two n8 blocks per load. */
#pragma unroll
        for (int j = 0; j < kHeadDim / 32; ++j) {
            o[j][0] *= corr[0];
            o[j][1] *= corr[0];
            o[j][2] *= corr[1];
            o[j][3] *= corr[1];
        }
        const unsigned p_lane = smem_addr(xp) + (rr + 8 * (mi & 1)) * 80 + 16 * (mi >> 1);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned pa[4];
            ldsm_x4(p_lane + 32 * ks, pa);
#pragma unroll
            for (int jp = 0; jp < kHeadDim / 64; ++jp) {
                unsigned vb[4];
                ldsm_x4_trans(vst + swz<kHeadDim>(16 * ks + v_key, v_chunk + 2 * jp), vb);
                mma_16816(o[2 * jp], pa, vb[0], vb[1]);
                mma_16816(o[2 * jp + 1], pa, vb[2], vb[3]);
            }
        }
    }
    // shortcut: GQA1 pads eight head lanes; retile when a measured GQA1 workload needs it.
    if (hg * 8 + g >= kGroup) return;
    const int r0 = 2 * rg * kGroup + hg * 8 + g, r1 = r0 + kGroup;
    /* Maxima already share the raw sink's natural units; no lossy log2 round-trip. */
    if (dq == 0 && (lane & 3) == 0) {
        b.stats[r0 * 2] = m_run[0];
        b.stats[r0 * 2 + 1] = l_run[0];
        b.stats[r1 * 2] = m_run[1];
        b.stats[r1 * 2 + 1] = l_run[1];
    }
#pragma unroll
    for (int j = 0; j < kHeadDim / 32; ++j) {
        const int dim = (kHeadDim / 4) * dq + 8 * j + c;
        *reinterpret_cast<float2 *>(b.accs + (size_t)r0 * kHeadDim + dim) = make_float2(o[j][0], o[j][1]);
        *reinterpret_cast<float2 *>(b.accs + (size_t)r1 * kHeadDim + dim) = make_float2(o[j][2], o[j][3]);
    }
#else
    __trap();
#endif
}

/* Lane max over the 32 lanes, fixed order (the attn_decode reduce form). */
__device__ inline float warp_max_a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}


__device__ inline float affine_scalar(const void *ptr, int dtype, size_t offset) {
    const char *p = (const char *)ptr + offset;
    if (dtype == 2) return *(const float *)p;
    if (dtype == 1) return __int_as_float((unsigned int)*(const unsigned short *)p << 16);
    return __half2float(*(const __half *)p);
}

__device__ inline float q8_value(const inference_cuda_attn_kv_view &v, int row, int h, int d) {
    const size_t payload = (size_t)row * v.payload_time_stride_bytes +
                           (size_t)h * v.payload_head_stride_bytes + d;
    const float code = v.q8_signed ? (float)((const signed char *)v.payload)[payload]
                                   : (float)((const unsigned char *)v.payload)[payload];
    const size_t group = d / v.group_size;
    const float scale = affine_scalar(v.scales, v.scale_dtype,
        (size_t)row * v.scale_time_stride_bytes + (size_t)h * v.scale_head_stride_bytes +
        group * v.scale_group_stride_bytes);
    const float bias = v.bias == NULL ? 0.f : affine_scalar(v.bias, v.bias_dtype,
        (size_t)row * v.bias_time_stride_bytes + (size_t)h * v.bias_head_stride_bytes +
        group * v.bias_group_stride_bytes);
    return fmaf(scale, code, bias);
}

/* The mixed-profile ("q8k") V plane: F16 storage, no scales — the payload at
 * the view's own strides, one __half per (row, head, dim). */
__device__ inline float f16_value(const inference_cuda_attn_kv_view &v, int row, int h, int d) {
    const size_t payload = (size_t)row * v.payload_time_stride_bytes +
                           (size_t)h * v.payload_head_stride_bytes + (size_t)d * 2;
    return __half2float(*((const __half *)((const char *)v.payload + payload)));
}

#include "prefill/attn_prefill_d512.cuh"
#include "prefill/attn_prefill_q8_d256.cuh"
#include "prefill/attn_prefill_d128.cuh"

// A launch covers every query row; decode only visible keys, without an F16 cache copy.
// VIsF16 is the mixed profile ("q8k"): K dequantizes as q8 while V reads f16
// payload at its own strides; the branch folds at compile time.
template <int kHeadDim, bool VIsF16>
__global__ void attn_prefill_part_q8_k(Args a, inference_cuda_attn_kv_pair views) {
    constexpr int kThreads = kHeadDim < 128 ? 128 : kHeadDim;
    __shared__ float dot[kThreads / 32];
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        return;
    }
    const int group = a.n_head / a.n_kv_head;
    const int h = blockIdx.y, kh = h / group, g = h % group, d = threadIdx.x;
    Block b;
    if (!block_of<kHeadDim, 0>(a, blockIdx.x, kh, blockIdx.z, b)) return;
    for (int t = b.t0; t < b.tile_end; ++t) {
        const float q = d < kHeadDim ? a.q[((size_t)t * a.n_head + h) * kHeadDim + d] : 0.f;
        float maximum = -INFINITY, normalizer = 0.f, accumulator = 0.f;
        for (int j = b.k_begin; j < b.k_end; ++j) {
            const int position = b.first + j, last = a.p0 + t;
            if (position > last || (a.window > 0 && position < last - a.window + 1)) continue;
            int row;
            if (a.block_table != NULL) {
                const int lb = position >> 7;
                const unsigned int phys =
                    (lb >= 0 && lb < a.max_blocks) ? a.block_table[lb] : 0u;
                if (phys == 0u || ((unsigned long long)phys + 1ULL) * 128ULL >
                                      (unsigned long long)a.cache_rows) {
                    if (d == 0 && a.status != NULL) {
                        atomicOr(a.status, INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION);
                    }
                    maximum = NAN;
                    normalizer = NAN;
                    accumulator = NAN;
                    break;
                }
                row = (int)((phys << 7) | (unsigned int)(position & 127));
            } else {
                row = a.mode == 1 ? j : (a.ring > 0 ? position % a.ring : position);
            }
            const float product = d < kHeadDim ? q * q8_value(views.k, row, kh, d) : 0.f;
            float partial = product;
            for (int shift = 16; shift > 0; shift >>= 1)
                partial += __shfl_down_sync(0xffffffff, partial, shift);
            if ((d & 31) == 0) dot[d >> 5] = partial;
            __syncthreads();
            float score = 0.f;
#pragma unroll
            for (int w = 0; w < kHeadDim / 32; ++w) score += dot[w];
            score *= a.scale;
            const float next = fmaxf(maximum, score);
            const float alpha = maximum == -INFINITY && next == -INFINITY ? 1.f : expf(maximum - next);
            const float weight = isfinite(score) ? expf(score - next) : __int_as_float(0x7fc00000);
            normalizer = fmaf(normalizer, alpha, weight);
            if (d < kHeadDim)
                accumulator = fmaf(accumulator, alpha,
                    weight * (VIsF16 ? f16_value(views.v, row, kh, d)
                                     : q8_value(views.v, row, kh, d)));
            maximum = next;
            __syncthreads();  // all warps must consume this dot before the next key
        }
        const int rr = (t - b.t0) * group + g;
        if (d == 0) {
            b.stats[rr * 2] = maximum;
            b.stats[rr * 2 + 1] = normalizer;
        }
        if (d < kHeadDim) b.accs[(size_t)rr * kHeadDim + d] = accumulator;
    }
}

/* One block per (query head, token): merges the partials of the token's tile's active splits
 * in split-index order (the attn_combine_k pattern, attn_decode.cu:273-327: exact block max,
 * index-order L and A sums), divides and applies the sigmoid output gate. */
template <int kHeadDim, int kGroup>
__global__ void __launch_bounds__(kHeadDim < 128 ? 128 : kHeadDim) attn_prefill_combine_k(Args a) {
    constexpr int kThreads = kHeadDim < 128 ? 128 : kHeadDim;
    const int group = kGroup == 0 ? a.n_head / a.n_kv_head : kGroup;
    const int kRows = kQTile * group;
    __shared__ float s_w[kMaxSplits], s_l[kMaxSplits], s_red[kThreads / 32];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = h / group, g = h % group;
    float *o = d < kHeadDim ? a.out + ((size_t)t * a.n_head + h) * kHeadDim + d : NULL;
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        if (d < kHeadDim) *o = __int_as_float(0x7fc00000);
        return;
    }
    const int tile = t >> 3;
    const int tile_end = min(a.m, (tile + 1) * kQTile);
    const int n_keys = a.p0 + tile_end;
    int first, count;
    visible<kHeadDim>(a, a.p0 + tile * kQTile, n_keys, first, count);
    int chunk, n_active;
    if (a.mode == 2) n_active = a.max_splits;
    else plan_splits<kHeadDim>(a, count, chunk, n_active);
    const size_t n_cells = (size_t)((a.m + kQTile - 1) / kQTile) * a.n_kv_head * a.max_splits;
    const size_t cell0 = ((size_t)tile * a.n_kv_head + kvh) * a.max_splits;
    const int rr = (t & (kQTile - 1)) * group + g;
    const float *stats = a.part + cell0 * (kRows * 2) + rr * 2;
    const float *accs = a.part + n_cells * (kRows * 2) + (cell0 * kRows + rr) * kHeadDim +
                        (d < kHeadDim ? d : 0);
    const int kStatsStep = kRows * 2;
    const size_t kAccsStep = (size_t)kRows * kHeadDim;
    // Statistics: thread s < n_active reads split s; the block max is exact in any order.
    float ms = -INFINITY;
    if (d < n_active) {
        ms = stats[(size_t)d * kStatsStep];
        s_l[d] = stats[(size_t)d * kStatsStep + 1];
    }
    const float wm = warp_max_a(ms);
    if ((d & 31) == 0) s_red[d >> 5] = wm;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int i = 1; i < kThreads / 32; ++i) M = fmaxf(M, s_red[i]);
    const float sink = a.sinks == NULL ? -INFINITY : a.sinks[h];
    if (a.sinks != NULL) M = fmaxf(M, sink);
    if (d < n_active)
        s_w[d] = ms == -INFINITY && s_l[d] == 0.f ? 0.f : expf(ms - M);
    __syncthreads();
    if (d >= kHeadDim) return;  // D64 still needs 128 threads to load every split statistic.
    float L = 0.f;  // index order
    for (int s = 0; s < n_active; ++s) L = fmaf(s_l[s], s_w[s], L);
    // Sink mass belongs to the merged query head, not each partition or KV head.
    if (a.sinks != NULL && sink != -INFINITY) L += expf(sink - M);
    float A = 0.f;  // index order; the loads do not depend on the weights, so they overlap
#pragma unroll 16
    for (int s = 0; s < n_active; ++s) A = fmaf(accs[(size_t)s * kAccsStep], s_w[s], A);
    const float sig = a.proj == NULL
                          ? 1.f
                          : 1.f / (1.f + expf(-a.proj[(size_t)t * a.ld + (size_t)h * 2 * kHeadDim + kHeadDim + d]));
    // Only a truly neutral empty row is zero; preserve non-finite partial failures.
    *o = (L == 0.f && A == 0.f ? 0.f : A / L) * sig;
}

template <int kHeadDim>
__global__ void __launch_bounds__(kHeadDim < 128 ? 128 : kHeadDim) attn_prefill_merge_k(
    Args a, int dst_slot, int src_slot) {
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        return;
    }
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (h >= a.n_head || t >= a.m) return;

    const int group = a.n_head / a.n_kv_head;
    const int kvh = h / group;
    const int g = h % group;
    const int tile = t >> 3;
    const int kRows = kQTile * group;
    const size_t n_cells = (size_t)((a.m + kQTile - 1) / kQTile) * a.n_kv_head * a.max_splits;
    const size_t cell0 = ((size_t)tile * a.n_kv_head + kvh) * a.max_splits;
    const int rr = (t & (kQTile - 1)) * group + g;
    float *const stats_dst = a.part + (cell0 + (size_t)dst_slot) * (size_t)(kRows * 2) + rr * 2;
    float *const stats_src = a.part + (cell0 + (size_t)src_slot) * (size_t)(kRows * 2) + rr * 2;
    float *const acc_dst =
        d < kHeadDim
            ? a.part + n_cells * (size_t)(kRows * 2) +
                  ((cell0 + (size_t)dst_slot) * (size_t)kRows + rr) * kHeadDim + d
            : NULL;
    float *const acc_src =
        d < kHeadDim
            ? a.part + n_cells * (size_t)(kRows * 2) +
                  ((cell0 + (size_t)src_slot) * (size_t)kRows + rr) * kHeadDim + d
            : NULL;

    const float m0 = stats_dst[0];
    const float l0 = stats_dst[1];
    const float m1 = stats_src[0];
    const float l1 = stats_src[1];
    const float a0 = acc_dst != NULL ? *acc_dst : 0.f;
    const float a1 = acc_src != NULL ? *acc_src : 0.f;

    const bool n0 = (m0 == -INFINITY && l0 == 0.f);
    const bool n1 = (m1 == -INFINITY && l1 == 0.f);
    float M = -INFINITY;
    float L = 0.f;
    float A = 0.f;
    if (!n0 || !n1) {
        if (n1) {
            M = m0;
            L = l0;
            A = a0;
        } else if (n0) {
            M = m1;
            L = l1;
            A = a1;
        } else {
            M = (isnan(m0) || isnan(m1)) ? NAN : fmaxf(m0, m1);
            const float w0 = expf(m0 - M);
            const float w1 = expf(m1 - M);
            L = l0 * w0 + l1 * w1;
            A = a0 * w0 + a1 * w1;
        }
    }
    // Wait for all warps to read stats_dst/stats_src before lane 0 overwrites/resets them.
    __syncthreads();
    if (acc_dst != NULL) {
        *acc_dst = A;
        *acc_src = 0.f;
    }
    if (d == 0) {
        stats_dst[0] = M;
        stats_dst[1] = L;
        stats_src[0] = -INFINITY;
        stats_src[1] = 0.f;
    }
}

}  // namespace

namespace {

bool aligned_to(const void *p, uintptr_t a) { return ((uintptr_t)p & (a - 1)) == 0; }

// Prove byte-strided read extents, including a zero stride used for scalar broadcasting.
bool read_span(const void *p, size_t cell, const size_t counts[3], const size_t strides[3]) {
    if (p == NULL || cell == 0) return false;
    const size_t limit = ~uintptr_t(0) - (uintptr_t)p;
    size_t span = cell;
    for (int i = 0; i < 3; ++i) {
        if (counts[i] == 0 || span > limit) return false;
        if (counts[i] > 1) {
            if (strides[i] > (limit - span) / (counts[i] - 1)) return false;
            span += (counts[i] - 1) * strides[i];
        }
    }
    return span <= limit;
}

bool scalar_plane(const void *p, int dtype, const size_t counts[3], const size_t strides[3],
                  bool required) {
    if (p == NULL) return !required && strides[0] == 0 && strides[1] == 0 && strides[2] == 0;
    if (dtype < 0 || dtype > 2) return false;
    const size_t bytes = dtype == 2 ? 4 : 2;
    if (!aligned_to(p, bytes)) return false;
    for (int i = 0; i < 3; ++i)
        if (counts[i] > 1 && strides[i] % bytes != 0) return false;
    return read_span(p, bytes, counts, strides);
}

bool q8_view(const inference_cuda_attn_kv_view &v, const inference_cuda_attn_prefill_args &a) {
    if (v.storage != INFERENCE_CUDA_ATTN_STORAGE_Q8_AFFINE || v.group_size <= 0 ||
        a.head_dim % v.group_size != 0 || (v.q8_signed != 0 && v.q8_signed != 1) ||
        v.q4_low_even != 0)
        return false;
    const size_t payload_counts[3] = {(size_t)a.cache_rows, (size_t)a.n_kv_head, 1};
    const size_t payload_strides[3] = {v.payload_time_stride_bytes, v.payload_head_stride_bytes, 0};
    const size_t counts[3] = {(size_t)a.cache_rows, (size_t)a.n_kv_head,
                              (size_t)a.head_dim / v.group_size};
    const size_t scale[3] = {v.scale_time_stride_bytes, v.scale_head_stride_bytes, v.scale_group_stride_bytes};
    const size_t bias[3] = {v.bias_time_stride_bytes, v.bias_head_stride_bytes, v.bias_group_stride_bytes};
    return read_span(v.payload, a.head_dim, payload_counts, payload_strides) &&
           scalar_plane(v.scales, v.scale_dtype, counts, scale, true) &&
           scalar_plane(v.bias, v.bias_dtype, counts, bias, false);
}

/* The F16 V view of the mixed profile ("q8k"): 2-byte cells at the view's own
 * strides, one contiguous head_dim run per (row, head); no scales, no bias. */
bool f16_view(const inference_cuda_attn_kv_view &v, const inference_cuda_attn_prefill_args *a) {
    if (v.storage != INFERENCE_CUDA_ATTN_STORAGE_F16 || v.scales != NULL || v.bias != NULL)
        return false;
    const size_t counts[3] = {(size_t)a->cache_rows, (size_t)a->n_kv_head, 1};
    const size_t strides[3] = {v.payload_time_stride_bytes, v.payload_head_stride_bytes, 0};
    return aligned_to(v.payload, 2) &&
           read_span(v.payload, (size_t)a->head_dim * 2, counts, strides);
}

/* What the head_dim 512 kernel reads: both planes q8 with 32-value groups and no bias, four
 * query heads per kv head, and payload rows the 16-byte loads can address. */
bool d512_views(const inference_cuda_attn_kv_pair &views, const inference_cuda_attn_prefill_args &a) {
    if (a.n_head != kD512Group * a.n_kv_head || a.kv_mode != INFERENCE_CUDA_PREFILL_KV_VIEW)
        return false;
    for (const inference_cuda_attn_kv_view *v : {&views.k, &views.v}) {
        if (v->storage != INFERENCE_CUDA_ATTN_STORAGE_Q8_AFFINE || v->group_size != 32 ||
            v->bias != NULL || !aligned_to(v->payload, 16) ||
            v->payload_time_stride_bytes % 16 != 0 || v->payload_head_stride_bytes % 16 != 0)
            return false;
    }
    return true;
}

/* What the head_dim 128 FA2 Q8 kernels read: both planes q8 with 32-value groups and no bias,
 * GQA group 2, 4, 8, or 16, and payload rows the 8-byte uint2 loads can address. */
template <class Params>
static bool q8_d128_fa2_views(const inference_cuda_attn_kv_pair &views, const Params &k) {
    if (k.head_dim != 128 ||
        !(k.n_head == 16 * k.n_kv_head || k.n_head == 8 * k.n_kv_head ||
          k.n_head == 4 * k.n_kv_head || k.n_head == 2 * k.n_kv_head))
        return false;
    for (const inference_cuda_attn_kv_view *v : {&views.k, &views.v}) {
        if (v->storage != INFERENCE_CUDA_ATTN_STORAGE_Q8_AFFINE || v->group_size != 32 ||
            v->bias != NULL || !aligned_to(v->payload, 8) ||
            (k.cache_rows > 1 && v->payload_time_stride_bytes % 8 != 0) ||
            (k.n_kv_head > 1 && v->payload_head_stride_bytes % 8 != 0))
            return false;
    }
    return true;
}

/* The wrapper mirrors every rule here, so the native entry cannot return INVALID_ARGUMENT
 * (which would latch the backend); a C caller gets the same refusal before any launch. */
bool valid(const inference_cuda_attn_prefill_args *a, bool segmented = false,
           const inference_cuda_attn_block_table *paged = NULL) {
    if (a == NULL || a->q == NULL || a->part == NULL || a->out == NULL ||
        a->k_cache == NULL || a->v_cache == NULL)
        return false;
    if (paged != NULL) {
        if (segmented || paged->block_table == NULL || !aligned_to(paged->block_table, 4) ||
            paged->max_blocks < 1 || paged->block_tokens != 128 ||
            (a->head_dim != kD512 && a->head_dim != kHeadDim && a->head_dim != kD128) ||
            (a->head_dim == kD128 &&
             !(a->n_head == 2 * a->n_kv_head || a->n_head == 4 * a->n_kv_head ||
               a->n_head == 8 * a->n_kv_head || a->n_head == 16 * a->n_kv_head)) ||
            a->window != 0 || a->ring != 0 || a->kv_mode != INFERENCE_CUDA_PREFILL_KV_VIEW ||
            a->cache_rows < paged->block_tokens || a->cache_rows % paged->block_tokens != 0)
            return false;
    }
    const bool tagged = a->kv_mode == INFERENCE_CUDA_PREFILL_KV_VIEW;
    if (tagged ? (a->kv_views == NULL || !aligned_to(a->kv_views, alignof(inference_cuda_attn_kv_pair)))
               : (a->kv_mode != INFERENCE_CUDA_PREFILL_KV_FP16 || a->kv_views != NULL))
        return false;
    if (a->kv8_k_codes != NULL || a->kv8_k_scales != NULL || a->kv8_v_codes != NULL ||
        a->kv8_v_scales != NULL || a->kv8_capacity != 0)
        return false;
    if (!aligned_to(a->q, 16) || !aligned_to(a->part, 16) || !aligned_to(a->out, 16)) return false;
    if (a->proj != NULL && !aligned_to(a->proj, 4)) return false;
    if (a->sinks != NULL && !aligned_to(a->sinks, 4)) return false;
    if (a->status != NULL && !aligned_to(a->status, 4)) return false;
    const bool heads = a->n_kv_head >= 1 && a->n_kv_head <= 64 &&
                       a->n_head >= 1 && a->n_head % a->n_kv_head == 0;
    const bool gate_ok = a->proj == NULL ||
                         (long long)a->ld >= (long long)a->n_head * 2 * a->head_dim;
    const bool ring_ok = a->window >= 0 && a->ring >= 0 &&
                         (a->ring == 0 || (a->window > 0 && a->ring <= a->cache_rows &&
                                           (long long)a->ring >= (long long)a->window + a->m - 1));
    const long long logical_limit =
        paged != NULL
            ? ((long long)paged->max_blocks * paged->block_tokens < (long long)kMaxRows
                   ? (long long)paged->max_blocks * paged->block_tokens
                   : (long long)kMaxRows)
            : (segmented || a->ring > 0 ? (long long)kMaxRows : (long long)a->cache_rows);
    const bool bounds = a->p0 >= 0 && (long long)a->p0 + a->m <= logical_limit;
    const bool plan = a->max_splits >= 1 && a->max_splits <= kMaxSplits &&
                      a->min_keys >= kTile && a->min_keys % kTile == 0 &&
                      a->min_keys <= kMaxMinKeys;
    const bool scale_ok = a->scale > 0.f && a->scale < 1e30f && isfinite(a->scale);
    if (!(a->head_dim == 64 || a->head_dim == 128 || a->head_dim == 256 ||
          (a->head_dim == kD512 && tagged)) ||
        !heads || !gate_ok || !ring_ok || !bounds || !plan || !scale_ok ||
        (segmented && (a->window != 0 || a->ring != 0)) || a->m < 1 ||
        a->m > kMaxGridY || a->cache_rows < 1 || a->cache_rows > kMaxRows)
        return false;
    if (!tagged)
        /* The fp16 linear cache path is compiled for groups 1 and 8 at head dims 128 and 256,
         * for group 4 at 256 only, and for group 16 at head dim 128 only. */
        return a->head_dim != 64 &&
               (a->n_head == a->n_kv_head ||
                (a->n_head == 4 * a->n_kv_head && a->head_dim == kHeadDim) ||
                a->n_head == kGroup * a->n_kv_head ||
                (a->n_head == 16 * a->n_kv_head && a->head_dim == kD128)) &&
               aligned_to(a->k_cache, 16) && aligned_to(a->v_cache, 16);
    const inference_cuda_attn_kv_pair &views = *a->kv_views;
    const size_t floats = inference_cuda_attn_prefill_part_floats(
        a->m, a->n_kv_head, a->head_dim, a->max_splits, a->n_head / a->n_kv_head);
    if (!(a->n_head <= kMaxGridY && floats > 0 && floats <= (64u << 20) / sizeof(float) &&
          a->k_cache == views.k.payload && a->v_cache == views.v.payload))
        return false;
    if (a->head_dim == kD512 && !d512_views(views, *a)) return false;
    if (paged != NULL && a->head_dim == kD128 && !q8_d128_fa2_views(views, *a)) return false;
    /* The fixed-stride split plan of head_dim 512 must reach the last key a tile can see: the cache
     * rows (or the call's logical end when paged), or the window, one tile of rows and the stride
     * the first visible key is rounded down by. */
    const long long required_reach =
        paged != NULL ? (long long)a->p0 + a->m
                      : (a->window > 0 ? (long long)a->window + kQTile + a->min_keys - 1
                                       : (long long)a->cache_rows);
    if (a->head_dim == kD512 && !segmented &&
        (long long)a->max_splits * a->min_keys < required_reach)
        return false;
    /* Uniform q8: both planes q8 with matching group geometry. Mixed ("q8k"):
     * K q8, V f16. */
    if (q8_view(views.v, *a))
        return views.k.group_size == views.v.group_size &&
               views.k.q8_signed == views.v.q8_signed && q8_view(views.k, *a);
    return f16_view(views.v, a) && q8_view(views.k, *a);
}

bool valid_sans_bounds(const inference_cuda_attn_prefill_args *a) {
    inference_cuda_attn_prefill_args b = *a;
    b.p0 = 0;
    b.m = 1;
    b.cache_rows = 2;
    return valid(&b) && a->m >= 1 && a->m <= kMaxGridY;
}

Args to_args(const inference_cuda_attn_prefill_args *a) {
    Args k = {};
    k.q = (const float *)a->q;
    k.proj = (const float *)a->proj;
    k.sinks = (const float *)a->sinks;
    k.k_cache = (const __half *)a->k_cache;
    k.v_cache = (const __half *)a->v_cache;
    k.part = (float *)a->part;
    k.out = (float *)a->out;
    k.status = (int *)a->status;
    k.ld = a->ld;
    k.p0 = a->p0;
    k.m = a->m;
    k.n_head = a->n_head;
    k.n_kv_head = a->n_kv_head;
    k.head_dim = a->head_dim;
    k.cache_rows = a->cache_rows;
    k.max_splits = a->max_splits;
    k.min_keys = a->min_keys;
    k.window = a->window;
    k.ring = a->ring;
    k.scale = a->scale;
    return k;
}

/* The part kernel this process launches, and how. */
struct PartArm {
    int ptx;               // cudaFuncAttributes::ptxVersion of the loaded code
    void (*kernel)(Args);  // attn_prefill_part_dsplit_k (ptx >= 80) or attn_prefill_part_simt_k
    bool dsplit;           // the head_dim-quarter kernel: grid (q_tiles, n_kv_head, max_splits)
    int threads;
    int bytes;             // dynamic shared memory, opted in above the 48 KB default
    cudaError_t err;       // the first failure of the query or the opt-in
};

/* Unset and all values other than exactly "1" retain the original path. Read
 * once per process, so changing the switch requires restarting the engine. */
bool adaptive_attention_enabled() {
    static const bool enabled = attn_prefill_plan::adaptive_enabled(
        std::getenv("FIFI_CUDA_ATTN_PREFILL_ADAPT"));
    return enabled;
}

/* Preserve the original selection, allocation and cached-error behavior when
 * the experimental adaptive path is off. */
template <int kHeadDim, int kGroup>
PartArm arm_part_legacy() {
    constexpr int simt_bytes = (kRows + 2 * kTile) * kHeadDim * 2;
    PartArm arm = {0, attn_prefill_part_simt_k<kHeadDim, kGroup>, false, 128,
                   simt_bytes, cudaSuccess};
    cudaFuncAttributes attr = {};
    arm.err = cudaFuncGetAttributes(&attr, attn_prefill_part_dsplit_k<kHeadDim, kGroup>);
    if (arm.err != cudaSuccess) return arm;
    arm.ptx = attr.ptxVersion;
    if (arm.ptx >= 80) {
        arm.kernel = attn_prefill_part_dsplit_k<kHeadDim, kGroup>;
        arm.dsplit = true;
        arm.threads = kThreadsD;
        arm.bytes = 4 * kTile * kHeadDim * 2 + (kThreadsD / 32) * 2048;
    }
    arm.err = cudaFuncSetAttribute(arm.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   arm.bytes);
    return arm;
}

/* Select by the loaded code's PTX version, the current device's actual opt-in
 * limit, and each compiled kernel's static shared bytes. A compute_72-only
 * image JIT-compiled on sm_86 still needs the SIMT kernel. Head dimension is
 * a template parameter selected from the model geometry. */
template <int kHeadDim, int kGroup>
PartArm arm_part(int device) {
    constexpr int simt_bytes = attn_prefill_plan::simt_bytes(kRows, kTile, kHeadDim);
    constexpr int dsplit_bytes = attn_prefill_plan::dsplit_bytes(kTile, kHeadDim, kThreadsD);
    PartArm arm = {0, attn_prefill_part_simt_k<kHeadDim, kGroup>, false, 128, simt_bytes,
                   cudaSuccess};
    int limit = 0;
    arm.err = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (arm.err != cudaSuccess) return arm;
    int device_threads = 0;
    arm.err = cudaDeviceGetAttribute(&device_threads, cudaDevAttrMaxThreadsPerBlock, device);
    if (arm.err != cudaSuccess) return arm;
    cudaFuncAttributes dsplit_attr = {}, simt_attr = {};
    arm.err = cudaFuncGetAttributes(&dsplit_attr, attn_prefill_part_dsplit_k<kHeadDim, kGroup>);
    if (arm.err != cudaSuccess) return arm;
    arm.err = cudaFuncGetAttributes(&simt_attr, attn_prefill_part_simt_k<kHeadDim, kGroup>);
    if (arm.err != cudaSuccess) return arm;
    arm.ptx = dsplit_attr.ptxVersion;
    const auto choice = attn_prefill_plan::select(arm.ptx, limit > 0 ? size_t(limit) : 0,
        device_threads, dsplit_attr.sharedSizeBytes, dsplit_bytes, dsplit_attr.maxThreadsPerBlock,
        simt_attr.sharedSizeBytes, simt_bytes, simt_attr.maxThreadsPerBlock);
    if (choice == attn_prefill_plan::Arm::none) {
        arm.err = cudaErrorInvalidConfiguration;
        return arm;
    }
    if (choice == attn_prefill_plan::Arm::dsplit) {
        arm.kernel = attn_prefill_part_dsplit_k<kHeadDim, kGroup>;
        arm.dsplit = true;
        arm.threads = kThreadsD;
        arm.bytes = dsplit_bytes;
    }
    arm.err = cudaFuncSetAttribute(arm.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   arm.bytes);
    return arm;
}

/* Turing pilot, opt-in and limited to the measured Qwen geometry. The single
 * stage fits 64 KiB: 32 KiB K/V plus 32 KiB exchange. Other devices and models
 * retain their existing selection. Read once per process; unset is rollback. */
attn_prefill_plan::TuringPilotScope turing_pilot_scope() {
    static const attn_prefill_plan::TuringPilotScope scope =
        attn_prefill_plan::parse_turing_scope(
            std::getenv("FIFI_CUDA_ATTN_PREFILL_TURING"),
            std::getenv("FIFI_CUDA_ATTN_PREFILL_TURING_EXTENDED"));
    return scope;
}

template <int kHeadDim, int kGroup>
PartArm arm_part_turing() {
    constexpr int bytes = 2 * kTile * kHeadDim * 2 + (kThreadsD / 32) * 2048;
    PartArm arm = {0, attn_prefill_part_dsplit_k<kHeadDim, kGroup, true>, true,
                   kThreadsD, bytes, cudaSuccess};
    int device = 0, limit = 0, threads = 0;
    arm.err = cudaGetDevice(&device);
    if (arm.err == cudaSuccess) arm.err = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (arm.err == cudaSuccess) arm.err = cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerBlock, device);
    cudaFuncAttributes attr = {};
    if (arm.err == cudaSuccess) arm.err = cudaFuncGetAttributes(&attr, arm.kernel);
    if (arm.err != cudaSuccess) return arm;
    arm.ptx = attr.ptxVersion;
    if (arm.ptx != 75 || !attn_prefill_plan::fits(limit, attr.sharedSizeBytes, bytes) ||
        !attn_prefill_plan::fits_threads(threads, attr.maxThreadsPerBlock, kThreadsD)) {
        arm.err = cudaErrorInvalidConfiguration;
        return arm;
    }
    arm.err = cudaFuncSetAttribute(arm.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    return arm;
}

/* The arm the flags select for `device`: the adaptive path's, or the legacy
 * arm main armed once per process. */
template <int kHeadDim, int kGroup>
PartArm arm_selected(int device) {
    return adaptive_attention_enabled() ? arm_part<kHeadDim, kGroup>(device)
                                        : arm_part_legacy<kHeadDim, kGroup>();
}

/* The pilot's arm for a device of compute capability 7.5, else the selected
 * arm. arm_part_turing reads the current device, and the caller launches on
 * the device it queried, so the device is set for the arming and restored. */
template <int kHeadDim, int kGroup>
PartArm arm_turing_or_selected(int device) {
    int major = 0, minor = 0;
    cudaError_t err =
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (err == cudaSuccess)
        err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (err != cudaSuccess) {
        PartArm arm = {};
        arm.err = err;
        return arm;
    }
    if (major != 7 || minor != 5) return arm_selected<kHeadDim, kGroup>(device);
    int previous = -1;
    err = cudaGetDevice(&previous);
    if (err == cudaSuccess) err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        PartArm arm = {};
        arm.err = err;
        return arm;
    }
    PartArm arm = arm_part_turing<kHeadDim, kGroup>();
    (void)cudaSetDevice(previous);
    return arm;
}

/* One arm per device and geometry, whichever path selects it. The Turing
 * pilot, when enabled, keeps its measured Qwen geometry rule; otherwise the
 * adaptive path selects from the device's limits and the legacy path keeps its
 * original selection. Each arm's shared-memory opt-in is a device property, so
 * the arm is built for the device it will launch on, never inherited. The
 * constexpr guard keeps the other geometries from instantiating the pilot. */
template <int kHeadDim, int kGroup>
PartArm arm_part_for_device(int device) {
    if constexpr (attn_prefill_plan::turing_geometry_compiled(kHeadDim, kGroup)) {
        if (attn_prefill_plan::turing_pilot_allows(turing_pilot_scope(), kHeadDim, kGroup))
            return arm_turing_or_selected<kHeadDim, kGroup>(device);
    }
    return arm_selected<kHeadDim, kGroup>(device);
}
/* Every attention path arms per device and geometry before the first launch.
 * Successes cache by device so a failure on one card cannot poison another's
 * selection; failures propagate and are not cached. */
template <int kHeadDim, int kGroup>
Failure enqueue_typed(const Args &k, void *stream) {
    Failure failure;
    if (k.mode != 2) {
        int device = -1;
        failure.record(cudaGetDevice(&device), INFERENCE_CUDA_STAGE_LAUNCH);
        if (!failure.ok()) return failure;
        static std::mutex arms_mutex;
        static std::map<int, PartArm> arms;
        PartArm arm;
        {
            std::lock_guard<std::mutex> lock(arms_mutex);
            const auto it = arms.find(device);
            if (it != arms.end()) {
                arm = it->second;
            } else {
                arm = arm_part_for_device<kHeadDim, kGroup>(device);
                if (arm.err == cudaSuccess) arms.emplace(device, arm);
            }
        }
        failure.record(arm.err, INFERENCE_CUDA_STAGE_LAUNCH);
        if (!failure.ok() && cudaPeekAtLastError() == arm.err)
            (void)cudaGetLastError();  // consume the duplicate of the reported arm failure
        /* The SIMT arm lays its rows out as 8 head lanes per token and was validated for group 8
         * only, so a group of 4 is refused where that arm is the selected one. */
        if (failure.ok() && kGroup == 4 && !arm.dsplit)
            failure.record(cudaErrorInvalidConfiguration, INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.ok()) {
            constexpr int kSub = kGroup > 8 ? kGroup / 8 : 1;
            const int q_tiles = (k.m + kQTile - 1) / kQTile;
            const int splits = k.mode == 1 ? 1 : k.max_splits;
            const dim3 grid = arm.dsplit ? dim3(q_tiles, k.n_kv_head * kSub, splits)
                                         : dim3(splits, k.n_kv_head * kSub, q_tiles);
            arm.kernel<<<grid, arm.threads, arm.bytes, (cudaStream_t)stream>>>(k);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
    }
    if (failure.ok() && k.mode != 1) {
        attn_prefill_combine_k<kHeadDim, kGroup><<<dim3(k.n_head, k.m), kHeadDim, 0,
                                                  (cudaStream_t)stream>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

/* The tiled q8 kernel and its helpers are production-compiled but only
 * the Rust route (FIFI_FLINT_CUDA_Q8_TILED, read once, default ON; rollback = any
 * rejected value such as "0") and the same-ELF fixture entry reach
 * enqueue_q8_tiled. The legacy kernels and enqueue below stay byte-identical. */
/* The group scalars depend only on (row, head, d/32). With group_size 32 a whole warp is one
 * group, so lane 0 can load them once per key and the per-element reloads disappear.
 * Addresses, conversions and the fmaf(scale, code, bias) formula stay identical to q8_value,
 * so every value is bit-identical; only the loads move. */
struct Q8GroupScalars {
    float scale, bias;
};

__device__ inline Q8GroupScalars q8_group_scalars(
    const inference_cuda_attn_kv_view &v, int row, int h, int group) {
    const float scale = affine_scalar(v.scales, v.scale_dtype,
        (size_t)row * v.scale_time_stride_bytes + (size_t)h * v.scale_head_stride_bytes +
        group * v.scale_group_stride_bytes);
    const float bias = v.bias == NULL ? 0.f : affine_scalar(v.bias, v.bias_dtype,
        (size_t)row * v.bias_time_stride_bytes + (size_t)h * v.bias_head_stride_bytes +
        group * v.bias_group_stride_bytes);
    return {scale, bias};
}

/* Tiled q8 part kernel (mode 0; only the fixture entry and the production route entry
 * launch it, when head_dim == 128, both planes' group_size is 32 and G <= 8): one block
 * per (query tile, kv head,
 * split), the F16 dsplit shape, so the G query-head blocks that share a kv head stop
 * re-dequanting the same keys. kTile keys are cooperatively dequantized to smem f32,
 * double-buffered: tile n+1's raw bytes are prefetched into registers before tile n is
 * consumed (byte-granular loads; q8 bytes cannot cp.async on the fixtures' odd strides).
 * Warp g = GQA head g (padding warps g >= group only keep the barriers) and scans
 * the tile's tokens; each token's softmax is per key TILE: kTile butterfly-reduced
 * scores sit in registers, one tile max, one rescale, one expf per key — the per-key serial
 * chain of the scalar kernel is gone. Masking/poison rules, the (maximum, normalizer,
 * accumulator) contract, cell layout rr = (t - t0) * group + g and index order match
 * attn_prefill_part_q8_k; no atomics.
 *
 * Launch bounds carry the occupancy this kernel can reach, not an aspiration: the
 * 64 KiB dynamic shared request of enqueue_q8_tiled is a whole Turing/Ampere SM's
 * block budget, so at most ONE block is ever resident per SM. minBlocks 2 (ptxas's
 * reading of a plain 256 bound) is unreachable, and on sm_75 ptxas pays for it —
 * 128 registers plus a 36-byte spill, and the arm's zero-spill invariant
 * (localSizeBytes == 0) then refuses the kernel with cudaErrorInvalidValue for the
 * rest of the process. minBlocks 1 compiles spill-free (145 registers) with the
 * same one-block residency the shared budget already forces. The second bound
 * argument applies to sm_75 ONLY: sm_86 builds (the default 3090 arch list) keep
 * the plain 256 bound so their SASS for this default-on kernel is byte-identical
 * to the base build. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
#define Q8_TILE_BOUNDS __launch_bounds__(256, 1)
#else
#define Q8_TILE_BOUNDS __launch_bounds__(256)
#endif
template <int kHeadDim>
__global__ void Q8_TILE_BOUNDS attn_prefill_part_q8_tile_k(Args a,
                                                                  inference_cuda_attn_kv_pair views) {
    constexpr int kLanes = 32, kWarps = 8;
    constexpr int kDims = kHeadDim / kLanes;       // dims one lane owns
    constexpr int kTileKey = kTile;                // keys per smem tile (the plan granule)
    constexpr int kPlane = kTileKey * kHeadDim;    // floats in one k (or v) plane
    constexpr int kRun = 4, kRunsPerThread = kPlane / kRun / (kLanes * kWarps);
    constexpr int kRaw = kRunsPerThread * kRun;     // prefetch bytes per thread per plane
    constexpr int kStageBytes = 2 * kPlane * 4;     // [k plane][v plane]
    extern __shared__ __align__(16) unsigned char q8tile[];  // [2 stages][k][v]
    if (!bounds_ok(a)) {
        report_bound_violation(a);
        return;
    }
    const int group = a.n_head / a.n_kv_head;
    const int tile = blockIdx.x, kvh = blockIdx.y, s = blockIdx.z;
    const int lane = threadIdx.x & (kLanes - 1), g = threadIdx.x >> 5;
    Block b;
    if (!block_of<kHeadDim, 0>(a, s, kvh, tile, b)) return;  // off-plan split: nothing to write
    const int h = kvh * group + g;                 // this warp's query head (g may pad)
    const unsigned char *kp = (const unsigned char *)views.k.payload;
    const unsigned char *vp = (const unsigned char *)views.v.payload;
    const size_t kt = views.k.payload_time_stride_bytes, khs = views.k.payload_head_stride_bytes;
    const size_t vt = views.v.payload_time_stride_bytes, vhs = views.v.payload_head_stride_bytes;
    unsigned char rawk[kRaw], rawv[kRaw];
    /* Prefetch tile [base, base+kTileKey) into registers; masked tail keys keep stale bytes —
     * store_tile zeroes their smem, and the scan never reads past b.k_end. */
    auto load_tile = [&](int base) {
        const int end = min(base + kTileKey, b.k_end);
#pragma unroll
        for (int r = 0; r < kRunsPerThread; ++r) {
            const int e = (threadIdx.x + r * kLanes * kWarps) * kRun;
            const int j = base + e / kHeadDim, d0 = e % kHeadDim;
            if (j >= end) continue;
            const int position = b.first + j;
            const int row = a.mode == 1 ? j : (a.ring > 0 ? position % a.ring : position);
            const unsigned char *ksrc = kp + (size_t)row * kt + (size_t)kvh * khs + d0;
            const unsigned char *vsrc = vp + (size_t)row * vt + (size_t)kvh * vhs + d0;
#pragma unroll
            for (int i = 0; i < kRun; ++i) {
                rawk[r * kRun + i] = ksrc[i];
                rawv[r * kRun + i] = vsrc[i];
            }
        }
    };
    /* Dequant the PREFETCHED register bytes into one stage's k/v planes (consuming
     * rawk/rawv here is what makes the double buffer real — reloading the globals would
     * leave the prefetch dead code). With group_size 32 each 4-float run stays inside one
     * group (same-group locality; q8_group_scalars still loads per element). Stores are
     * float4-vectorized: kRun 4 puts each lane's run at a 16 B stride, so a quarter-warp
     * phase's 8 lanes touch all 32 banks exactly once (8-float runs would leave a 2-way
     * bank conflict). */
    auto store_tile = [&](int base, int stage) {
        const int end = min(base + kTileKey, b.k_end);
        float *kout = reinterpret_cast<float *>(q8tile + stage * kStageBytes);
        float *vout = kout + kPlane;
#pragma unroll
        for (int r = 0; r < kRunsPerThread; ++r) {
            const int e = (threadIdx.x + r * kLanes * kWarps) * kRun;
            const int j = base + e / kHeadDim, d0 = e % kHeadDim;
            float4 *ko4 = reinterpret_cast<float4 *>(kout + (size_t)(j - base) * kHeadDim + d0);
            float4 *vo4 = reinterpret_cast<float4 *>(vout + (size_t)(j - base) * kHeadDim + d0);
            if (j >= end) {
                const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int q = 0; q < kRun / 4; ++q) ko4[q] = vo4[q] = zero;
                continue;
            }
            const int position = b.first + j;
            const int row = a.mode == 1 ? j : (a.ring > 0 ? position % a.ring : position);
#pragma unroll
            for (int q = 0; q < kRun / 4; ++q) {
                float kf[4], vf[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d = q * 4 + i;
                    const Q8GroupScalars ks =
                        q8_group_scalars(views.k, row, kvh, (d0 + d) >> 5);
                    const Q8GroupScalars vs =
                        q8_group_scalars(views.v, row, kvh, (d0 + d) >> 5);
                    const unsigned char kb = rawk[r * kRun + d], vb = rawv[r * kRun + d];
                    kf[i] = fmaf(ks.scale, views.k.q8_signed ? (float)(signed char)kb
                                                             : (float)kb,
                                 ks.bias);
                    vf[i] = fmaf(vs.scale, views.v.q8_signed ? (float)(signed char)vb
                                                             : (float)vb,
                                 vs.bias);
                }
                ko4[q] = make_float4(kf[0], kf[1], kf[2], kf[3]);
                vo4[q] = make_float4(vf[0], vf[1], vf[2], vf[3]);
            }
        }
    };
    for (int t = b.t0; t < b.tile_end; ++t) {
        float qf[kDims], acc[kDims], m_run = -INFINITY, l_run = 0.f;
#pragma unroll
        for (int i = 0; i < kDims; ++i) {
            qf[i] = g < group ? a.q[((size_t)t * a.n_head + h) * kHeadDim + lane + i * kLanes] : 0.f;
            acc[i] = 0.f;
        }
        const int last = a.p0 + t;
        /* Each token rescans the split's keys (its visibility window differs), so the tile
         * staging restarts per token: the GQA amortization (one dequant per kv head) stays;
         * m>1 cross-token reuse is future work, not the production shape. */
        load_tile(b.k_begin);
        store_tile(b.k_begin, 0);
        __syncthreads();
        for (int base = b.k_begin, stage = 0; base < b.k_end; base += kTileKey, stage ^= 1) {
            const bool more = base + kTileKey < b.k_end;
            if (more) load_tile(base + kTileKey);  // in flight while the warps scan this tile
            const float *const ks = reinterpret_cast<const float *>(q8tile + stage * kStageBytes);
            const float *const vs = ks + kPlane;
            float scores[kTileKey];
            unsigned vis_mask = 0;  // bit j: key j visible (register bitmask, no local mem)
            float tile_max = -INFINITY;
            if (g < group) {
                for (int j = 0; j < kTileKey; ++j) {
                    const int position = b.first + base + j;
                    /* Skip by VISIBILITY, never by score value — a visible key whose dot overflows
                     * to -inf must poison like the old kernel (attn_prefill_part_q8_k), not be
                     * skipped to a silent 0. */
                    const bool visible = base + j < b.k_end && position <= last &&
                                         (a.window <= 0 || position >= last - a.window + 1);
                    if (!visible) {
                        scores[j] = -INFINITY;  // invisible/out-of-range: skipped
                        continue;
                    }
                    vis_mask |= 1u << j;
                    float dot = 0.f;
#pragma unroll
                    for (int i = 0; i < kDims; ++i)
                        dot = fmaf(qf[i], ks[(size_t)j * kHeadDim + lane + i * kLanes], dot);
#pragma unroll
                    for (int shift = kLanes / 2; shift > 0; shift >>= 1)
                        dot += __shfl_xor_sync(0xffffffff, dot, shift);  // every lane scores
                    scores[j] = dot * a.scale;  // keep the visible value, even ±inf
                    tile_max = fmaxf(tile_max, scores[j]);
                }
            }            const float m_new = fmaxf(m_run, tile_max);
            const float alpha = m_run == -INFINITY && m_new == -INFINITY
                                    ? 1.f
                                    : expf(m_run - m_new);
            const float m_ref = m_new == -INFINITY ? 0.f : m_new;  // no-key-yet guard
            float l_add = 0.f, vacc[kDims];
#pragma unroll
            for (int i = 0; i < kDims; ++i) vacc[i] = 0.f;
            if (g < group) {
                for (int j = 0; j < kTileKey; ++j) {
                    if (!(vis_mask >> j & 1u)) continue;
                    const float w = isfinite(scores[j])
                                        ? expf(scores[j] - m_ref)
                                        : __int_as_float(0x7fc00000);  // visible non-finite poisons
                    l_add += w;  // key order, deterministic
#pragma unroll
                    for (int i = 0; i < kDims; ++i)
                        vacc[i] = fmaf(w, vs[(size_t)j * kHeadDim + lane + i * kLanes], vacc[i]);
                }
            }
            l_run = fmaf(l_run, alpha, l_add);
#pragma unroll
            for (int i = 0; i < kDims; ++i) acc[i] = fmaf(acc[i], alpha, vacc[i]);
            m_run = m_new;
            if (more) {
                store_tile(base + kTileKey, stage ^ 1);
                __syncthreads();  // next tile visible + this stage free
            }
        }
        if (g < group) {
            const int rr = (t - b.t0) * group + g;
            if (lane == 0) {
                b.stats[rr * 2] = m_run;
                b.stats[rr * 2 + 1] = l_run;
            }
#pragma unroll
            for (int i = 0; i < kDims; ++i)
                b.accs[(size_t)rr * kHeadDim + lane + i * kLanes] = acc[i];
        }
        /* The LAST tile of a token has no barrier of its own (the `more` barrier only fires between
         * tiles), so the next token's store_tile into stage 0 could overwrite data slower warps are
         * still reading. Every warp — padding warps included, hence the guard above instead of
         * `continue` — must reach this barrier once per token. */
        __syncthreads();
    }
}

/* Tiled enqueue shared by the fixture entry and the production route entry: the same
 * admission and combine as enqueue_q8, but the part kernel is
 * attn_prefill_part_q8_tile_k<128>. Kept as a separate function so enqueue_q8 keeps
 * main's exact text (byte-identity proof). */
template <int kHeadDim>
static Failure enqueue_q8_tiled(const Args &k, inference_cuda_attn_kv_pair views,
                                void *stream) {
    constexpr int threads = kHeadDim < 128 ? 128 : kHeadDim;
    constexpr int kTileBytes = 2 * 2 * kTile * kHeadDim * 4;  // [2 stages][k,v][32 keys][f32]
    Failure failure;
    /* Arm once per process (the arm_part pattern): the no-spill receipt (localSizeBytes
     * == 0) and the 64 KB dynamic-smem opt-in; a failed arm fails every launch, never
     * silently falls back. No 16-key fallback (dead code at the production block count). */
    static const cudaError_t arm_error = []() -> cudaError_t {
        cudaFuncAttributes attr = {};
        const cudaError_t got =
            cudaFuncGetAttributes(&attr, attn_prefill_part_q8_tile_k<128>);
        if (got != cudaSuccess) {
            return got;  // propagate the real CUDA error
        }
        if (attr.maxThreadsPerBlock < 256 || attr.localSizeBytes != 0) {
            return cudaErrorInvalidValue;  // attribute-invariant refusal, not a CUDA error
        }
        const cudaError_t set = cudaFuncSetAttribute(attn_prefill_part_q8_tile_k<128>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, kTileBytes);
        return set;
    }();
    if (arm_error != cudaSuccess) {
        failure.record(arm_error, INFERENCE_CUDA_STAGE_LAUNCH);
        if (cudaPeekAtLastError() == arm_error)
            (void)cudaGetLastError();  // consume the duplicate of the reported arm failure
        return failure;
    }
    attn_prefill_part_q8_tile_k<128><<<dim3((k.m + kQTile - 1) / kQTile, k.n_kv_head,
                                           k.max_splits),
                                      256, kTileBytes, (cudaStream_t)stream>>>(k, views);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok() && k.mode != 1) {
        attn_prefill_combine_k<kHeadDim, 0><<<dim3(k.n_head, k.m), threads, 0,
                                             (cudaStream_t)stream>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}
template <int kHeadDim>
Failure enqueue_q8(const Args &k, inference_cuda_attn_kv_pair views, void *stream) {
    constexpr int threads = kHeadDim < 128 ? 128 : kHeadDim;
    Failure failure;
    if (k.mode != 2) {
        /* The mixed profile ("q8k") V view carries F16 storage; one launch-time
         * check picks the instantiation, so neither kernel pays a per-element
         * branch. */
        const bool v_f16 = views.v.storage == INFERENCE_CUDA_ATTN_STORAGE_F16;
        const auto part = v_f16 ? attn_prefill_part_q8_k<kHeadDim, true>
                                : attn_prefill_part_q8_k<kHeadDim, false>;
        part<<<dim3(k.mode == 1 ? 1 : k.max_splits, k.n_head,
                    (k.m + kQTile - 1) / kQTile),
              threads, 0, (cudaStream_t)stream>>>(k, views);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    if (failure.ok() && k.mode != 1) {
        attn_prefill_combine_k<kHeadDim, 0><<<dim3(k.n_head, k.m), threads, 0,
                                             (cudaStream_t)stream>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

/* The head_dim 512 part kernel on one device: whether the loaded code and the device can run
 * it (PTX of at least sm_80, 512 threads, and the 80 KB of dynamic shared memory within the
 * device's per-block opt-in), and the opt-in itself, which CUDA keeps per function and device.
 * Successes are cached by device; a failed query is not. */
struct D512Arm {
    bool ok;
    cudaError_t err;
};

D512Arm d512_arm(int device) {
    static std::mutex arms_mutex;
    static std::map<int, D512Arm> arms;
    std::lock_guard<std::mutex> lock(arms_mutex);
    const auto it = arms.find(device);
    if (it != arms.end()) return it->second;
    D512Arm arm = {false, cudaSuccess};
    int limit = 0, device_threads = 0;
    arm.err = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (arm.err == cudaSuccess)
        arm.err = cudaDeviceGetAttribute(&device_threads, cudaDevAttrMaxThreadsPerBlock, device);
    cudaFuncAttributes attr_linear = {}, attr_paged = {};
    if (arm.err == cudaSuccess)
        arm.err = cudaFuncGetAttributes(&attr_linear, attn_prefill_part_q8_d512_k<false>);
    if (arm.err == cudaSuccess)
        arm.err = cudaFuncGetAttributes(&attr_paged, attn_prefill_part_q8_d512_k<true>);
    if (arm.err != cudaSuccess) return arm;
    const bool linear_ok = attn_prefill_plan::d512_available(
        attr_linear.ptxVersion, limit > 0 ? size_t(limit) : 0, attr_linear.sharedSizeBytes,
        kD512SmemBytes, device_threads, attr_linear.maxThreadsPerBlock);
    const bool paged_ok = attn_prefill_plan::d512_available(
        attr_paged.ptxVersion, limit > 0 ? size_t(limit) : 0, attr_paged.sharedSizeBytes,
        kD512SmemBytes, device_threads, attr_paged.maxThreadsPerBlock);
    arm.ok = linear_ok && paged_ok;
    if (arm.ok) {
        arm.err = cudaFuncSetAttribute(attn_prefill_part_q8_d512_k<false>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       kD512SmemBytes);
        if (arm.err == cudaSuccess)
            arm.err = cudaFuncSetAttribute(attn_prefill_part_q8_d512_k<true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           kD512SmemBytes);
    }
    if (arm.err == cudaSuccess) arms.emplace(device, arm);
    return arm;
}

/* The head_dim 512 q8 path: attn_prefill_part_q8_d512_k over grid (q_tiles, n_kv_head, splits)
 * with 80 KB of dynamic shared memory, then the shared combine. The wrapper asks
 * inference_cuda_attn_prefill_d512_supported before any call, so an unsupported device never
 * reaches this point. */
static Failure enqueue_q8_d512(const Args &k, inference_cuda_attn_kv_pair views, void *stream) {
    Failure failure;
    int device = -1;
    failure.record(cudaGetDevice(&device), INFERENCE_CUDA_STAGE_LAUNCH);
    D512Arm arm = {false, cudaSuccess};
    if (failure.ok()) arm = d512_arm(device);
    if (failure.ok() && arm.err != cudaSuccess) {
        failure.record(arm.err, INFERENCE_CUDA_STAGE_LAUNCH);
        if (cudaPeekAtLastError() == arm.err)
            (void)cudaGetLastError();  // consume the duplicate of the reported arm failure
    }
    if (failure.ok() && !arm.ok) failure.record(cudaErrorInvalidConfiguration, INFERENCE_CUDA_STAGE_LAUNCH);
    if (!failure.ok()) return failure;
    if (k.mode != 2) {
        const int q_tiles = (k.m + kQTile - 1) / kQTile;
        const dim3 grid(q_tiles, k.n_kv_head, k.mode == 1 ? 1 : k.max_splits);
        if (k.block_table != NULL) {
            attn_prefill_part_q8_d512_k<true>
                <<<grid, kD512Threads, kD512SmemBytes, (cudaStream_t)stream>>>(k, views);
        } else {
            attn_prefill_part_q8_d512_k<false>
                <<<grid, kD512Threads, kD512SmemBytes, (cudaStream_t)stream>>>(k, views);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    if (failure.ok() && k.mode != 1) {
        attn_prefill_combine_k<kD512, 0><<<dim3(k.n_head, k.m), kD512, 0, (cudaStream_t)stream>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

/* Whether a head_dim 256, GQA 4 or 8 Q8 affine call satisfies the direct tensor-core part
 * kernel's invariants: both planes Q8 affine, 32-value groups, no bias, and 8-byte aligned
 * payload rows and heads for uint2 vector loads. */
bool q8_d256_dsplit_views(const inference_cuda_attn_kv_pair &views, const Args &k) {
    const bool group_ok = k.n_head == kGroup * k.n_kv_head || k.n_head == 4 * k.n_kv_head;
    if (k.head_dim != kHeadDim || !group_ok) return false;
    for (const inference_cuda_attn_kv_view *v : {&views.k, &views.v}) {
        if (v->storage != INFERENCE_CUDA_ATTN_STORAGE_Q8_AFFINE || v->group_size != 32 ||
            v->bias != NULL || !aligned_to(v->payload, 8) ||
            (k.cache_rows > 1 && v->payload_time_stride_bytes % 8 != 0) ||
            (k.n_kv_head > 1 && v->payload_head_stride_bytes % 8 != 0))
            return false;
    }
    return true;
}

template <int kG = kGroup, bool Paged = false>
D512Arm q8_d256_arm(int device) {
    static std::mutex arms_mutex;
    static std::map<int, D512Arm> arms;
    std::lock_guard<std::mutex> lock(arms_mutex);
    const auto it = arms.find(device);
    if (it != arms.end()) return it->second;
    D512Arm arm = {false, cudaSuccess};
    int limit = 0, device_threads = 0;
    arm.err = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (arm.err == cudaSuccess)
        arm.err = cudaDeviceGetAttribute(&device_threads, cudaDevAttrMaxThreadsPerBlock, device);
    cudaFuncAttributes attr_fast = {}, attr_gen = {};
    if (arm.err == cudaSuccess)
        arm.err = cudaFuncGetAttributes(&attr_fast, attn_prefill_part_q8_dsplit_k<true, kG, Paged>);
    if (arm.err == cudaSuccess)
        arm.err = cudaFuncGetAttributes(&attr_gen, attn_prefill_part_q8_dsplit_k<false, kG, Paged>);
    if (arm.err != cudaSuccess) return arm;
    arm.ok = attn_prefill_plan::d512_available(attr_fast.ptxVersion, limit > 0 ? size_t(limit) : 0,
                                               attr_fast.sharedSizeBytes, kSmemBytes,
                                               device_threads, attr_fast.maxThreadsPerBlock) &&
             attn_prefill_plan::d512_available(attr_gen.ptxVersion, limit > 0 ? size_t(limit) : 0,
                                               attr_gen.sharedSizeBytes, kSmemBytes,
                                               device_threads, attr_gen.maxThreadsPerBlock);
    if (arm.ok)
        arm.err = cudaFuncSetAttribute(attn_prefill_part_q8_dsplit_k<true, kG, Paged>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       kSmemBytes);
    if (arm.ok && arm.err == cudaSuccess)
        arm.err = cudaFuncSetAttribute(attn_prefill_part_q8_dsplit_k<false, kG, Paged>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       kSmemBytes);
    if (arm.err == cudaSuccess) arms.emplace(device, arm);
    return arm;
}

/* FlashAttention-2 warp-row-partitioned Q8 D256 GQA=8 part kernel: enabled by default on
 * qualified sm_86 hardware; FIFI_CUDA_ATTN_PREFILL_Q8_FA2=0 rolls back to dsplit everywhere
 * and =1 opts in on any other device whose runtime attributes pass q8_fa2_available. Cached per
 * device once per process. */
template <bool Paged = false>
D512Arm q8_d256_fa2_arm(int device) {
    static std::mutex arms_mutex;
    static std::map<int, D512Arm> arms;
    std::lock_guard<std::mutex> lock(arms_mutex);
    const auto it = arms.find(device);
    if (it != arms.end()) return it->second;
    D512Arm arm = {false, cudaSuccess};
    int cc_major = 0, cc_minor = 0;
    arm.err = cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device);
    if (arm.err == cudaSuccess)
        arm.err = cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, device);
    if (arm.err != cudaSuccess) return arm;
    if (!attn_prefill_plan::q8_fa2_selected(std::getenv("FIFI_CUDA_ATTN_PREFILL_Q8_FA2"),
                                            cc_major, cc_minor)) {
        arms.emplace(device, arm);
        return arm;
    }
    int limit = 0, device_threads = 0;
    arm.err = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (arm.err == cudaSuccess)
        arm.err = cudaDeviceGetAttribute(&device_threads, cudaDevAttrMaxThreadsPerBlock, device);
    cudaFuncAttributes attr = {};
    if (arm.err == cudaSuccess)
        arm.err = cudaFuncGetAttributes(&attr, attn_prefill_part_q8_fa2_k<Paged>);
    if (arm.err != cudaSuccess) return arm;
    arm.ok = attn_prefill_plan::q8_fa2_available(
        attr.ptxVersion, limit > 0 ? size_t(limit) : 0, attr.sharedSizeBytes, kSmemBytes,
        attr.localSizeBytes, device_threads, attr.maxThreadsPerBlock);
    if (arm.ok)
        arm.err = cudaFuncSetAttribute(attn_prefill_part_q8_fa2_k<Paged>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    if (arm.err == cudaSuccess) arms.emplace(device, arm);
    return arm;
}

/* Direct Q8 tensor-core path for head_dim 256, GQA 4 or 8 on sm_80+ with 96 KB opt-in smem; falls
 * back transparently to the scalar Q8 kernel on older architectures or smaller smem opt-in limits. */
template <int kG = kGroup, bool Paged = false>
static Failure enqueue_q8_d256_dsplit_impl(const Args &k, inference_cuda_attn_kv_pair views,
                                           void *stream) {
    Failure failure;
    int device = -1;
    failure.record(cudaGetDevice(&device), INFERENCE_CUDA_STAGE_LAUNCH);
    D512Arm arm = {false, cudaSuccess};
    if (failure.ok()) arm = q8_d256_arm<kG, Paged>(device);
    if (failure.ok() && arm.err != cudaSuccess) {
        failure.record(arm.err, INFERENCE_CUDA_STAGE_LAUNCH);
        if (cudaPeekAtLastError() == arm.err)
            (void)cudaGetLastError();  // consume the duplicate of the reported arm failure
    }
    if (!failure.ok()) return failure;
    if (k.mode == 4 && !arm.ok) {
        failure.err = static_cast<cudaError_t>(INFERENCE_CUDA_INVALID_ARGUMENT);
        failure.stage = INFERENCE_CUDA_STAGE_LAUNCH;
        return failure;
    }
    if (!arm.ok) return enqueue_q8<kHeadDim>(k, views, stream);
    if (k.mode != 2) {
        const int q_tiles = (k.m + kQTile - 1) / kQTile;
        const bool fast_f16 = views.k.q8_signed == 1 && views.v.q8_signed == 1 &&
                              views.k.scale_dtype == 0 && views.v.scale_dtype == 0;
        bool launched_fa2 = false;
        if constexpr (kG == kGroup) {
            if (fast_f16 && (k.mode == 0 || k.mode == 4) && k.ring == 0 && k.window == 0) {
                const D512Arm fa2 = q8_d256_fa2_arm<Paged>(device);
                if (fa2.err != cudaSuccess) {
                    failure.record(fa2.err, INFERENCE_CUDA_STAGE_LAUNCH);
                    if (cudaPeekAtLastError() == fa2.err) (void)cudaGetLastError();
                    return failure;
                }
                if (fa2.ok) {
                    const int q_pairs = (q_tiles + 1) / 2;
                    attn_prefill_part_q8_fa2_k<Paged><<<dim3(q_pairs, k.n_kv_head, k.max_splits),
                                                        kFa2Threads, kSmemBytes,
                                                        (cudaStream_t)stream>>>(k, views);
                    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
                    launched_fa2 = true;
                }
            }
        }
        if (k.mode == 4 && !launched_fa2) {
            failure.err = static_cast<cudaError_t>(INFERENCE_CUDA_INVALID_ARGUMENT);
            failure.stage = INFERENCE_CUDA_STAGE_LAUNCH;
            return failure;
        }
        if (!launched_fa2) {
            const auto part = fast_f16 ? attn_prefill_part_q8_dsplit_k<true, kG, Paged>
                                       : attn_prefill_part_q8_dsplit_k<false, kG, Paged>;
            part<<<dim3(q_tiles, k.n_kv_head, k.mode == 1 ? 1 : k.max_splits), kThreadsD,
                   kSmemBytes, (cudaStream_t)stream>>>(k, views);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
    }
    if (failure.ok() && k.mode != 1 && k.mode != 4) {
        attn_prefill_combine_k<kHeadDim, kG><<<dim3(k.n_head, k.m), kHeadDim, 0,
                                               (cudaStream_t)stream>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

template <int kG = kGroup>
static Failure enqueue_q8_d256_dsplit(const Args &k, inference_cuda_attn_kv_pair views,
                                      void *stream) {
    if (k.block_table != NULL) return enqueue_q8_d256_dsplit_impl<kG, true>(k, views, stream);
    return enqueue_q8_d256_dsplit_impl<kG, false>(k, views, stream);
}

template <int kWarps, int kG, bool IsQ8, bool FastSignedF16, bool Paged = false>
D512Arm d128_fa2_arm(int device) {
    static std::mutex arms_mutex;
    static std::map<int, D512Arm> arms;
    std::lock_guard<std::mutex> lock(arms_mutex);
    const auto it = arms.find(device);
    if (it != arms.end()) return it->second;
    D512Arm arm = {false, cudaSuccess};
    int limit = 0, device_threads = 0;
    arm.err = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (arm.err == cudaSuccess)
        arm.err = cudaDeviceGetAttribute(&device_threads, cudaDevAttrMaxThreadsPerBlock, device);
    cudaFuncAttributes attr = {};
    void (*fn)(Args, inference_cuda_attn_kv_pair) = nullptr;
    if constexpr (kG == 8) {
        fn = attn_prefill_part_fa2_d128_g8_k<kWarps, kG, IsQ8, FastSignedF16, Paged>;
    } else if constexpr (kG == 4 || kG == 2) {
        fn = attn_prefill_part_fa2_d128_gn_k<kWarps, kG, IsQ8, FastSignedF16, Paged>;
    } else {
        fn = attn_prefill_part_fa2_d128_k<kWarps, kG, IsQ8, FastSignedF16, Paged>;
    }
    if (arm.err == cudaSuccess) arm.err = cudaFuncGetAttributes(&attr, fn);
    if (arm.err != cudaSuccess) return arm;
    constexpr int kSmem = kWarps * 16 * kD128 * 2 + 2 * kD128PlaneBytes;
    arm.ok = attn_prefill_plan::fa2_available(
        attr.ptxVersion, limit > 0 ? size_t(limit) : 0, attr.sharedSizeBytes, kSmem,
        attr.localSizeBytes, device_threads, attr.maxThreadsPerBlock, kWarps * 32);
    if (arm.ok)
        arm.err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (arm.err == cudaSuccess) arms.emplace(device, arm);
    return arm;
}

template <int kWarps, int kG, bool IsQ8, bool FastSignedF16, bool Paged = false>
static Failure launch_d128_fa2_part(const Args &k, const inference_cuda_attn_kv_pair &views,
                                    void *stream, bool &launched) {
    Failure failure;
    launched = false;
    int device = -1;
    failure.record(cudaGetDevice(&device), INFERENCE_CUDA_STAGE_LAUNCH);
    if (!failure.ok()) return failure;
    const D512Arm arm = d128_fa2_arm<kWarps, kG, IsQ8, FastSignedF16, Paged>(device);
    if (arm.err != cudaSuccess) {
        failure.record(arm.err, INFERENCE_CUDA_STAGE_LAUNCH);
        if (cudaPeekAtLastError() == arm.err) (void)cudaGetLastError();
        return failure;
    }
    if (!arm.ok) return failure;
    const int q_tiles = (k.m + kQTile - 1) / kQTile;
    constexpr int kCells = ((kWarps * 16) / kG) / kQTile;
    const int blk_x = (q_tiles + kCells - 1) / kCells;
    constexpr int kSmem = kWarps * 16 * kD128 * 2 + 2 * kD128PlaneBytes;
    if constexpr (kG == 8) {
        attn_prefill_part_fa2_d128_g8_k<kWarps, kG, IsQ8, FastSignedF16, Paged>
            <<<dim3(blk_x, k.n_kv_head, k.mode == 1 ? 1 : k.max_splits), kWarps * 32, kSmem,
               (cudaStream_t)stream>>>(k, views);
    } else if constexpr (kG == 4 || kG == 2) {
        attn_prefill_part_fa2_d128_gn_k<kWarps, kG, IsQ8, FastSignedF16, Paged>
            <<<dim3(blk_x, k.n_kv_head, k.mode == 1 ? 1 : k.max_splits), kWarps * 32, kSmem,
               (cudaStream_t)stream>>>(k, views);
    } else {
        attn_prefill_part_fa2_d128_k<kWarps, kG, IsQ8, FastSignedF16, Paged>
            <<<dim3(blk_x, k.n_kv_head, k.mode == 1 ? 1 : k.max_splits), kWarps * 32, kSmem,
               (cudaStream_t)stream>>>(k, views);
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    launched = failure.ok();
    return failure;
}

enum class D128G16Mode { Auto, Sub8, Fa2_8W, Fa2_16W };

static bool ascii_ieq(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a + ('a' - 'A')) : *a;
        const char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b + ('a' - 'A')) : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static D128G16Mode parse_d128_g16_mode(const char *v) {
    if (!v || !*v) return D128G16Mode::Auto;
    if (ascii_ieq(v, "0") || ascii_ieq(v, "false") || ascii_ieq(v, "off") ||
        ascii_ieq(v, "no") || ascii_ieq(v, "sub8")) {
        return D128G16Mode::Sub8;
    }
    if (ascii_ieq(v, "fa2_8w")) return D128G16Mode::Fa2_8W;
    if (ascii_ieq(v, "fa2_16w")) return D128G16Mode::Fa2_16W;
    return D128G16Mode::Auto;
}

static D128G16Mode d128_g16_mode() {
    static const D128G16Mode mode =
        parse_d128_g16_mode(std::getenv("FIFI_CUDA_ATTN_PREFILL_D128_G16"));
    return mode;
}

/* Replaced by the shared helper above valid(). */

static Failure enqueue_f16_d128_g16(const Args &k, void *stream) {
    const D128G16Mode mode = d128_g16_mode();
    if (mode == D128G16Mode::Sub8) return enqueue_typed<128, 16>(k, stream);
    Failure failure;
    bool launched = false;
    const inference_cuda_attn_kv_pair empty_views = {};
    if (k.mode != 2) {
        if (mode == D128G16Mode::Fa2_8W || mode == D128G16Mode::Auto) {
            failure = launch_d128_fa2_part<8, 16, false, false>(k, empty_views, stream, launched);
            if (!failure.ok()) return failure;
        }
        if (!launched && (mode == D128G16Mode::Fa2_16W || mode == D128G16Mode::Auto)) {
            failure = launch_d128_fa2_part<16, 16, false, false>(k, empty_views, stream, launched);
            if (!failure.ok()) return failure;
        }
        if (!launched) return enqueue_typed<128, 16>(k, stream);
    }
    if (failure.ok() && k.mode != 1) {
        attn_prefill_combine_k<128, 16>
            <<<dim3(k.n_head, k.m), 128, 0, (cudaStream_t)stream>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

template <int kG, bool Paged = false>
static Failure enqueue_q8_d128_fa2_impl(const Args &k, inference_cuda_attn_kv_pair views,
                                        void *stream) {
    const D128G16Mode mode = d128_g16_mode();
    if constexpr (!Paged) {
        if (mode == D128G16Mode::Sub8) return enqueue_q8<128>(k, views, stream);
    }
    Failure failure;
    bool launched = false;
    const bool fast_f16 = views.k.q8_signed == 1 && views.v.q8_signed == 1 &&
                          views.k.scale_dtype == 0 && views.v.scale_dtype == 0;
    if (k.mode != 2) {
        if constexpr (kG == 16) {
            if constexpr (!Paged) {
                if (mode == D128G16Mode::Fa2_8W || mode == D128G16Mode::Auto) {
                    failure = fast_f16
                                  ? launch_d128_fa2_part<8, 16, true, true, false>(k, views, stream,
                                                                                   launched)
                                  : launch_d128_fa2_part<8, 16, true, false, false>(k, views, stream,
                                                                                    launched);
                    if (!failure.ok()) return failure;
                }
            }
            if (!launched && (mode == D128G16Mode::Fa2_16W || mode == D128G16Mode::Auto || Paged)) {
                failure =
                    fast_f16
                        ? launch_d128_fa2_part<16, 16, true, true, Paged>(k, views, stream,
                                                                          launched)
                        : launch_d128_fa2_part<16, 16, true, false, Paged>(k, views, stream,
                                                                           launched);
                if (!failure.ok()) return failure;
            }
        } else {
            failure =
                fast_f16
                    ? launch_d128_fa2_part<8, kG, true, true, Paged>(k, views, stream, launched)
                    : launch_d128_fa2_part<8, kG, true, false, Paged>(k, views, stream, launched);
            if (!failure.ok()) return failure;
        }
        if (!launched) {
            if constexpr (Paged) {
                failure.err = static_cast<cudaError_t>(INFERENCE_CUDA_INVALID_ARGUMENT);
                failure.stage = INFERENCE_CUDA_STAGE_LAUNCH;
                return failure;
            }
            return enqueue_q8<128>(k, views, stream);
        }
    }
    if (failure.ok() && k.mode != 1 && k.mode != 4) {
        attn_prefill_combine_k<128, kG>
            <<<dim3(k.n_head, k.m), 128, 0, (cudaStream_t)stream>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

template <int kG>
static Failure enqueue_q8_d128_fa2(const Args &k, inference_cuda_attn_kv_pair views,
                                   void *stream) {
    if (k.block_table != NULL) return enqueue_q8_d128_fa2_impl<kG, true>(k, views, stream);
    return enqueue_q8_d128_fa2_impl<kG, false>(k, views, stream);
}

Failure enqueue(const Args &k, void *stream, const inference_cuda_attn_kv_pair *views) {
    if (views != NULL) {
        if (k.head_dim == kD512) return enqueue_q8_d512(k, *views, stream);
        if (k.head_dim == 64) return enqueue_q8<64>(k, *views, stream);
        if (k.head_dim == 128) {
            if (q8_d128_fa2_views(*views, k)) {
                if (k.n_head == 16 * k.n_kv_head) return enqueue_q8_d128_fa2<16>(k, *views, stream);
                if (k.n_head == 8 * k.n_kv_head) return enqueue_q8_d128_fa2<8>(k, *views, stream);
                if (k.n_head == 4 * k.n_kv_head) return enqueue_q8_d128_fa2<4>(k, *views, stream);
                return enqueue_q8_d128_fa2<2>(k, *views, stream);
            }
            if (k.block_table != NULL) {
                Failure f;
                f.err = static_cast<cudaError_t>(INFERENCE_CUDA_INVALID_ARGUMENT);
                f.stage = INFERENCE_CUDA_STAGE_LAUNCH;
                return f;
            }
            return enqueue_q8<128>(k, *views, stream);
        }
        if (q8_d256_dsplit_views(*views, k)) {
            return k.n_head == 4 * k.n_kv_head ? enqueue_q8_d256_dsplit<4>(k, *views, stream)
                                               : enqueue_q8_d256_dsplit<kGroup>(k, *views, stream);
        }
        return enqueue_q8<256>(k, *views, stream);
    }
    if (k.head_dim == 128) {
        if (k.n_head == k.n_kv_head) return enqueue_typed<128, 1>(k, stream);
        if (k.n_head == 16 * k.n_kv_head) return enqueue_f16_d128_g16(k, stream);
        return enqueue_typed<128, 8>(k, stream);
    }
    if (k.n_head == k.n_kv_head) return enqueue_typed<256, 1>(k, stream);
    return k.n_head == 4 * k.n_kv_head ? enqueue_typed<256, 4>(k, stream)
                                       : enqueue_typed<256, 8>(k, stream);
}

Failure enqueue_merge(const Args &k, int dst_slot, int src_slot, void *stream) {
    Failure f;
    const dim3 grid(k.n_head, k.m);
    const int threads = k.head_dim < 128 ? 128 : k.head_dim;
    switch (k.head_dim) {
        case 64:
            attn_prefill_merge_k<64><<<grid, threads, 0, (cudaStream_t)stream>>>(
                k, dst_slot, src_slot);
            break;
        case 128:
            attn_prefill_merge_k<128><<<grid, threads, 0, (cudaStream_t)stream>>>(
                k, dst_slot, src_slot);
            break;
        case 256:
            attn_prefill_merge_k<256><<<grid, threads, 0, (cudaStream_t)stream>>>(
                k, dst_slot, src_slot);
            break;
        case kD512:
            attn_prefill_merge_k<kD512><<<grid, threads, 0, (cudaStream_t)stream>>>(
                k, dst_slot, src_slot);
            break;
        default:
            f.record(cudaErrorInvalidValue, INFERENCE_CUDA_STAGE_LAUNCH);
            return f;
    }
    f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return f;
}

}  // namespace

/* Floats of `part` for the rule above; the Rust side pins the same numbers
 * (cpf_attn_part_bytes). */
extern "C" size_t inference_cuda_attn_prefill_part_floats(int m, int n_kv_head, int head_dim,
                                                          int max_splits, int group) {
    if (m < 1 || m > kMaxGridY || n_kv_head < 1 || n_kv_head > 64 ||
        (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != kD512) || group < 1 ||
        max_splits < 1 || max_splits > kMaxSplits)
        return 0;
    size_t floats = (size_t)((m + kQTile - 1) / kQTile);
    const size_t factors[] = {kQTile, (size_t)n_kv_head, (size_t)max_splits,
                              (size_t)group, (size_t)(2 + head_dim)};
    for (size_t factor : factors) {
        if (floats > SIZE_MAX / factor) return 0;
        floats *= factor;
    }
    return floats;
}

extern "C" int inference_cuda_attn_prefill_launch(const inference_cuda_attn_prefill_args *a,
                                                  void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(a)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args k = to_args(a);
        const Failure failure = enqueue(k, stream, a->kv_views);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_prefill_paged_launch(
    const inference_cuda_attn_prefill_args *a, const inference_cuda_attn_block_table *paged,
    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (paged == NULL || !valid(a, false, paged)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Args k = to_args(a);
        k.block_table = paged->block_table;
        k.max_blocks = paged->max_blocks;
        k.block_tokens = paged->block_tokens;
        const Failure failure = enqueue(k, stream, a->kv_views);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_prefill_cascade_prefix_paged_launch(
    const inference_cuda_attn_prefill_args *a, const inference_cuda_attn_block_table *paged,
    int shared_prefix_tokens, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (a == NULL || paged == NULL || stream == NULL || shared_prefix_tokens < 128 ||
            (shared_prefix_tokens % 128) != 0 || a->window != 0 || a->ring != 0 ||
            a->kv_mode != INFERENCE_CUDA_PREFILL_KV_VIEW || a->kv_views == NULL ||
            paged->block_tokens != 128 ||
            (long long)shared_prefix_tokens > (long long)paged->max_blocks * paged->block_tokens) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        // Validate non-bound fields via valid() with p0 clamped inside the paged prefix.
        inference_cuda_attn_prefill_args v = *a;
        v.p0 = 0;
        if (v.m > shared_prefix_tokens || !valid(&v, false, paged)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const bool is_d256_g8 = v.head_dim == kHeadDim && v.n_head == kGroup * v.n_kv_head;
        const bool is_d128_g =
            v.head_dim == kD128 &&
            (v.n_head == 4 * v.n_kv_head || v.n_head == 8 * v.n_kv_head ||
             v.n_head == 16 * v.n_kv_head);
        if (!(is_d256_g8 || is_d128_g)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const inference_cuda_attn_kv_pair &views = *a->kv_views;
        if (views.k.q8_signed != 1 || views.v.q8_signed != 1 || views.k.scale_dtype != 0 ||
            views.v.scale_dtype != 0 ||
            (is_d256_g8 ? !q8_d256_dsplit_views(views, to_args(&v))
                        : !q8_d128_fa2_views(views, to_args(&v)))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Args k = to_args(a);
        k.block_table = paged->block_table;
        k.max_blocks = paged->max_blocks;
        k.block_tokens = paged->block_tokens;
        k.p0 = shared_prefix_tokens;
        k.mode = 4;
        Failure failure;
        if (is_d256_g8) {
            failure = enqueue_q8_d256_dsplit_impl<kGroup, true>(k, views, stream);
        } else if (k.n_head == 16 * k.n_kv_head) {
            failure = enqueue_q8_d128_fa2_impl<16, true>(k, views, stream);
        } else if (k.n_head == 8 * k.n_kv_head) {
            failure = enqueue_q8_d128_fa2_impl<8, true>(k, views, stream);
        } else {
            failure = enqueue_q8_d128_fa2_impl<4, true>(k, views, stream);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

static bool valid_segmented(const inference_cuda_attn_prefill_args *a, void *stream) {
    return stream != nullptr && valid(a, true) &&
           inference_cuda_attn_prefill_part_floats(a->m, a->n_kv_head, a->head_dim,
                                                  a->max_splits, a->n_head / a->n_kv_head) <=
               (64u << 20) / sizeof(float);
}

extern "C" int inference_cuda_attn_prefill_part_launch(
    const inference_cuda_attn_prefill_args *a, int key_origin, int key_rows, int part_index,
    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_segmented(a, stream) || key_origin < 0 || key_rows <= 0 ||
            key_rows > a->cache_rows ||
            (long long)key_origin + key_rows > (long long)a->p0 + a->m ||
            part_index < 0 || part_index >= a->max_splits)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        Args k = to_args(a);
        k.mode = 1;
        k.key_origin = key_origin;
        k.key_rows = key_rows;
        k.part_index = part_index;
        const Failure failure = enqueue(k, stream, a->kv_views);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_prefill_combine_launch(
    const inference_cuda_attn_prefill_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_segmented(a, stream)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Args k = to_args(a);
        k.mode = 2;
        const Failure failure = enqueue(k, stream, a->kv_views);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_prefill_merge_launch(
    const inference_cuda_attn_prefill_args *a, int dst_slot, int src_slot, void *stream,
    int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_segmented(a, stream) || dst_slot < 0 || dst_slot >= a->max_splits ||
            src_slot < 0 || src_slot >= a->max_splits || dst_slot == src_slot)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        Args k = to_args(a);
        k.mode = 3;
        const Failure failure = enqueue_merge(k, dst_slot, src_slot, stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

#ifdef INFERENCE_CUDA_FAULT_QUALIFICATION
extern "C" int inference_cuda_attn_prefill_fault_bad_bounds_launch(
    const inference_cuda_attn_prefill_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        /* Every rule except the p0 bound holds (m clamped to 1 so the shape rules stay
         * satisfiable); only the bound is violated, by force. The kernels' device re-checks
         * (no partial, NaN out, mask 8) are the code under test. */
        if (!valid_sans_bounds(a)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Args k = to_args(a);
        k.p0 = -1;  // Invalid for both linear and absolute ring positions.
        const Failure failure = enqueue(k, stream, a->kv_views);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
#endif
#ifdef INFERENCE_CUDA_Q8_REFERENCE
/* Same-ELF fixture entry: the OLD-path baseline. The per-warp hoist is gone, so the reference arm
 * IS the default production enqueue — identical admission, identical kernels. Kept as a separate
 * symbol so the fixture's arm routing and receipts stay stable. */
extern "C" int inference_cuda_attn_prefill_q8_reference_launch(
    const inference_cuda_attn_prefill_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(a) || a->kv_views == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args k = to_args(a);
        const Failure failure = enqueue(k, stream, a->kv_views);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
#endif
#ifdef INFERENCE_CUDA_Q8_REFERENCE
/* Same-ELF fixture entry: drives the tiled enqueue for tests on the shapes the
 * production route predicate accepts (head_dim 128, both planes' group_size 32,
 * G <= 8), so a fixture run can never silently measure the old kernel under a
 * tiled label. Fixture builds only; production traffic goes through the route
 * entry below. */
extern "C" int inference_cuda_attn_prefill_q8_tiled_launch(
    const inference_cuda_attn_prefill_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(a) || a->kv_views == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args k = to_args(a);
        const inference_cuda_attn_kv_pair &views = *a->kv_views;
        if (k.head_dim != 128 || k.mode != 0 || k.n_head / k.n_kv_head > 8 ||
            views.k.storage != INFERENCE_CUDA_ATTN_STORAGE_Q8_AFFINE ||
            views.v.storage != INFERENCE_CUDA_ATTN_STORAGE_Q8_AFFINE ||
            views.k.group_size != 32 || views.v.group_size != 32) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;  // refuse silently-degraded routing
        }
        const Failure failure = enqueue_q8_tiled<128>(k, views, stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
#endif
/* Whether the calling thread's current device can run the head_dim 512 part kernel (see
 * d512_arm); a pure query that launches nothing, so the wrapper can refuse before any call. */
extern "C" int inference_cuda_attn_prefill_d512_supported(int *out_supported) {
    try {
        if (out_supported == NULL) return INFERENCE_CUDA_INVALID_ARGUMENT;
        *out_supported = 0;
        int device = -1;
        cudaError_t err = cudaGetDevice(&device);
        if (err == cudaSuccess) {
            const D512Arm arm = d512_arm(device);
            err = arm.err;
            if (err == cudaSuccess) *out_supported = arm.ok ? 1 : 0;
        }
        (void)cudaGetLastError();
        return (int)err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_prefill_d128_paged_supported(int group, int fast_signed_f16,
                                                                int *out_supported) {
    try {
        if (out_supported == NULL ||
            (group != 2 && group != 4 && group != 8 && group != 16) ||
            (fast_signed_f16 != 0 && fast_signed_f16 != 1))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        *out_supported = 0;
        int device = -1;
        cudaError_t err = cudaGetDevice(&device);
        if (err == cudaSuccess) {
            D512Arm arm = {false, cudaSuccess};
            if (group == 16) {
                arm = fast_signed_f16 ? d128_fa2_arm<16, 16, true, true, true>(device)
                                      : d128_fa2_arm<16, 16, true, false, true>(device);
            } else if (group == 8) {
                arm = fast_signed_f16 ? d128_fa2_arm<8, 8, true, true, true>(device)
                                      : d128_fa2_arm<8, 8, true, false, true>(device);
            } else if (group == 4) {
                arm = fast_signed_f16 ? d128_fa2_arm<8, 4, true, true, true>(device)
                                      : d128_fa2_arm<8, 4, true, false, true>(device);
            } else {
                arm = fast_signed_f16 ? d128_fa2_arm<8, 2, true, true, true>(device)
                                      : d128_fa2_arm<8, 2, true, false, true>(device);
            }
            err = arm.err;
            if (err == cudaSuccess) *out_supported = arm.ok ? 1 : 0;
        }
        (void)cudaGetLastError();
        return (int)err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_prefill_q8_d256_supported(int *out_supported) {
    try {
        if (out_supported == NULL) return INFERENCE_CUDA_INVALID_ARGUMENT;
        *out_supported = 0;
        int device = -1;
        cudaError_t err = cudaGetDevice(&device);
        if (err == cudaSuccess) {
            const D512Arm arm = q8_d256_arm<kGroup>(device);
            err = arm.err;
            if (err == cudaSuccess) *out_supported = arm.ok ? 1 : 0;
        }
        (void)cudaGetLastError();
        return (int)err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_prefill_q8_d256_fa2_paged_supported(int *out_supported) {
    try {
        if (out_supported == NULL) return INFERENCE_CUDA_INVALID_ARGUMENT;
        *out_supported = 0;
        int device = -1;
        cudaError_t err = cudaGetDevice(&device);
        if (err == cudaSuccess) {
            const D512Arm arm = q8_d256_arm<kGroup, true>(device);
            err = arm.err;
            if (err == cudaSuccess && arm.ok) {
                const D512Arm fa2 = q8_d256_fa2_arm<true>(device);
                err = fa2.err;
                if (err == cudaSuccess) *out_supported = fa2.ok ? 1 : 0;
            }
        }
        (void)cudaGetLastError();
        return (int)err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

/* Whether the calling thread's current device serves the F16 head_dim 256 kernels at a group of
 * 4 (16 query heads over 4 kv heads): enqueue_typed refuses group 4 where the arm is the SIMT
 * kernel (PTX below sm_80, the Xavier), which was validated for group 8 only. Launches nothing;
 * the answer is the one enqueue_typed<256, 4> acts on. */
extern "C" int inference_cuda_attn_prefill_f16_group4_supported(int *out_supported) {
    try {
        if (out_supported == NULL) return INFERENCE_CUDA_INVALID_ARGUMENT;
        *out_supported = 0;
        int device = -1;
        cudaError_t err = cudaGetDevice(&device);
        if (err == cudaSuccess) {
            const PartArm arm = arm_part_for_device<256, 4>(device);
            err = arm.err;
            if (err == cudaSuccess) *out_supported = arm.dsplit ? 1 : 0;
        }
        (void)cudaGetLastError();
        return (int)err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

/* Null-tolerant writer for the route report (mirrors report_stage in device.h). */
static inline void report_route(int *out_route, int route) {
    if (out_route != NULL) {
        *out_route = route;
    }
}
/* Production route entry: the Rust side reads
 * FIFI_FLINT_CUDA_Q8_TILED once and passes use_tiled; use_tiled = 0 keeps the default
 * enqueue exactly as before (this entry then differs from the plain launch only by the
 * out_route report). The predicate mirrors the fixture entry's refusal above; a reject
 * falls back to the default enqueue and reports out_route = 2 so the Rust side counts
 * fallbacks. out_route: 0 = default old path, 1 = tiled kernel, 2 = predicate fallback. */
extern "C" int inference_cuda_attn_prefill_q8_tiled_route(
    const inference_cuda_attn_prefill_args *a, void *stream, int *out_stage,
    int use_tiled, int *out_route) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        report_route(out_route, 0);
        if (!valid(a)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args k = to_args(a);
        /* Full-execution calls (single-row prefill rows included) are the route's
         * targets; segmented-part launches reach the device through a different
         * entry and never this one. Sink logits need no guard here: the combine
         * kernel folds them and the tiled path shares it. */
        const bool predicate = a->kv_views != NULL && k.head_dim == 128 &&
                               k.n_head / k.n_kv_head <= 8;
        if (use_tiled && predicate) {
            const inference_cuda_attn_kv_pair &views = *a->kv_views;
            if (views.k.storage == INFERENCE_CUDA_ATTN_STORAGE_Q8_AFFINE &&
                views.v.storage == INFERENCE_CUDA_ATTN_STORAGE_Q8_AFFINE &&
                views.k.group_size == 32 && views.v.group_size == 32) {
                report_route(out_route, 1);
                const Failure failure = enqueue_q8_tiled<128>(k, views, stream);
                report_stage(out_stage, failure.stage);
                return (int)failure.err;
            }
        }
        if (use_tiled && k.head_dim != kD512) {
            report_route(out_route, 2);  // predicate reject: old kernel + counted fallback
            static const bool logged = [] {
                fprintf(stderr,
                        "inference: FIFI_FLINT_CUDA_Q8_TILED: shape rejected by the tiled "
                        "route predicate; serving the legacy q8 kernel\n");
                return true;
            }();
            (void)logged;
        }
        const Failure failure = enqueue(k, stream, a->kv_views);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_prefill_d128_g16_probe(
    int mode, int *out_regs, size_t *out_local_bytes, size_t *out_smem_bytes,
    int *out_blocks_per_sm, int *out_supported) {
    try {
        if (!out_regs || !out_local_bytes || !out_smem_bytes || !out_blocks_per_sm ||
            !out_supported)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        int device = -1, limit = 0, dev_threads = 0;
        cudaError_t err = cudaGetDevice(&device);
        if (err == cudaSuccess)
            err = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        if (err == cudaSuccess)
            err = cudaDeviceGetAttribute(&dev_threads, cudaDevAttrMaxThreadsPerBlock, device);
        if (err != cudaSuccess) return (int)err;

        cudaFuncAttributes attr = {};
        int threads = 0, smem = 0, blocks = 0;
        bool ok = false;
        auto probe_fn = [&](auto fn, int req_threads, int req_smem, bool check_local) {
            cudaError_t e = cudaFuncGetAttributes(&attr, fn);
            if (e != cudaSuccess) return e;
            ok = attn_prefill_plan::fits_threads(dev_threads, attr.maxThreadsPerBlock, req_threads) &&
                 attn_prefill_plan::fits(limit > 0 ? size_t(limit) : 0, attr.sharedSizeBytes,
                                         size_t(req_smem)) &&
                 attr.ptxVersion >= 80 && (!check_local || attr.localSizeBytes == 0);
            if (ok) {
                e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, req_smem);
                if (e != cudaSuccess) return e;
                e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, req_threads,
                                                                  size_t(req_smem));
                if (e != cudaSuccess) return e;
            }
            threads = req_threads;
            smem = req_smem;
            return cudaSuccess;
        };

        switch (mode) {
            case 0: {
                const PartArm arm = arm_part<128, 16>(device);
                if (arm.err != cudaSuccess) return (int)arm.err;
                err = cudaFuncGetAttributes(&attr, arm.kernel);
                if (err != cudaSuccess) return (int)err;
                threads = arm.threads;
                smem = arm.bytes;
                ok = arm.dsplit;
                err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, arm.kernel, threads,
                                                                    size_t(smem));
                break;
            }
            case 1:
                err = probe_fn(attn_prefill_part_fa2_d128_k<8, 16, false, false>, 256,
                               8 * 16 * kD128 * 2 + 2 * kD128PlaneBytes, true);
                break;
            case 2:
                err = probe_fn(attn_prefill_part_fa2_d128_k<16, 16, false, false>, 512,
                               16 * 16 * kD128 * 2 + 2 * kD128PlaneBytes, true);
                break;
            case 3:
                err = probe_fn(attn_prefill_part_fa2_d128_k<8, 16, true, true>, 256,
                               8 * 16 * kD128 * 2 + 2 * kD128PlaneBytes, true);
                break;
            case 4:
                err = probe_fn(attn_prefill_part_fa2_d128_k<16, 16, true, true>, 512,
                               16 * 16 * kD128 * 2 + 2 * kD128PlaneBytes, true);
                break;
            default:
                return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (err != cudaSuccess) return (int)err;
        (void)threads;
        *out_regs = attr.numRegs;
        *out_local_bytes = attr.localSizeBytes;
        *out_smem_bytes = size_t(smem);
        *out_blocks_per_sm = blocks;
        *out_supported = ok ? 1 : 0;
        return 0;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_prefill_d128_g16_launch_mode(
    const inference_cuda_attn_prefill_args *a, int mode, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(a)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        const Args k = to_args(a);
        if (k.head_dim != kD128 || k.n_head != 16 * k.n_kv_head)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        if (a->kv_views != NULL) {
            const inference_cuda_attn_kv_pair &views = *a->kv_views;
            if (!q8_d128_fa2_views(views, k)) return INFERENCE_CUDA_INVALID_ARGUMENT;
            const bool fast_f16 = views.k.q8_signed == 1 && views.v.q8_signed == 1 &&
                                  views.k.scale_dtype == 0 && views.v.scale_dtype == 0;
            bool launched = false;
            if (mode == 0) {
                failure = enqueue_q8<128>(k, views, stream);
            } else {
                if (k.mode != 2) {
                    if (mode == 1) {
                        failure = fast_f16
                                      ? launch_d128_fa2_part<8, 16, true, true>(k, views, stream,
                                                                                launched)
                                      : launch_d128_fa2_part<8, 16, true, false>(k, views, stream,
                                                                                 launched);
                    } else if (mode == 2) {
                        failure = fast_f16
                                      ? launch_d128_fa2_part<16, 16, true, true>(k, views, stream,
                                                                                 launched)
                                      : launch_d128_fa2_part<16, 16, true, false>(k, views, stream,
                                                                                  launched);
                    } else {
                        return INFERENCE_CUDA_INVALID_ARGUMENT;
                    }
                    if (!failure.ok()) {
                        report_stage(out_stage, failure.stage);
                        return (int)failure.err;
                    }
                    if (!launched) return (int)cudaErrorInvalidConfiguration;
                }
                if (failure.ok() && k.mode != 1) {
                    attn_prefill_combine_k<128, 16>
                        <<<dim3(k.n_head, k.m), 128, 0, (cudaStream_t)stream>>>(k);
                    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
                }
            }
        } else {
            const inference_cuda_attn_kv_pair empty_views = {};
            bool launched = false;
            if (mode == 0) {
                failure = enqueue_typed<128, 16>(k, stream);
            } else {
                if (k.mode != 2) {
                    if (mode == 1) {
                        failure = launch_d128_fa2_part<8, 16, false, false>(k, empty_views, stream,
                                                                            launched);
                    } else if (mode == 2) {
                        failure = launch_d128_fa2_part<16, 16, false, false>(k, empty_views, stream,
                                                                             launched);
                    } else {
                        return INFERENCE_CUDA_INVALID_ARGUMENT;
                    }
                    if (!failure.ok()) {
                        report_stage(out_stage, failure.stage);
                        return (int)failure.err;
                    }
                    if (!launched) return (int)cudaErrorInvalidConfiguration;
                }
                if (failure.ok() && k.mode != 1) {
                    attn_prefill_combine_k<128, 16>
                        <<<dim3(k.n_head, k.m), 128, 0, (cudaStream_t)stream>>>(k);
                    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
                }
            }
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
