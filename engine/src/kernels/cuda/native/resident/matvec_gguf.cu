/*
 * The in-house GGUF decode matvec for the codebook and 2-bit types (see matvec_gguf.h and
 * gguf_decode.cuh). No vendored includes: the weights are the file's own blocks, the
 * activation is the shared quantize_q8_1 output (36 bytes per 32 values: fp16 d, fp16 s,
 * 32 int8 quants; s is unused here), the dot products are __dp4a over int8 and the scales
 * apply in f32.
 *
 * Mapping. One warp owns one weight row; lane i of step t owns the 32-value window
 * 32 * t + i of the row, so a warp covers 1024 weights per step and every lane decodes
 * and dots one window. The CTA is eight warps and persistent: it walks rows with a stride
 * of the whole grid, staging once at the start
 *   - the type's lookup table (if any), copied from the by-value kernel argument to shared
 *     memory, each thread moving a few 16-byte chunks, and
 *   - the activation windows of every column, re-laid out so one lane reads its window with
 *     two 16-byte shared loads and a 4-byte one without bank conflicts: the 32 int8 quants
 *     at a 48-byte stride and the f32 scale in its own array.
 * When the staged activation would pass the 48 KiB static shared limit the kernel reads the
 * q8_1 blocks from global memory instead (same arithmetic).
 *
 * The step loop is unrolled by two with both windows' global loads issued before either is
 * decoded, so a warp keeps two windows of weights in flight.
 *
 * The exact f32 entries (inference_cuda_matvec_gguf_f32_launch and its expert twin) run the
 * same row walk over the same weights with an unquantized activation: every product is the
 * decoded weight of window_value times the f32 activation in one fused multiply-add. A
 * kernel's activation policy (Q8Act or F32Act) supplies the rows, so the mapping, the expert
 * id contract and the gate fusion each exist once.
 *
 * Every exported function has C linkage, takes and returns C types only, and wraps its body
 * in try/catch, like matvec_q.cu.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

#include "abi.h"
#include "device.h"
#include "resident/gguf_decode.cuh"
#include "resident/matvec_common.cuh"
#include "resident/matvec_gguf.h"
#include "resident/step_params.h"  // INFERENCE_CUDA_STATUS_INVALID_STEP_STATE

namespace {

using namespace gguf;

const int kWarps = 8;
const int kSmallWarps = 4;
const int kThreads = kWarps * 32;
const int kXBlock = 36;       /* bytes per q8_1 block of 32 values */
const int kXQuantStride = 48; /* shared bytes per window of 32 int8 quants */
const int kXWindowSmem = kXQuantStride + 4; /* quants plus the f32 scale */
const int kXF32Stride = 36;   /* shared floats per f32 window (32 + 4 pad: 0 LDS.128 bank conflicts) */
const int kMaxSmem = 48 * 1024;
const int kMaxF32Smem = kMaxSmem; /* covers up to k=10,240 single-column staged f32 rows */
const size_t kMaxF32OptinSmem = 96u * 1024u;
const int kMaxCols = 8;
const int kMaxUsed = 32;
const int kCtasPerSm = 4;

template <class T, class Act, int TagA, int TagB>
struct MatvecCarveoutTag {};

/* Wait-free 4-way per-(kernel, device, smem, carveout_configured) occupancy cache so decode avoids
 * repeated cudaOccupancyMaxActiveBlocksPerMultiprocessor driver queries across alternating widths. */
template <class T, class Act, int TagA, int TagB, typename Kernel>
inline int ctas_per_sm(Kernel kernel, int threads, size_t smem, void *stream) {
    const int dev = current_cuda_device();
    const bool max_shared =
        (smem > 16384) && prefer_max_shared_carveout<MatvecCarveoutTag<T, Act, TagA, TagB>>(
                              kernel, stream, dev, kMaxF32OptinSmem);
    constexpr size_t ways = 4;
    static std::atomic<uint64_t> cache[32][ways]{};
    const uint64_t tag = (1ULL << 63) | ((uint64_t)smem << 8) | (max_shared ? 0x80ULL : 0ULL);
    const bool cacheable = dev >= 0 && dev < 32 && smem < ((size_t)1 << 40);
    if (cacheable) {
        for (size_t i = 0; i < ways; ++i) {
            const uint64_t entry = cache[dev][i].load(std::memory_order_acquire);
            if ((entry & ~0x7fULL) == tag) {
                return (int)(entry & 0x7fULL);
            }
        }
    }
    int max_blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, kernel, threads, smem) !=
            cudaSuccess ||
        max_blocks < 1) {
        (void)cudaGetLastError();
        return kCtasPerSm;
    }
    const int clamped = max_blocks < kCtasPerSm ? kCtasPerSm : (max_blocks > 6 ? 6 : max_blocks);
    if (cacheable) {
        const uint64_t packed = tag | (uint64_t)clamped;
        for (size_t i = 0; i < ways; ++i) {
            uint64_t expected = 0;
            if (cache[dev][i].compare_exchange_strong(expected, packed, std::memory_order_acq_rel) ||
                (expected & ~0x7fULL) == tag) {
                cache[dev][i].store(packed, std::memory_order_release);
                return clamped;
            }
        }
        static std::atomic<uint32_t> rr[32]{};
        const size_t way = rr[dev].fetch_add(1u, std::memory_order_relaxed) % ways;
        cache[dev][way].store(packed, std::memory_order_release);
    }
    return clamped;
}

/* Shared bytes of one staged activation column of nwin windows (nwin rounded up to 4 so every
 * array stays 16-byte aligned). */
__host__ __device__ inline int staged_windows(int nwin) { return (nwin + 3) & ~3; }

/* Copies one activation column of q8_1 blocks to the shared layout: the f32 scales first
 * (nwp of them), then the 48-byte-stride quant windows. Consecutive threads copy consecutive
 * words of the row, so the global loads coalesce. */
template <int BlockThreads = kThreads>
__device__ __forceinline__ void stage_x_column(const unsigned char *x, int nwin, int nwp,
                                               unsigned char *sm) {
    const unsigned *src = reinterpret_cast<const unsigned *>(x);
    float *scales = reinterpret_cast<float *>(sm);
    unsigned char *quants = sm + 4 * nwp;
    for (int i = (int)threadIdx.x; i < nwin * 9; i += BlockThreads) {
        const int win = i / 9;
        const int word = i - win * 9;
        const unsigned v = src[i];
        if (word == 0) {
            scales[win] = __half2float(__ushort_as_half((unsigned short)(v & 0xFFFFu)));
        } else {
            *reinterpret_cast<unsigned *>(quants + win * kXQuantStride + 4 * (word - 1)) = v;
        }
    }
}

/* Where a lane finds the activation window of column c. */
template <bool Staged>
struct XRef {
    const unsigned char *base;
    size_t col_stride; /* bytes between columns */
    int nwp;

    __device__ __forceinline__ void load(int c, int win, int (&q)[8], float &d) const {
        const unsigned char *col = base + (size_t)c * col_stride;
        if (Staged) {
            d = reinterpret_cast<const float *>(col)[win];
            const int4 *p = reinterpret_cast<const int4 *>(col + 4 * nwp + win * kXQuantStride);
            const int4 a = p[0];
            const int4 b = p[1];
            q[0] = a.x;
            q[1] = a.y;
            q[2] = a.z;
            q[3] = a.w;
            q[4] = b.x;
            q[5] = b.y;
            q[6] = b.z;
            q[7] = b.w;
        } else {
            const unsigned char *blk = col + (size_t)win * kXBlock;
            d = rd_half(blk);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = *reinterpret_cast<const int *>(blk + 4 + 4 * i);
            }
        }
    }
};

/* Copies one f32 activation column into shared memory with 36-float window stride (144 B),
 * avoiding 32-way LDS.128 bank conflicts when 32 lanes read adjacent 32-float windows. */
template <int BlockThreads = kThreads>
__device__ __forceinline__ void stage_f32_column(const float *x, int nwin, unsigned char *sm) {
    const float4 *src = reinterpret_cast<const float4 *>(x);
    float4 *dst = reinterpret_cast<float4 *>(sm);
    const int vecs = nwin * 8;
    for (int i = (int)threadIdx.x; i < vecs; i += BlockThreads) {
        const int win = i >> 3;
        const int sub = i & 7;
        dst[win * 9 + sub] = src[i];
    }
}

/* The f32 activation rows: column c at base + c * col_floats, windows at stride 36 (staged) or
 * 32 (global). */
template <bool Staged>
struct XRefF32 {
    const float *base;
    size_t col_floats; /* floats between columns, a multiple of 4 */

    __device__ __forceinline__ const float *window(int c, int win) const {
        constexpr size_t stride = Staged ? (size_t)kXF32Stride : 32u;
        return base + (size_t)c * col_floats + (size_t)win * stride;
    }
};

/* How a kernel reaches its activation. Both policies give the windows per row (nwin) and
 * row j; stage copies a row into its shared area (a no-op for f32), ref is what the dot
 * products read. */
template <bool Staged>
struct Q8Act {
    static constexpr bool kStaged = Staged;
    const unsigned char *x;
    size_t x_row_bytes;
    int nwin;
    int nwp;

    /* q8_1 rows of k values, x_row_bytes apart. */
    static Q8Act of(const unsigned char *x, size_t x_row_bytes, int k) {
        return Q8Act{x, x_row_bytes, k / 32, staged_windows(k / 32)};
    }
    __device__ __forceinline__ const unsigned char *row(int j) const {
        return x + (size_t)j * x_row_bytes;
    }
    template <int BlockThreads = kThreads>
    __device__ __forceinline__ void stage(unsigned char *sm, int j, const unsigned char *r) const {
        if constexpr (Staged) {
            stage_x_column<BlockThreads>(r, nwin, nwp,
                                         sm + (size_t)j * (size_t)nwp * kXWindowSmem);
        }
    }
    /* The staged rows (column j at sm + j * stride) or the global row r. */
    __device__ __forceinline__ XRef<Staged> ref(const unsigned char *sm,
                                                const unsigned char *r) const {
        return XRef<Staged>{Staged ? sm : r,
                            Staged ? (size_t)nwp * kXWindowSmem : x_row_bytes, nwp};
    }
};

template <bool Staged>
struct F32Act {
    static constexpr bool kStaged = Staged;
    const float *x;
    int nwin;

    /* Packed f32 rows of k values. */
    static F32Act of(const float *x, int k) { return F32Act{x, k / 32}; }
    __device__ __forceinline__ const float *row(int j) const {
        return x + (size_t)j * (size_t)nwin * 32;
    }
    template <int BlockThreads = kThreads>
    __device__ __forceinline__ void stage(unsigned char *sm, int j, const float *r) const {
        if constexpr (Staged) {
            stage_f32_column<BlockThreads>(
                r, nwin, sm + (size_t)j * (size_t)nwin * kXF32Stride * sizeof(float));
        } else {
            (void)sm;
            (void)j;
            (void)r;
        }
    }
    __device__ __forceinline__ XRefF32<Staged> ref(const unsigned char *sm, const float *r) const {
        return XRefF32<Staged>{
            Staged ? reinterpret_cast<const float *>(sm) : r,
            Staged ? (size_t)nwin * kXF32Stride : (size_t)nwin * 32};
    }
};

/* Fold kHasAdd shifts (+/-0.125) into exact signed int8 weights 8*g +/- 1 in
 * {-9, -7, -1, +1, +7, +9} with scales * 0.125f, matching prefill gemm_q_codebook.cuh. */
__device__ __forceinline__ void fold_add_shift(Win &wn) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t d4 = (wn.a[l] < 0.0f) ? 0xFFFFFFFFu : 0x01010101u;
        const uint32_t w0 = (static_cast<uint32_t>(wn.w[2 * l]) << 3) & 0xF8F8F8F8u;
        const uint32_t w1 = (static_cast<uint32_t>(wn.w[2 * l + 1]) << 3) & 0xF8F8F8F8u;
        wn.w[2 * l] = static_cast<int>(__vadd4(w0, d4));
        wn.w[2 * l + 1] = static_cast<int>(__vadd4(w1, d4));
    }
    wn.s0 *= 0.125f;
    wn.s1 *= 0.125f;
}

/* Adds one decoded window's dot products against the first ncols columns into acc. */
template <class T, bool Staged, int MaxCols>
__device__ __forceinline__ void accumulate(const typename T::Raw &raw, int win,
                                           const XRef<Staged> &xr, int ncols,
                                           const uint32_t *tab, float (&acc)[MaxCols]) {
    Win wn;
    T::decode(raw, tab, wn);
    if constexpr (T::kHasAdd) {
        fold_add_shift(wn);
    }
#pragma unroll
    for (int c = 0; c < MaxCols; ++c) {
        if (MaxCols == 1 || c < ncols) {
            int q[8];
            float d;
            xr.load(c, win, q, d);
            int s0 = 0;
            int s1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s0 = __dp4a(wn.w[i], q[i], s0);
                s1 = __dp4a(wn.w[4 + i], q[4 + i], s1);
            }
            float t = fmaf(wn.s0, (float)s0, __fmul_rn(wn.s1, (float)s1));
            if constexpr (T::kHasMin) {
                /* Per-16-element offset forms (Q2_K, Q4_K, Q5_K): sums of the activation quants
                 * per group of eight (dp4a against ones), then m_h * sum_h. */
                int xs[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    xs[g] = __dp4a(0x01010101, q[2 * g + 1], __dp4a(0x01010101, q[2 * g], 0));
                }
                t -= fmaf(wn.m0, (float)(xs[0] + xs[1]), __fmul_rn(wn.m1, (float)(xs[2] + xs[3])));
            }
            acc[c] = fmaf(d, t, acc[c]);
        }
    }
}

/* The exact form for f32 activations: one fused multiply-add per value, the weight as
 * window_value gives it. A window's values go in four chunks of eight, so a lane issues its
 * activation loads two 16-byte words at a time. */
template <class T, bool Staged, int MaxCols>
__device__ __forceinline__ void accumulate(const typename T::Raw &raw, int win,
                                           const XRefF32<Staged> &xr, int ncols,
                                           const uint32_t *tab, float (&acc)[MaxCols]) {
    Win wn;
    T::decode(raw, tab, wn);
    if constexpr (Staged) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float w[8] = {window_value<T>(wn, 8 * h),     window_value<T>(wn, 8 * h + 1),
                                window_value<T>(wn, 8 * h + 2), window_value<T>(wn, 8 * h + 3),
                                window_value<T>(wn, 8 * h + 4), window_value<T>(wn, 8 * h + 5),
                                window_value<T>(wn, 8 * h + 6), window_value<T>(wn, 8 * h + 7)};
#pragma unroll
            for (int c = 0; c < MaxCols; ++c) {
                if (MaxCols == 1 || c < ncols) {
                    const float4 *p = reinterpret_cast<const float4 *>(xr.window(c, win) + 8 * h);
                    const float4 a = p[0];
                    const float4 b = p[1];
                    float t = acc[c];
                    t = fmaf(w[0], a.x, t);
                    t = fmaf(w[1], a.y, t);
                    t = fmaf(w[2], a.z, t);
                    t = fmaf(w[3], a.w, t);
                    t = fmaf(w[4], b.x, t);
                    t = fmaf(w[5], b.y, t);
                    t = fmaf(w[6], b.z, t);
                    t = fmaf(w[7], b.w, t);
                    acc[c] = t;
                }
            }
        }
    } else {
        const float *xv[MaxCols];
#pragma unroll
        for (int c = 0; c < MaxCols; ++c) {
            if (MaxCols == 1 || c < ncols) {
                xv[c] = xr.window(c, win);
            }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float4 a[MaxCols] = {};
            float4 b[MaxCols] = {};
#pragma unroll
            for (int c = 0; c < MaxCols; ++c) {
                if (MaxCols == 1 || c < ncols) {
                    const float4 *p = reinterpret_cast<const float4 *>(xv[c] + 8 * h);
                    a[c] = __ldg(p);
                    b[c] = __ldg(p + 1);
                }
            }
            const float w[8] = {window_value<T>(wn, 8 * h),     window_value<T>(wn, 8 * h + 1),
                                window_value<T>(wn, 8 * h + 2), window_value<T>(wn, 8 * h + 3),
                                window_value<T>(wn, 8 * h + 4), window_value<T>(wn, 8 * h + 5),
                                window_value<T>(wn, 8 * h + 6), window_value<T>(wn, 8 * h + 7)};
#pragma unroll
            for (int c = 0; c < MaxCols; ++c) {
                if (MaxCols == 1 || c < ncols) {
                    float t = acc[c];
                    t = fmaf(w[0], a[c].x, t);
                    t = fmaf(w[1], a[c].y, t);
                    t = fmaf(w[2], a[c].z, t);
                    t = fmaf(w[3], a[c].w, t);
                    t = fmaf(w[4], b[c].x, t);
                    t = fmaf(w[5], b[c].y, t);
                    t = fmaf(w[6], b[c].z, t);
                    t = fmaf(w[7], b[c].w, t);
                    acc[c] = t;
                }
            }
        }
    }
}

/* Shared single-pass up+gate window accumulation for fused SwiGLU (Q8Act): loads the staged
 * activation window once and accumulates both `up` and `gate` dot products in identical order. */
template <class T, bool Staged>
__device__ __forceinline__ void accumulate_pair(const typename T::Raw &raw_up,
                                                const typename T::Raw &raw_gate, int win,
                                                const XRef<Staged> &xr, const uint32_t *tab,
                                                float &acc_up, float &acc_gate) {
    int q[8];
    float d;
    xr.load(0, win, q, d);
    int xs[4];
    if constexpr (T::kHasMin) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            xs[g] = __dp4a(0x01010101, q[2 * g + 1], __dp4a(0x01010101, q[2 * g], 0));
        }
    }
    auto dot_one = [&](const typename T::Raw &raw, float &acc) {
        Win wn;
        T::decode(raw, tab, wn);
        if constexpr (T::kHasAdd) {
            fold_add_shift(wn);
        }
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0 = __dp4a(wn.w[i], q[i], s0);
            s1 = __dp4a(wn.w[4 + i], q[4 + i], s1);
        }
        float t = fmaf(wn.s0, (float)s0, __fmul_rn(wn.s1, (float)s1));
        if constexpr (T::kHasMin) {
            t -= fmaf(wn.m0, (float)(xs[0] + xs[1]), __fmul_rn(wn.m1, (float)(xs[2] + xs[3])));
        }
        acc = fmaf(d, t, acc);
    };
    dot_one(raw_up, acc_up);
    dot_one(raw_gate, acc_gate);
}

/* Shared single-pass up+gate window accumulation for fused SwiGLU (exact F32Act): loads each
 * 8-float activation chunk once from shared/global memory and dots both `up` and `gate` rows
 * in strictly identical order. */
template <class T, bool Staged>
__device__ __forceinline__ void accumulate_pair(const typename T::Raw &raw_up,
                                                const typename T::Raw &raw_gate, int win,
                                                const XRefF32<Staged> &xr, const uint32_t *tab,
                                                float &acc_up, float &acc_gate) {
    Win wn_up;
    T::decode(raw_up, tab, wn_up);
    Win wn_gate;
    T::decode(raw_gate, tab, wn_gate);
    const float *xv = xr.window(0, win);
    float tu = acc_up;
    float tg = acc_gate;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 *p = reinterpret_cast<const float4 *>(xv + 8 * h);
        float4 a, b;
        if constexpr (Staged) {
            a = p[0];
            b = p[1];
        } else {
            a = __ldg(p);
            b = __ldg(p + 1);
        }
        tu = fmaf(window_value<T>(wn_up, 8 * h), a.x, tu);
        tu = fmaf(window_value<T>(wn_up, 8 * h + 1), a.y, tu);
        tu = fmaf(window_value<T>(wn_up, 8 * h + 2), a.z, tu);
        tu = fmaf(window_value<T>(wn_up, 8 * h + 3), a.w, tu);
        tu = fmaf(window_value<T>(wn_up, 8 * h + 4), b.x, tu);
        tu = fmaf(window_value<T>(wn_up, 8 * h + 5), b.y, tu);
        tu = fmaf(window_value<T>(wn_up, 8 * h + 6), b.z, tu);
        tu = fmaf(window_value<T>(wn_up, 8 * h + 7), b.w, tu);

        tg = fmaf(window_value<T>(wn_gate, 8 * h), a.x, tg);
        tg = fmaf(window_value<T>(wn_gate, 8 * h + 1), a.y, tg);
        tg = fmaf(window_value<T>(wn_gate, 8 * h + 2), a.z, tg);
        tg = fmaf(window_value<T>(wn_gate, 8 * h + 3), a.w, tg);
        tg = fmaf(window_value<T>(wn_gate, 8 * h + 4), b.x, tg);
        tg = fmaf(window_value<T>(wn_gate, 8 * h + 5), b.y, tg);
        tg = fmaf(window_value<T>(wn_gate, 8 * h + 6), b.z, tg);
        tg = fmaf(window_value<T>(wn_gate, 8 * h + 7), b.w, tg);
    }
    acc_up = tu;
    acc_gate = tg;
}

template <class T, bool WeightLdcs = false>
__device__ __forceinline__ typename T::Raw load_win(const unsigned char *blk, int wi,
                                                    bool safe_tail) {
    if constexpr (std::is_same_v<T, gguf::Mxfp4>) {
        if (safe_tail) {
            return gguf::Mxfp4::load_interior<WeightLdcs>(blk);
        }
    }
    return T::load(blk, wi);
}

/* One lane's partial dot products of a row over its windows; the activation reference picks
 * the q8_1 or the exact f32 accumulate. Heavy super-block types (Q3K, Q5K, Q6K: kBlockBytes >= 110
 * with two 32-byte payload arrays) single-buffer to keep register pressure low and raise SM
 * occupancy without changing summation order. */
template <class T, class XR, int MaxCols, bool WeightLdcs = false>
__device__ __forceinline__ void row_dot(const unsigned char *wrow, const XR &xr,
                                        int nwin, int ncols, const uint32_t *tab, int lane,
                                        float (&acc)[MaxCols]) {
    if constexpr (sizeof(typename T::Raw) >= 40 && T::kWinPerBlock == 8 && T::kBlockBytes >= 110 &&
                  !T::kHasAdd) {
        for (int base = 0; base < nwin; base += 32) {
            const int wa = base + lane;
            if (wa < nwin) {
                const typename T::Raw ra = load_win<T, WeightLdcs>(
                    wrow + (size_t)(wa / T::kWinPerBlock) * T::kBlockBytes,
                    wa % T::kWinPerBlock, wa + 1 < nwin);
                accumulate<T>(ra, wa, xr, ncols, tab, acc);
            }
        }
    } else {
        for (int base = 0; base < nwin; base += 64) {
            const int wa = base + lane;
            const int wb = wa + 32;
            const bool va = wa < nwin;
            const bool vb = wb < nwin;
            typename T::Raw ra{};
            typename T::Raw rb{};
            if (va) {
                ra = load_win<T, WeightLdcs>(
                    wrow + (size_t)(wa / T::kWinPerBlock) * T::kBlockBytes, wa % T::kWinPerBlock,
                    wa + 1 < nwin);
            }
            if (vb) {
                rb = load_win<T, WeightLdcs>(
                    wrow + (size_t)(wb / T::kWinPerBlock) * T::kBlockBytes, wb % T::kWinPerBlock,
                    wb + 1 < nwin);
            }
            if (va) {
                accumulate<T>(ra, wa, xr, ncols, tab, acc);
            }
            if (vb) {
                accumulate<T>(rb, wb, xr, ncols, tab, acc);
            }
        }
    }
}

/* Two-pass row dot for heavy/exact fused SwiGLU: runs two un-unrolled row_dot passes against
 * scalar accumulators so nvcc keeps a single decoder body with zero stack spills. */
template <class T, class XR, bool WeightLdcs = false>
__device__ __forceinline__ void row_dot_glu_two_pass(const unsigned char *wrow_up,
                                                     const unsigned char *wrow_gate,
                                                     const XR &xr, int nwin, const uint32_t *tab,
                                                     int lane, float &acc_up, float &acc_gate) {
#pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        const unsigned char *wrow = (p == 0) ? wrow_up : wrow_gate;
        float acc[1] = {(p == 0) ? acc_up : acc_gate};
        row_dot<T, XR, 1, WeightLdcs>(wrow, xr, nwin, 1, tab, lane, acc);
        if (p == 0) {
            acc_up = acc[0];
        } else {
            acc_gate = acc[0];
        }
    }
}

/* Single-pass fused up+gate row dot (q8_1 activations): shares the activation load and dp4a
 * sums across up and gate; heavy super-block types (Q3K, Q5K, Q6K) delegate to
 * row_dot_glu_two_pass so only one decoder body and Raw struct stay live in registers. */
template <class T, bool Staged, bool WeightLdcs = false>
__device__ __forceinline__ void row_dot_glu(const unsigned char *wrow_up,
                                            const unsigned char *wrow_gate,
                                            const XRef<Staged> &xr, int nwin, const uint32_t *tab,
                                            int lane, float &acc_up, float &acc_gate) {
    if constexpr (sizeof(typename T::Raw) >= 40 && T::kWinPerBlock == 8 && T::kBlockBytes >= 110 &&
                  !T::kHasAdd) {
        row_dot_glu_two_pass<T, XRef<Staged>, WeightLdcs>(wrow_up, wrow_gate, xr, nwin, tab, lane,
                                                          acc_up, acc_gate);
    } else {
        for (int base = 0; base < nwin; base += 32) {
            const int wa = base + lane;
            if (wa < nwin) {
                const size_t blk_off = (size_t)(wa / T::kWinPerBlock) * T::kBlockBytes;
                const int wi = wa % T::kWinPerBlock;
                const typename T::Raw ru =
                    load_win<T, WeightLdcs>(wrow_up + blk_off, wi, wa + 1 < nwin);
                const typename T::Raw rg =
                    load_win<T, WeightLdcs>(wrow_gate + blk_off, wi, wa + 1 < nwin);
                accumulate_pair<T>(ru, rg, wa, xr, tab, acc_up, acc_gate);
            }
        }
    }
}

/* Single-pass fused up+gate row dot (exact f32 activations): delegates to row_dot_glu_two_pass
 * against the shared-memory staged activations (zero stack spills with identical summation
 * order across all GGUF encodings). */
template <class T, bool Staged, bool WeightLdcs = false>
__device__ __forceinline__ void row_dot_glu(const unsigned char *wrow_up,
                                            const unsigned char *wrow_gate,
                                            const XRefF32<Staged> &xr, int nwin,
                                            const uint32_t *tab, int lane, float &acc_up,
                                            float &acc_gate) {
    row_dot_glu_two_pass<T, XRefF32<Staged>, WeightLdcs>(wrow_up, wrow_gate, xr, nwin, tab, lane,
                                                         acc_up, acc_gate);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v + 0.0f;
}

template <class T, class Act, int MaxCols, int BlockWarps = kWarps>
__global__ void __launch_bounds__(BlockWarps * 32)
    matvec_dense(const unsigned char *w, float *y, int rows, int ncols, Act act,
                 Tab<T::kTabWords> tab) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint32_t *stab = reinterpret_cast<uint32_t *>(smem);
    unsigned char *sx = smem + 4 * T::kTabWords;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    stage_table<T::kTabWords, BlockWarps * 32>(tab, stab);
    for (int c = 0; c < (MaxCols == 1 ? 1 : ncols); ++c) {
        act.template stage<BlockWarps * 32>(sx, c, act.row(c));
    }
    __syncthreads();
    const auto xr = act.ref(sx, act.row(0));
    const size_t row_bytes = (size_t)(act.nwin / T::kWinPerBlock) * T::kBlockBytes;
    for (int row = (int)blockIdx.x * BlockWarps + warp; row < rows;
         row += (int)gridDim.x * BlockWarps) {
        float acc[MaxCols];
#pragma unroll
        for (int c = 0; c < MaxCols; ++c) {
            acc[c] = 0.0f;
        }
        row_dot<T>(w + (size_t)row * row_bytes, xr, act.nwin, ncols, stab, lane, acc);
#pragma unroll
        for (int c = 0; c < MaxCols; ++c) {
            if (MaxCols == 1 || c < ncols) {
                const float sum = warp_sum(acc[c]);
                if (lane == 0) {
                    y[(size_t)c * rows + row] = sum;
                }
            }
        }
    }
}

/* Single-pass fused dense SwiGLU: y[row] = (w_up[row] . x) * silu(w_gate[row] . x).
 * Reuses shared row_dot_glu so activations stage once and every GGUF quantization inherits
 * identical arithmetic to separate dense projections + swiglu_rows_k. */
template <class T, class Act, int BlockWarps = kWarps>
__global__ void __launch_bounds__(BlockWarps * 32)
    matvec_dense_glu(const unsigned char *w_up, const unsigned char *w_gate, float *y, int rows,
                     Act act, Tab<T::kTabWords> tab) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint32_t *stab = reinterpret_cast<uint32_t *>(smem);
    unsigned char *sx = smem + 4 * T::kTabWords;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    stage_table<T::kTabWords, BlockWarps * 32>(tab, stab);
    act.template stage<BlockWarps * 32>(sx, 0, act.row(0));
    __syncthreads();
    const auto xr = act.ref(sx, act.row(0));
    const size_t row_bytes = (size_t)(act.nwin / T::kWinPerBlock) * T::kBlockBytes;
    for (int row = (int)blockIdx.x * BlockWarps + warp; row < rows;
         row += (int)gridDim.x * BlockWarps) {
        float acc_up = 0.0f;
        float acc_gate = 0.0f;
        const size_t roff = (size_t)row * row_bytes;
        row_dot_glu<T>(w_up + roff, w_gate + roff, xr, act.nwin, stab, lane, acc_up, acc_gate);
        float out = warp_sum(acc_up);
        const float g = warp_sum(acc_gate);
        out *= g / (1.0f + expf(-g));
        if (lane == 0) {
            y[row] = out;
        }
    }
}

/* Grid (row groups, slots): block row group g of slot s walks rows of expert ids[s]'s matrix.
 * Specialized on HasGate (avoiding dead gate code/registers on down projections and sharing
 * staged activation loads across up+gate on fused SwiGLU) and on HalfWarp (for k <= 512 /
 * nwin <= 16 without gate, keeping all 32 lanes active on 2 rows per warp instead of leaving
 * lanes 16..31 idle). */
template <class T, class Act, bool HasGate, bool HalfWarp = false, bool WeightLdcs = false>
__global__ void __launch_bounds__(kThreads)
    matvec_expert(const unsigned char *w_stack, const int *ids, float *y,
                  const unsigned char *gate_stack, const int *out_slots, int y_slots, int rows,
                  int n_expert, int x_per_slot, int y_slot_stride, Act act,
                  Tab<T::kTabWords> tab) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int slot = (int)blockIdx.y;
    const int out_slot = out_slots != NULL ? out_slots[slot] : slot;
    /* Inactive/missed slots return before __syncthreads(); blockIdx.y is uniform across the CTA. */
    if (out_slots != NULL && (out_slot < 0 || out_slot >= y_slots)) {
        return;
    }
    const int id = ids[slot];
    float *yslot = y + (size_t)out_slot * y_slot_stride;
    if (id < 0 || id >= n_expert) {
        for (int r = (int)(blockIdx.x * kThreads + threadIdx.x); r < rows;
             r += (int)(gridDim.x * kThreads)) {
            yslot[r] = __int_as_float(0x7fc00000);
        }
        return;
    }
    uint32_t *stab = reinterpret_cast<uint32_t *>(smem);
    unsigned char *sx = smem + 4 * T::kTabWords;
    const int xrow = x_per_slot ? out_slot : 0;
    stage_table<T::kTabWords, kThreads>(tab, stab);
    act.stage(sx, 0, act.row(xrow));
    __syncthreads();
    const auto xr = act.ref(sx, act.row(xrow));
    const size_t row_bytes = (size_t)(act.nwin / T::kWinPerBlock) * T::kBlockBytes;
    const size_t expert_off = (size_t)id * (size_t)rows * row_bytes;
    if constexpr (HalfWarp && !HasGate) {
        const int hwarp = (int)(threadIdx.x >> 4);
        const int hlane = (int)(threadIdx.x & 15);
        constexpr int kHalfWarps = kWarps * 2;
        for (int row = (int)blockIdx.x * kHalfWarps + hwarp; row < rows;
             row += (int)gridDim.x * kHalfWarps) {
            float acc[1] = {0.0f};
            if (hlane < act.nwin) {
                const unsigned char *wrow = w_stack + expert_off + (size_t)row * row_bytes;
                const typename T::Raw ra = load_win<T, WeightLdcs>(
                    wrow + (size_t)(hlane / T::kWinPerBlock) * T::kBlockBytes,
                    hlane % T::kWinPerBlock, hlane + 1 < act.nwin);
                accumulate<T>(ra, hlane, xr, 1, stab, acc);
            }
            const float out = half_warp_sum(acc[0]);
            if (hlane == 0) {
                yslot[row] = out;
            }
        }
    } else {
        const int warp = (int)(threadIdx.x >> 5);
        const int lane = (int)(threadIdx.x & 31);
        for (int row = (int)blockIdx.x * kWarps + warp; row < rows;
             row += (int)gridDim.x * kWarps) {
            if constexpr (HasGate) {
                float acc_up = 0.0f;
                float acc_gate = 0.0f;
                const size_t roff = expert_off + (size_t)row * row_bytes;
                row_dot_glu<T, Act::kStaged, WeightLdcs>(w_stack + roff, gate_stack + roff, xr,
                                                         act.nwin, stab, lane, acc_up, acc_gate);
                float out = warp_sum(acc_up);
                const float g = warp_sum(acc_gate);
                out *= g / (1.0f + expf(-g));
                if (lane == 0) {
                    yslot[row] = out;
                }
            } else {
                float acc[1] = {0.0f};
                row_dot<T, decltype(xr), 1, WeightLdcs>(
                    w_stack + expert_off + (size_t)row * row_bytes, xr, act.nwin, 1, stab, lane,
                    acc);
                const float out = warp_sum(acc[0]);
                if (lane == 0) {
                    yslot[row] = out;
                }
            }
        }
    }
}

/* Decodes whole blocks through the window decoders: thread t decodes window t. */
template <class T>
__global__ void __launch_bounds__(kThreads)
    dequant(const unsigned char *w, float *y, size_t n_windows, Tab<T::kTabWords> tab) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint32_t *stab = reinterpret_cast<uint32_t *>(smem);
    stage_table<T::kTabWords, kThreads>(tab, stab);
    __syncthreads();
    for (size_t win = (size_t)blockIdx.x * kThreads + threadIdx.x; win < n_windows;
         win += (size_t)gridDim.x * kThreads) {
        const typename T::Raw raw = load_win<T>(
            w + (win / T::kWinPerBlock) * T::kBlockBytes, (int)(win % T::kWinPerBlock),
            win + 1 < n_windows);
        Win wn;
        T::decode(raw, stab, wn);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            y[win * 32 + j] = window_value<T>(wn, j);
        }
    }
}

/* The embedding row gather: block t gathers row ids[t] of the native table into x[t][0..k), one
 * window per thread step. An id outside [0, n_rows) writes a row of NaN, reads no weight and ORs
 * the invalid-step-state bit into the status word from one thread (the contract of embed.h). */
const int kEmbedThreads = 128;

template <class T>
__global__ void __launch_bounds__(kEmbedThreads)
    embed_rows(const unsigned char *w, const int *ids, float *x, int *status, int n_rows, int k,
               Tab<T::kTabWords> tab) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint32_t *stab = reinterpret_cast<uint32_t *>(smem);
    stage_table<T::kTabWords, kEmbedThreads>(tab, stab);
    __syncthreads();
    const int id = ids[blockIdx.x];
    float *row_out = x + (size_t)blockIdx.x * (size_t)k;
    if (id < 0 || id >= n_rows) {
        for (int j = (int)threadIdx.x; j < k; j += kEmbedThreads) {
            row_out[j] = __int_as_float(0x7fc00000);
        }
        if (threadIdx.x == 0) {
            atomicOr(status, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
        }
        return;
    }
    const size_t row_bytes = (size_t)(k / (32 * T::kWinPerBlock)) * T::kBlockBytes;
    const unsigned char *row = w + (size_t)id * row_bytes;
    for (int win = (int)threadIdx.x; win < k / 32; win += kEmbedThreads) {
        const typename T::Raw raw = load_win<T>(
            row + (size_t)(win / T::kWinPerBlock) * T::kBlockBytes, win % T::kWinPerBlock,
            win + 1 < k / 32);
        Win wn;
        T::decode(raw, stab, wn);
        float4 *out4 = reinterpret_cast<float4 *>(row_out + (size_t)win * 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out4[j] = make_float4(window_value<T>(wn, 4 * j), window_value<T>(wn, 4 * j + 1),
                                  window_value<T>(wn, 4 * j + 2), window_value<T>(wn, 4 * j + 3));
        }
    }
}

__global__ void __launch_bounds__(32)
    resolve_bank_hits_k(const int *picks, const int *slot_row, int *hit_slots, int *hit_out_slots,
                        int n_expert, int top_k, int n_slots) {
    const int r = (int)threadIdx.x;
    if (r >= top_k) {
        return;
    }
    const int id = picks[r];
    if (id >= 0 && id < n_expert) {
        const int slot = slot_row[id];
        if (slot >= 0 && slot < n_slots) {
            hit_slots[r] = slot;
            hit_out_slots[r] = r;
            return;
        }
    }
    hit_slots[r] = 0;
    hit_out_slots[r] = -1;
}

bool aligned(const void *p, size_t alignment) { return (uintptr_t)p % alignment == 0; }

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

int sm_count() {
    static int cached[32] = {0};
    const int device = current_cuda_device();
    if (device < 0) {
        return 1;
    }
    if (cached[device] == 0) {
        int count = 0;
        if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) !=
                cudaSuccess ||
            count < 1) {
            return 1;
        }
        cached[device] = count;
    }
    return cached[device];
}

/* Host bytes of the table of a type: Q2_0 has none. */
template <class T>
constexpr size_t host_table_bytes() {
    return (size_t)T::kHostTabWords * 4;
}

template <class T>
bool load_table(Tab<T::kTabWords> *out, const void *table, size_t table_bytes) {
    if (table_bytes != host_table_bytes<T>() || (table_bytes != 0 && table == NULL)) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    if (table_bytes != 0) {
        memcpy(out, table, table_bytes);
    }
    return true;
}

/* The tag a type switch hands to its callback. */
template <class T>
struct TypeTag {
    using Type = T;
};

template <class F>
int with_type(int type, F &&f) {
    switch (type) {
    case kIq2Xxs: return f(TypeTag<Iq2Xxs>());
    case kIq2Xs: return f(TypeTag<Iq2Xs>());
    case kIq3Xxs: return f(TypeTag<Iq3Xxs>());
    case kIq4Nl: return f(TypeTag<Iq4Nl>());
    case kMxfp4: return f(TypeTag<Mxfp4>());
    case kIq3S: return f(TypeTag<Iq3S>());
    case kIq2S: return f(TypeTag<Iq2S>());
    case kIq4Xs: return f(TypeTag<Iq4Xs>());
    case kQ2_0: return f(TypeTag<Q2_0>());
    case kQ2K: return f(TypeTag<Q2K>());
    case kIq1S: return f(TypeTag<Iq1S>());
    case kIq1M: return f(TypeTag<Iq1M>());
    case kQ4_0: return f(TypeTag<Q4_0>());
    case kQ5_0: return f(TypeTag<Q5_0>());
    case kQ8_0: return f(TypeTag<Q8_0>());
    case kQ3K: return f(TypeTag<Q3K>());
    case kQ4K: return f(TypeTag<Q4K>());
    case kQ5K: return f(TypeTag<Q5K>());
    case kQ6K: return f(TypeTag<Q6K>());
    default: return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
}

template <class T, int MaxCols, int BlockWarps, class Act>
inline void launch_dense_kernel(const unsigned char *w, float *y, int rows, int ncols, int sms,
                                size_t smem, Act act, Tab<T::kTabWords> tab, void *stream) {
    const auto kernel = matvec_dense<T, Act, MaxCols, BlockWarps>;
    const int groups = (rows + BlockWarps - 1) / BlockWarps;
    const int cap = sms * ctas_per_sm<T, Act, MaxCols, BlockWarps>(kernel, BlockWarps * 32, smem, stream);
    const int blocks = groups < cap ? groups : cap;
    kernel<<<blocks, BlockWarps * 32, smem, (cudaStream_t)stream>>>(w, y, rows, ncols, act, tab);
}

template <class T, int BlockWarps, class Act>
inline void launch_glu_kernel(const unsigned char *w, const unsigned char *gate, float *y, int rows,
                              int sms, size_t smem, Act act, Tab<T::kTabWords> tab, void *stream) {
    const auto kernel = matvec_dense_glu<T, Act, BlockWarps>;
    const int groups = (rows + BlockWarps - 1) / BlockWarps;
    const int cap = sms * ctas_per_sm<T, Act, 0, BlockWarps>(kernel, BlockWarps * 32, smem, stream);
    const int blocks = groups < cap ? groups : cap;
    kernel<<<blocks, BlockWarps * 32, smem, (cudaStream_t)stream>>>(w, gate, y, rows, act, tab);
}

template <class T, class Act>
inline void launch_dense_dispatch(const unsigned char *w, const unsigned char *gate, float *y,
                                  int rows, int ncols, size_t smem, Act act, Tab<T::kTabWords> tab,
                                  void *stream) {
    const int sms = sm_count();
    const bool small = Act::kStaged && T::kTabWords <= 64 && rows <= sms * kWarps;
    if (gate != NULL) {
        if (small) {
            launch_glu_kernel<T, kSmallWarps>(w, gate, y, rows, sms, smem, act, tab, stream);
        } else {
            launch_glu_kernel<T, kWarps>(w, gate, y, rows, sms, smem, act, tab, stream);
        }
    } else if (ncols == 1) {
        if (small) {
            launch_dense_kernel<T, 1, kSmallWarps>(w, y, rows, ncols, sms, smem, act, tab, stream);
        } else {
            launch_dense_kernel<T, 1, kWarps>(w, y, rows, ncols, sms, smem, act, tab, stream);
        }
    } else {
        launch_dense_kernel<T, kMaxCols, kWarps>(w, y, rows, ncols, sms, smem, act, tab, stream);
    }
}

template <class T, bool HasGate, bool HalfWarp, bool WeightLdcs, class Act>
inline void launch_expert_kernel_ldcs(const unsigned char *w, const int *ids, float *y,
                                      const unsigned char *gate, const int *out_slots, int y_slots,
                                      int rows, int n_expert, int n_used, int per_slot,
                                      int y_slot_stride, int groups, int sms, size_t smem, Act act,
                                      Tab<T::kTabWords> tab, void *stream) {
    const auto kernel = matvec_expert<T, Act, HasGate, HalfWarp, WeightLdcs>;
    const int cap = sms * ctas_per_sm<T, Act, HasGate ? 1 : 0,
                                      (HalfWarp ? 1 : 0) | (WeightLdcs ? 2 : 0)>(
                              kernel, kThreads, smem, stream);
    const int want = (cap + n_used - 1) / n_used;
    const dim3 grid(groups < want ? groups : want, n_used);
    kernel<<<grid, kThreads, smem, (cudaStream_t)stream>>>(
        w, ids, y, gate, out_slots, y_slots, rows, n_expert, per_slot, y_slot_stride, act, tab);
}

template <class T, bool HasGate, bool HalfWarp, class Act>
inline void launch_expert_kernel(const unsigned char *w, const int *ids, float *y,
                                 const unsigned char *gate, const int *out_slots, int y_slots,
                                 int rows, int n_expert, int n_used, int per_slot,
                                 int y_slot_stride, int groups, int sms, size_t smem, Act act,
                                 Tab<T::kTabWords> tab, void *stream) {
    if constexpr (std::is_same_v<T, gguf::Mxfp4>) {
        if (fifi_matvec::matvec_weight_evict_first_enabled()) {
            launch_expert_kernel_ldcs<T, HasGate, HalfWarp, true>(
                w, ids, y, gate, out_slots, y_slots, rows, n_expert, n_used, per_slot,
                y_slot_stride, groups, sms, smem, act, tab, stream);
            return;
        }
    }
    launch_expert_kernel_ldcs<T, HasGate, HalfWarp, false>(
        w, ids, y, gate, out_slots, y_slots, rows, n_expert, n_used, per_slot, y_slot_stride,
        groups, sms, smem, act, tab, stream);
}

template <class T, class Act>
inline void launch_expert_dispatch(const unsigned char *w, const int *ids, float *y,
                                   const unsigned char *gate, const int *out_slots, int y_slots,
                                   int rows, int n_expert, int n_used, int per_slot,
                                   int y_slot_stride, size_t smem, Act act, Tab<T::kTabWords> tab,
                                   void *stream) {
    const bool half_warp = (gate == NULL && act.nwin <= 16);
    const int rows_per_cta = half_warp ? (kWarps * 2) : kWarps;
    const int groups = (rows + rows_per_cta - 1) / rows_per_cta;
    const int sms = sm_count();
    if (gate != NULL) {
        launch_expert_kernel<T, true, false>(w, ids, y, gate, out_slots, y_slots, rows, n_expert,
                                             n_used, per_slot, y_slot_stride, groups, sms, smem,
                                             act, tab, stream);
    } else if (half_warp) {
        launch_expert_kernel<T, false, true>(w, ids, y, gate, out_slots, y_slots, rows, n_expert,
                                             n_used, per_slot, y_slot_stride, groups, sms, smem,
                                             act, tab, stream);
    } else {
        launch_expert_kernel<T, false, false>(w, ids, y, gate, out_slots, y_slots, rows, n_expert,
                                              n_used, per_slot, y_slot_stride, groups, sms, smem,
                                              act, tab, stream);
    }
}

bool resolve_y_slots(const void *out_slots, size_t y_slots, int n_used, size_t *out_total) {
    if (out_slots == NULL) {
        if (y_slots != 0) {
            return false;
        }
        *out_total = (size_t)n_used;
        return true;
    }
    if (!aligned(out_slots, 4) || y_slots < (size_t)n_used || y_slots > (size_t)kMaxUsed) {
        return false;
    }
    *out_total = y_slots;
    return true;
}

int finish_launch(int *out_stage, size_t argument_bytes) {
    Failure failure;
    const cudaError_t err = cudaGetLastError();
    note_argument_failure(err, argument_bytes);
    failure.record(err, INFERENCE_CUDA_STAGE_LAUNCH);
    report_stage(out_stage, failure.stage);
    return (int)failure.err;
}

}  // namespace

extern "C" int inference_cuda_matvec_gguf_launch(const inference_cuda_matvec_gguf_args *args,
                                                 const void *table, size_t table_bytes,
                                                 size_t x_row_bytes, void *stream,
                                                 int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || x_row_bytes == 0 || args->w == NULL ||
            args->x_q8 == NULL || args->y == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int k = args->k;
        const int rows = args->rows;
        const int ncols = args->ncols;
        if (k <= 0 || rows <= 0 || ncols < 1 || ncols > kMaxCols) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (!aligned(args->w, 4) || !aligned(args->x_q8, 4) || !aligned(args->y, 4) ||
            x_row_bytes % 4 != 0 || x_row_bytes < (size_t)(k / 32) * kXBlock) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (args->glu_gate != NULL && (ncols != 1 || !aligned(args->glu_gate, 4))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return with_type(args->type, [&](auto tag) -> int {
            using T = typename decltype(tag)::Type;
            if (k % (32 * T::kWinPerBlock) != 0) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            Tab<T::kTabWords> tab;
            if (!load_table<T>(&tab, table, table_bytes)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            const size_t w_bytes =
                (size_t)rows * (size_t)(k / (32 * T::kWinPerBlock)) * T::kBlockBytes;
            const size_t x_bytes = x_row_bytes * (size_t)ncols;
            const size_t y_bytes = (size_t)rows * (size_t)ncols * sizeof(float);
            if (!apart(args->w, w_bytes, args->y, y_bytes) ||
                !apart(args->x_q8, x_bytes, args->y, y_bytes) ||
                (args->glu_gate != NULL && !apart(args->glu_gate, w_bytes, args->y, y_bytes))) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            const int nwin = k / 32;
            const size_t staged = (size_t)ncols * staged_windows(nwin) * kXWindowSmem;
            const bool use_smem = 4 * (size_t)T::kTabWords + staged <= (size_t)kMaxSmem;
            const size_t smem = 4 * (size_t)T::kTabWords + (use_smem ? staged : 0);
            const unsigned char *w = (const unsigned char *)args->w;
            const unsigned char *x = (const unsigned char *)args->x_q8;
            const unsigned char *gate = (const unsigned char *)args->glu_gate;
            if (use_smem) {
                launch_dense_dispatch<T>(w, gate, args->y, rows, ncols, smem,
                                         Q8Act<true>::of(x, x_row_bytes, k), tab, stream);
            } else {
                launch_dense_dispatch<T>(w, gate, args->y, rows, ncols, smem,
                                         Q8Act<false>::of(x, x_row_bytes, k), tab, stream);
            }
            return finish_launch(out_stage, sizeof(tab));
        });
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_matvec_gguf_expert_launch(
    const inference_cuda_matvec_gguf_expert_args *args, const void *table, size_t table_bytes,
    size_t x_row_bytes, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || x_row_bytes == 0 || args->w_stack == NULL ||
            args->ids == NULL || args->x_q8 == NULL || args->y == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int k = args->k;
        const int rows = args->rows;
        const int n_expert = args->n_expert;
        const int n_used = args->n_used;
        const int per_slot = args->x_per_slot;
        if (k <= 0 || rows < 1 || n_expert < 1 || n_used < 1 || n_used > kMaxUsed ||
            n_used > n_expert || (per_slot != 0 && per_slot != 1) || args->reserved != 0 ||
            args->y_slot_stride < rows || !aligned(args->w_stack, 4) || !aligned(args->ids, 4) ||
            !aligned(args->x_q8, 4) || !aligned(args->y, 4) || x_row_bytes % 4 != 0 ||
            x_row_bytes < (size_t)(k / 32) * kXBlock) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (args->glu_gate != NULL && (per_slot != 0 || !aligned(args->glu_gate, 4))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        size_t y_total = 0;
        if (!resolve_y_slots(args->out_slots, args->y_slots, n_used, &y_total)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return with_type(args->type, [&](auto tag) -> int {
            using T = typename decltype(tag)::Type;
            if (k % (32 * T::kWinPerBlock) != 0) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            Tab<T::kTabWords> tab;
            if (!load_table<T>(&tab, table, table_bytes)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            const size_t expert_bytes =
                (size_t)rows * (size_t)(k / (32 * T::kWinPerBlock)) * T::kBlockBytes;
            const size_t w_bytes = expert_bytes * (size_t)n_expert;
            const size_t x_bytes = x_row_bytes * (size_t)(per_slot ? y_total : 1);
            const size_t y_bytes =
                ((y_total - 1) * (size_t)args->y_slot_stride + (size_t)rows) * sizeof(float);
            if (!apart(args->y, y_bytes, args->w_stack, w_bytes) ||
                !apart(args->y, y_bytes, args->x_q8, x_bytes) ||
                !apart(args->y, y_bytes, args->ids, (size_t)n_used * sizeof(int32_t)) ||
                (args->glu_gate != NULL && !apart(args->y, y_bytes, args->glu_gate, w_bytes)) ||
                (args->out_slots != NULL &&
                 !apart(args->y, y_bytes, args->out_slots, (size_t)n_used * sizeof(int32_t)))) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            const int nwin = k / 32;
            const size_t staged = (size_t)staged_windows(nwin) * kXWindowSmem;
            const bool use_smem = 4 * (size_t)T::kTabWords + staged <= (size_t)kMaxSmem;
            const size_t smem = 4 * (size_t)T::kTabWords + (use_smem ? staged : 0);
            const unsigned char *w = (const unsigned char *)args->w_stack;
            const int *ids = (const int *)args->ids;
            const unsigned char *x = (const unsigned char *)args->x_q8;
            const unsigned char *gate = (const unsigned char *)args->glu_gate;
            const int *out_slots = (const int *)args->out_slots;
            const int y_slots = (int)y_total;
            if (use_smem) {
                launch_expert_dispatch<T>(w, ids, args->y, gate, out_slots, y_slots, rows, n_expert,
                                          n_used, per_slot, args->y_slot_stride, smem,
                                          Q8Act<true>::of(x, x_row_bytes, k), tab, stream);
            } else {
                launch_expert_dispatch<T>(w, ids, args->y, gate, out_slots, y_slots, rows, n_expert,
                                          n_used, per_slot, args->y_slot_stride, smem,
                                          Q8Act<false>::of(x, x_row_bytes, k), tab, stream);
            }
            return finish_launch(out_stage, sizeof(tab));
        });
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_dequant_gguf_launch(int type, const void *w, float *y,
                                                  size_t n_blocks, const void *table,
                                                  size_t table_bytes, void *stream,
                                                  int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (w == NULL || y == NULL || stream == NULL || n_blocks == 0 || !aligned(w, 4) ||
            !aligned(y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return with_type(type, [&](auto tag) -> int {
            using T = typename decltype(tag)::Type;
            Tab<T::kTabWords> tab;
            if (!load_table<T>(&tab, table, table_bytes)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            const size_t n_windows = n_blocks * T::kWinPerBlock;
            const size_t blocks_needed = (n_windows + kThreads - 1) / kThreads;
            const int blocks = (int)(blocks_needed < 1024 ? blocks_needed : 1024);
            dequant<T><<<blocks, kThreads, 4 * (size_t)T::kTabWords, (cudaStream_t)stream>>>(
                (const unsigned char *)w, y, n_windows, tab);
            return finish_launch(out_stage, sizeof(tab));
        });
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_embed_gguf_launch(const inference_cuda_embed_gguf_args *args,
                                                const void *table, size_t table_bytes,
                                                void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->blocks == NULL || args->ids == NULL ||
            args->x == NULL || args->status == NULL || !aligned(args->blocks, 2) ||
            !aligned(args->ids, 4) || !aligned(args->x, 16) || !aligned(args->status, 4) ||
            args->m < 1 || args->m > 4096 || args->n_rows < 1 || args->n_rows > (1 << 28) ||
            args->k < 32 || args->k > 32768) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return with_type(args->type, [&](auto tag) -> int {
            using T = typename decltype(tag)::Type;
            if (args->k % (32 * T::kWinPerBlock) != 0) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            Tab<T::kTabWords> tab;
            if (!load_table<T>(&tab, table, table_bytes)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            embed_rows<T><<<args->m, kEmbedThreads, 4 * (size_t)T::kTabWords,
                            (cudaStream_t)stream>>>((const unsigned char *)args->blocks, args->ids,
                                                    args->x, args->status, args->n_rows, args->k,
                                                    tab);
            return finish_launch(out_stage, sizeof(tab));
        });
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_matvec_gguf_f32_launch(
    const inference_cuda_matvec_gguf_f32_args *args, const void *table, size_t table_bytes,
    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->w == NULL || args->x == NULL ||
            args->y == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int k = args->k;
        const int rows = args->rows;
        const int ncols = args->ncols;
        if (k <= 0 || rows <= 0 || ncols < 1 || ncols > kMaxCols || !aligned(args->w, 4) ||
            !aligned(args->x, 16) || !aligned(args->y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (args->glu_gate != NULL && (ncols != 1 || !aligned(args->glu_gate, 4))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return with_type(args->type, [&](auto tag) -> int {
            using T = typename decltype(tag)::Type;
            if (k % (32 * T::kWinPerBlock) != 0) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            Tab<T::kTabWords> tab;
            if (!load_table<T>(&tab, table, table_bytes)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            const size_t w_bytes =
                (size_t)rows * (size_t)(k / (32 * T::kWinPerBlock)) * T::kBlockBytes;
            const size_t x_bytes = (size_t)k * (size_t)ncols * sizeof(float);
            const size_t y_bytes = (size_t)rows * (size_t)ncols * sizeof(float);
            if (!apart(args->w, w_bytes, args->y, y_bytes) ||
                !apart(args->x, x_bytes, args->y, y_bytes) ||
                (args->glu_gate != NULL && !apart(args->glu_gate, w_bytes, args->y, y_bytes))) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            const int nwin = k / 32;
            const size_t staged = (size_t)ncols * (size_t)nwin * kXF32Stride * sizeof(float);
            const size_t need_smem = 4 * (size_t)T::kTabWords + staged;
            size_t limit = (size_t)kMaxF32Smem;
            if (need_smem > limit && need_smem <= kMaxF32OptinSmem) {
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing((cudaStream_t)stream, &cs) == cudaSuccess &&
                    cs == cudaStreamCaptureStatusNone) {
                    const int optin = max_optin_shared_bytes(current_cuda_device());
                    if ((size_t)optin >= need_smem) {
                        limit = (size_t)optin < kMaxF32OptinSmem ? (size_t)optin : kMaxF32OptinSmem;
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
            const bool use_smem = need_smem <= limit;
            const size_t smem = 4 * (size_t)T::kTabWords + (use_smem ? staged : 0);
            const unsigned char *w = (const unsigned char *)args->w;
            const unsigned char *gate = (const unsigned char *)args->glu_gate;
            if (use_smem) {
                launch_dense_dispatch<T>(w, gate, args->y, rows, ncols, smem,
                                         F32Act<true>::of(args->x, k), tab, stream);
            } else {
                launch_dense_dispatch<T>(w, gate, args->y, rows, ncols, smem,
                                         F32Act<false>::of(args->x, k), tab, stream);
            }
            return finish_launch(out_stage, sizeof(tab));
        });
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_matvec_gguf_f32_expert_launch(
    const inference_cuda_matvec_gguf_f32_expert_args *args, const void *table,
    size_t table_bytes, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->w_stack == NULL || args->ids == NULL ||
            args->x == NULL || args->y == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int k = args->k;
        const int rows = args->rows;
        const int n_expert = args->n_expert;
        const int n_used = args->n_used;
        const int per_slot = args->x_per_slot;
        if (k <= 0 || rows < 1 || n_expert < 1 || n_used < 1 || n_used > kMaxUsed ||
            n_used > n_expert || (per_slot != 0 && per_slot != 1) || args->reserved != 0 ||
            args->y_slot_stride < rows || !aligned(args->w_stack, 4) ||
            !aligned(args->ids, 4) || !aligned(args->x, 16) || !aligned(args->y, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (args->glu_gate != NULL && (per_slot != 0 || !aligned(args->glu_gate, 4))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        size_t y_total = 0;
        if (!resolve_y_slots(args->out_slots, args->y_slots, n_used, &y_total)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        return with_type(args->type, [&](auto tag) -> int {
            using T = typename decltype(tag)::Type;
            if (k % (32 * T::kWinPerBlock) != 0) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            Tab<T::kTabWords> tab;
            if (!load_table<T>(&tab, table, table_bytes)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            const size_t expert_bytes =
                (size_t)rows * (size_t)(k / (32 * T::kWinPerBlock)) * T::kBlockBytes;
            const size_t w_bytes = expert_bytes * (size_t)n_expert;
            const size_t x_bytes = (size_t)k * (size_t)(per_slot ? y_total : 1) * sizeof(float);
            const size_t y_bytes =
                ((y_total - 1) * (size_t)args->y_slot_stride + (size_t)rows) * sizeof(float);
            if (!apart(args->y, y_bytes, args->w_stack, w_bytes) ||
                !apart(args->y, y_bytes, args->x, x_bytes) ||
                !apart(args->y, y_bytes, args->ids, (size_t)n_used * sizeof(int32_t)) ||
                (args->glu_gate != NULL && !apart(args->y, y_bytes, args->glu_gate, w_bytes)) ||
                (args->out_slots != NULL &&
                 !apart(args->y, y_bytes, args->out_slots, (size_t)n_used * sizeof(int32_t)))) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            const int nwin = k / 32;
            const size_t staged = (size_t)nwin * kXF32Stride * sizeof(float);
            const bool use_smem = 4 * (size_t)T::kTabWords + staged <= (size_t)kMaxF32Smem;
            const size_t smem = 4 * (size_t)T::kTabWords + (use_smem ? staged : 0);
            const unsigned char *w = (const unsigned char *)args->w_stack;
            const int *ids = (const int *)args->ids;
            const unsigned char *gate = (const unsigned char *)args->glu_gate;
            const int *out_slots = (const int *)args->out_slots;
            const int y_slots = (int)y_total;
            if (use_smem) {
                launch_expert_dispatch<T>(w, ids, args->y, gate, out_slots, y_slots, rows, n_expert,
                                          n_used, per_slot, args->y_slot_stride, smem,
                                          F32Act<true>::of(args->x, k), tab, stream);
            } else {
                launch_expert_dispatch<T>(w, ids, args->y, gate, out_slots, y_slots, rows, n_expert,
                                          n_used, per_slot, args->y_slot_stride, smem,
                                          F32Act<false>::of(args->x, k), tab, stream);
            }
            return finish_launch(out_stage, sizeof(tab));
        });
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_resolve_bank_hits_launch(
    const inference_cuda_resolve_bank_hits_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->picks == NULL || args->slot_row == NULL ||
            args->hit_slots == NULL || args->hit_out_slots == NULL || args->n_expert < 1 ||
            args->top_k < 1 || args->top_k > kMaxUsed || args->n_slots < 1 ||
            args->reserved != 0 || !aligned(args->picks, 4) || !aligned(args->slot_row, 4) ||
            !aligned(args->hit_slots, 4) || !aligned(args->hit_out_slots, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t need_picks = static_cast<size_t>(args->top_k) * sizeof(int);
        const size_t need_row = static_cast<size_t>(args->n_expert) * sizeof(int);
        if (!apart(args->hit_slots, need_picks, args->picks, need_picks) ||
            !apart(args->hit_slots, need_picks, args->slot_row, need_row) ||
            !apart(args->hit_out_slots, need_picks, args->picks, need_picks) ||
            !apart(args->hit_out_slots, need_picks, args->slot_row, need_row) ||
            !apart(args->hit_slots, need_picks, args->hit_out_slots, need_picks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        resolve_bank_hits_k<<<1, 32, 0, (cudaStream_t)stream>>>(
            args->picks, args->slot_row, args->hit_slots, args->hit_out_slots, args->n_expert,
            args->top_k, args->n_slots);
        return finish_launch(out_stage, 0);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
