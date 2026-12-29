/*
 * Reusable NTL=1 FP16->FP32 m16n8k16 multi-row GQA decode attention core.
 *
 * Groups 16 (token, query-head) rows sharing one KV head into one tensor-core tile
 * (m16n8k16, FP16 operands, FP32 accumulation), reading K and V once per tile instead of
 * once per token. A template LoadKv functor populates shared memory K/V tiles so callers
 * can plug FP16 cp.async staging (attn_decode.cu) or Int8G32 dequantizers
 * (attn_decode_q8.cu follow-up) into the same MMA/softmax/epilogue core without duplication.
 *
 * Requires __CUDA_ARCH__ >= 800 at compile time (older passes emit __trap()) and runtime
 * compute capability major >= 8 enforced by the caller before launch. Callers must use the
 * batch-unified split plan across [batch_first, batch_end) in both part and combine kernels.
 * Output preserves the exact `part` scratch layout of attn_decode.cu:
 *   stats: [m][n_kv_head][max_splits][G][2] (natural-log max, exp-sum)
 *   acc:   [m][n_kv_head][max_splits][G][D]
 *
 * Static shared memory (math-ledger verified):
 *   D=128: 24,192 B (3 CTAs/SM = 72,576 B)
 *   D=256: 44,672 B (<= 49,152 B default cap; 2 CTAs/SM = 89,344 B with MaxShared carveout)
 */
#ifndef INFERENCE_CUDA_RESIDENT_ATTN_DECODE_MMA_CUH
#define INFERENCE_CUDA_RESIDENT_ATTN_DECODE_MMA_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <atomic>
#include <cmath>

#include "mma_f16.cuh"
#include "resident/kv_decode_primitives.cuh"

namespace fifi_attn_mma {

constexpr int kMmaRows = 16;
constexpr int kMmaChunk = 32;
constexpr int kMmaThreads = 128;
constexpr int kMmaProbLD = kMmaChunk + 8;  // 40 halves = 80 B (16 B aligned)
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

template <int D>
struct DecodeMmaSmem {
    static constexpr int kLD = D + 8;
    __half qs[kMmaRows][kLD];
    __half ks[kMmaChunk][kLD];  // reused as ps[kMmaRows][kMmaProbLD] after S = Q K^T
    __half vs[kMmaChunk][kLD];
    float ss[kMmaRows][kMmaChunk + 1];
    float rm[kMmaRows];
    float rl[kMmaRows];
    float ra[kMmaRows];
    int r_first[kMmaRows];
    int r_end[kMmaRows];
};

/*
 * Computes one split-KV tile of 16 (token, head) rows for KV head `kvh` and split `s`.
 *
 * `q` is [m][n_head][D] f32 (16-byte aligned, unscaled).
 * `part` is the caller's split-KV partial buffer using the standard attn_decode layout.
 * `load_kv(ks, vs, base, p_end, tid)` loads K/V positions [base, min(base + 32, p_end))
 * into `ks[0..31][0..D-1]` and `vs[0..31][0..D-1]` as fp16, zero-filling positions >= p_end.
 * Callers must complete any asynchronous copies (e.g. cp_async_wait_all()) before returning,
 * because the core immediately executes __syncthreads() to publish `ks` and `vs`.
 * Masked rows inside [base, p_end) still enter P@V with P = 0.0h, so valid appended cache rows
 * outside a token's own window must remain finite (tail positions >= p_end are zero-filled).
 */
template <int D, int G, typename LoadKv>
__device__ inline void attn_decode_mma_part_impl(
    const float *q,
    float *part,
    int m,
    int n_head,
    int n_kv_head,
    int max_splits,
    int kv_len,
    int window,
    int batch_first,
    int batch_end,
    int chunk,
    int n_active,
    float scale,
    LoadKv load_kv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(D == 128 || D == 256, "head_dim 128 or 256");
    static_assert(G == 8 || G == 16, "group 8 or 16");
    constexpr int kLD = DecodeMmaSmem<D>::kLD;
    constexpr int kNT = D / 32;  // 8-dim output tiles per warp (4 for D=128, 8 for D=256)
    static_assert(kMmaRows * kMmaProbLD <= kMmaChunk * kLD, "probabilities must fit inside ks");
    static_assert(kNT % 2 == 0, "ldsm_x4_trans consumes two 8-dim tiles per call");

    const int s = (int)blockIdx.x;
    if (s >= n_active) {
        return;
    }
    const int kvh = (int)blockIdx.y;
    const int tile = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int mi = lane >> 3;
    const int rr = lane & 7;

    __shared__ __align__(16) DecodeMmaSmem<D> sm;
    __half *const ps = &sm.ks[0][0];

    const int total_rows = m * G;
    const int m0 = tile * kMmaRows;

    if (tid < kMmaRows) {
        const int m_idx = m0 + tid;
        if (m_idx < total_rows) {
            const int t = m_idx / G;
            const int n_keys = kv_len + t;
            const int cnt = window > 0 ? min(n_keys, window) : n_keys;
            sm.r_first[tid] = n_keys - cnt;
            sm.r_end[tid] = n_keys;
        } else {
            sm.r_first[tid] = 0;
            sm.r_end[tid] = 0;
        }
        sm.rm[tid] = -INFINITY;
        sm.rl[tid] = 0.0f;
    }
    __syncthreads();

    int tile_lo = batch_end;
    int tile_hi = batch_first;
#pragma unroll
    for (int i = 0; i < kMmaRows; ++i) {
        if (m0 + i < total_rows) {
            tile_lo = min(tile_lo, sm.r_first[i]);
            tile_hi = max(tile_hi, sm.r_end[i]);
        }
    }

    const int p_begin = batch_first + s * chunk;
    const int p_end = min(batch_end, p_begin + chunk);

    float acc[kNT][4];
#pragma unroll
    for (int n = 0; n < kNT; ++n) {
        acc[n][0] = 0.0f;
        acc[n][1] = 0.0f;
        acc[n][2] = 0.0f;
        acc[n][3] = 0.0f;
    }

    // Active splits outside this tile's visible span still run the epilogue so `part`
    // never retains stale/NaN-poisoned scratch bytes.
    if (tile_hi > p_begin && tile_lo < p_end) {
        const float q_scale = scale * kLog2e;
        constexpr int kVecsPerRow = D / 4;
        for (int idx = tid; idx < kMmaRows * kVecsPerRow; idx += kMmaThreads) {
            const int i = idx / kVecsPerRow;
            const int d4 = idx - i * kVecsPerRow;
            const int m_idx = m0 + i;
            uint2 u = make_uint2(0u, 0u);
            if (m_idx < total_rows) {
                const int t = m_idx / G;
                const int hg = m_idx % G;
                const float4 qv = *reinterpret_cast<const float4 *>(
                    q + (((size_t)t * n_head + (size_t)kvh * G + hg) * D) + d4 * 4);
                const __half2 h0 = __floats2half2_rn(qv.x * q_scale, qv.y * q_scale);
                const __half2 h1 = __floats2half2_rn(qv.z * q_scale, qv.w * q_scale);
                u.x = *reinterpret_cast<const unsigned *>(&h0);
                u.y = *reinterpret_cast<const unsigned *>(&h1);
            }
            *reinterpret_cast<uint2 *>(&sm.qs[i][d4 * 4]) = u;
        }

        const int q_row = lane & 15;
        const int q_col_off = (lane >> 4) * 8;
        const int k_row_off = rr;
        const int k_col_off = ((lane >> 3) & 1) * 8;
        const int p_row = lane & 15;
        const int p_col_off = (lane >> 4) * 8;
        const int v_row_off = (mi & 1) * 8 + rr;
        const int v_col_base = warp * (D / 4) + (mi >> 1) * 8;

        for (int base = p_begin; base < p_end; base += kMmaChunk) {
            load_kv(sm.ks, sm.vs, base, p_end, tid);
            __syncthreads();

            // S = Q @ K^T: warp w scores keys [8*w, 8*w + 8) across the tile's 16 rows.
            float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < D; k += 16) {
                unsigned a_frag[4];
                unsigned b_frag[2];
                inference::mma::ldsm_x4(
                    inference::mma::smem_addr(&sm.qs[q_row][k + q_col_off]), a_frag);
                inference::mma::ldsm_x2(
                    inference::mma::smem_addr(&sm.ks[warp * 8 + k_row_off][k + k_col_off]),
                    b_frag);
                inference::mma::mma_16816(s4, a_frag, b_frag[0], b_frag[1]);
            }
            sm.ss[g][warp * 8 + 2 * c] = s4[0];
            sm.ss[g][warp * 8 + 2 * c + 1] = s4[1];
            sm.ss[g + 8][warp * 8 + 2 * c] = s4[2];
            sm.ss[g + 8][warp * 8 + 2 * c + 1] = s4[3];
            __syncthreads();

            // Online softmax over 32 keys per row (base-2 exp matching pre-scaled Q).
            const int pos = base + lane;
#pragma unroll
            for (int i = warp; i < kMmaRows; i += 4) {
                const bool vis = (m0 + i < total_rows) && (pos >= sm.r_first[i]) &&
                                 (pos < sm.r_end[i]);
                const float val = vis ? sm.ss[i][lane] : -INFINITY;
                const float mx = kv_decode::warp_max_a(val);
                const float mold = sm.rm[i];
                const float mnew = fmaxf(mold, mx);
                __syncwarp();  // every lane has read sm.rm[i] before lane 0 writes mnew
                const float p = (val == -INFINITY) ? 0.0f : exp2f(val - mnew);
                const float alpha =
                    (mold == -INFINITY || mnew == -INFINITY) ? 0.0f : exp2f(mold - mnew);
                ps[i * kMmaProbLD + lane] = __float2half_rn(p);
                const float l = kv_decode::warp_sum_a(p);
                if (lane == 0) {
                    sm.ra[i] = alpha;
                    sm.rl[i] = fmaf(sm.rl[i], alpha, l);
                    sm.rm[i] = mnew;
                }
            }
            __syncthreads();

            // O = O * alpha + P @ V: warp w owns dims [w * D/4, (w + 1) * D/4).
            const float ag0 = sm.ra[g];
            const float ag1 = sm.ra[g + 8];
#pragma unroll
            for (int n = 0; n < kNT; ++n) {
                acc[n][0] *= ag0;
                acc[n][1] *= ag0;
                acc[n][2] *= ag1;
                acc[n][3] *= ag1;
            }
#pragma unroll
            for (int kk = 0; kk < kMmaChunk; kk += 16) {
                unsigned a_frag[4];
                inference::mma::ldsm_x4(
                    inference::mma::smem_addr(&ps[p_row * kMmaProbLD + kk + p_col_off]), a_frag);
#pragma unroll
                for (int n = 0; n < kNT; n += 2) {
                    unsigned b_frag[4];
                    inference::mma::ldsm_x4_trans(
                        inference::mma::smem_addr(&sm.vs[kk + v_row_off][v_col_base + n * 8]),
                        b_frag);
                    inference::mma::mma_16816(acc[n], a_frag, b_frag[0], b_frag[1]);
                    inference::mma::mma_16816(acc[n + 1], a_frag, b_frag[2], b_frag[3]);
                }
            }
            __syncthreads();
        }
    }

    // Write partials in the exact layout of attn_part_k (natural-log row max).
    const size_t n_cells = (size_t)m * n_kv_head * max_splits;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int i = g + 8 * hr;
        const int m_idx = m0 + i;
        if (m_idx >= total_rows) {
            continue;
        }
        const int t = m_idx / G;
        const int hg = m_idx % G;
        const size_t cell = ((size_t)t * n_kv_head + kvh) * max_splits + s;
        float *ml = part + cell * G * 2;
        float *ac = part + n_cells * G * 2 + cell * G * D + (size_t)hg * D;
        if (warp == 0 && c == 0) {
            const float rm_i = sm.rm[i];
            ml[hg * 2] = (rm_i == -INFINITY) ? -INFINITY : rm_i * kLn2;
            ml[hg * 2 + 1] = sm.rl[i];
        }
#pragma unroll
        for (int n = 0; n < kNT; ++n) {
            const int d = warp * (D / 4) + n * 8 + 2 * c;
            ac[d] = acc[n][2 * hr];
            ac[d + 1] = acc[n][2 * hr + 1];
        }
    }
#else
    (void)q;
    (void)part;
    (void)m;
    (void)n_head;
    (void)n_kv_head;
    (void)max_splits;
    (void)kv_len;
    (void)window;
    (void)batch_first;
    (void)batch_end;
    (void)chunk;
    (void)n_active;
    (void)scale;
    (void)load_kv;
    __trap();
#endif /* defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 */
}

// Per-device cached runtime capability gate shared across FP16 and quantized MMA callers.
inline bool device_supports_mma_sm80() {
    static std::atomic<int> cap[64];  // 0 unknown, 1 supported, -1 unsupported
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return false;
    }
    const int cached = cap[dev].load(std::memory_order_acquire);
    if (cached != 0) {
        return cached > 0;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const int ok = (major >= 8) ? 1 : -1;
    cap[dev].store(ok, std::memory_order_release);
    return ok > 0;
}

// Sets MaxShared carveout once per (Tag, device), skipping active stream capture.
template <typename Tag>
inline void ensure_mma_max_shared_carveout(const void *kernel, cudaStream_t s) {
    static std::atomic<int> carved[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    if (carved[dev].load(std::memory_order_acquire) != 0) {
        return;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_status) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (cap_status != cudaStreamCaptureStatusNone) {
        return;
    }
    const cudaError_t err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err == cudaSuccess) {
        carved[dev].store(1, std::memory_order_release);
        return;
    }
    (void)cudaGetLastError();
    if (err != cudaErrorStreamCaptureUnsupported && err != cudaErrorStreamCaptureInvalidated) {
        carved[dev].store(-1, std::memory_order_release);
    }
}

}  // namespace fifi_attn_mma

#endif /* INFERENCE_CUDA_RESIDENT_ATTN_DECODE_MMA_CUH */
