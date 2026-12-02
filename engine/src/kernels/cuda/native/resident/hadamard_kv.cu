/* Opt-in post-RoPE / relative-attention orthogonal Walsh-Hadamard KV transforms and real
 * nibble-packed symmetric Int4G32 KV storage + direct split-K decode attention.
 *
 * Mathematical identities:
 *   Forward:  R x   = H_d (D x),  where H_d is normalized Sylvester Walsh-Hadamard (H_d^T = H_d,
 *                                 H_d^2 = I) and D = diag(±1) is deterministic from sign_seed
 *                                 (D = I when sign_seed == 0).
 *   Inverse:  R^T y = D (H_d y),  satisfying R^T (R x) = D H_d^2 D x = x.
 *   Gated attention:  O_out = (O_rot R^T) * sigmoid(gate) = ((sum_j p_j V_j) R R^T) * sigmoid(gate).
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/hadamard_kv.h"

namespace {

constexpr int kGroup = 32;
constexpr int kMaxHeads = 256;
constexpr int kMaxKvHeads = 64;
constexpr int kMaxRows = 65535;
constexpr int kMaxCells = (1 << 30) - 1;
constexpr int kMaxSplits = 128;
constexpr int kStatusInvalidStepState = 4;

__device__ __forceinline__ float rademacher_sign(uint64_t seed, int idx) {
    if (seed == 0ULL) return 1.0f;
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(idx + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float fmax_nan(float a, float b) {
    const float m = fmaxf(a, b);
    const float n = (b != b) ? b : m;
    return (a != a) ? a : n;
}

__device__ __forceinline__ float fmin_nan(float a, float b) {
    const float m = fminf(a, b);
    const float n = (b != b) ? b : m;
    return (a != a) ? a : n;
}

__device__ __forceinline__ float warp_max_a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmax_nan(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_min_a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmin_nan(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

/* Normalized orthogonal FWHT of length D (D in {128, 256}), one thread per channel d = threadIdx.x.
 * Stages 0..4 run inside each warp via __shfl_xor_sync; stages 5..(log2(D)-1) cross warps via smem. */
template <int D>
__device__ __forceinline__ float fwht_block(float v, float *smem) {
    const int d = threadIdx.x;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, stride);
        v = ((d & stride) == 0) ? (v + other) : (other - v);
    }
    smem[d] = v;
    __syncthreads();
#pragma unroll
    for (int stride = 32; stride < D; stride <<= 1) {
        const float other = smem[d ^ stride];
        const float next = ((d & stride) == 0) ? (v + other) : (other - v);
        __syncthreads();
        smem[d] = next;
        v = next;
        __syncthreads();
    }
    constexpr float kNorm = (D == 256) ? 0.0625f : 0.08838834764831844f;  // 1/sqrt(D)
    return v * kNorm;
}

template <int D>
__global__ void hadamard_rows_k(float *x, const float *proj, uint64_t sign_seed, int n_head, int ld,
                                int inverse) {
    __shared__ float smem[D];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const size_t idx = ((size_t)t * n_head + h) * D + d;
    float v = x[idx];
    const float sgn = rademacher_sign(sign_seed, d);
    if (!inverse) {
        v = fwht_block<D>(v * sgn, smem);
    } else {
        v = fwht_block<D>(v, smem) * sgn;
        if (proj != nullptr) {
            const float g = proj[(size_t)t * ld + (size_t)h * 2 * D + D + d];
            v *= 1.0f / (1.0f + expf(-g));
        }
    }
    x[idx] = v;
}

__device__ __forceinline__ int quant_sym(float x, float s, unsigned short bits, int qmax) {
    if (bits == 0) return 0;
    const int q = __float2int_rn(__fdiv_rn(x, s));
    return max(-qmax, min(qmax, q));
}

__global__ void kv_int4_carrier_k(inference_cuda_kv_int4_carrier_args a) {
    const int kvh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const long long base = a.pos_dev != nullptr ? (long long)(*(const int *)a.pos_dev)
                                                : (long long)a.pos0;
    if (base < 0 || base + a.rows > (long long)a.cells) {
        if (a.status != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            atomicOr((int *)a.status, kStatusInvalidStepState);
        }
        return;
    }
    const long long abs_pos = base + t;
    const int qmax = (a.sink_tokens > 0 && abs_pos < (long long)a.sink_tokens) ? 127 : 7;
    const float qmax_f = (float)qmax;
    const int groups = a.head_dim / kGroup;
    const size_t cell = (size_t)abs_pos;
    const size_t in_at = ((size_t)t * a.n_kv_head + kvh) * a.head_dim + d;
    const size_t code_at = (size_t)kvh * a.cells * a.head_dim + cell * a.head_dim + d;
    const size_t scale_at = (size_t)kvh * a.cells * groups + cell * groups + d / kGroup;

    const float kx = ((const float *)a.k)[in_at];
    const float vx = ((const float *)a.v)[in_at];
    const float kmax = warp_max_a(fabsf(kx));
    const float vmax = warp_max_a(fabsf(vx));
    const unsigned short ks = __half_as_ushort(__float2half_rn(__fdiv_rn(kmax, qmax_f)));
    const unsigned short vs = __half_as_ushort(__float2half_rn(__fdiv_rn(vmax, qmax_f)));
    const float kden = __half2float(__ushort_as_half(ks));
    const float vden = __half2float(__ushort_as_half(vs));

    ((signed char *)a.k_codes)[code_at] = (signed char)quant_sym(kx, kden, ks, qmax);
    ((signed char *)a.v_codes)[code_at] = (signed char)quant_sym(vx, vden, vs, qmax);
    if ((d & (kGroup - 1)) == 0) {
        ((unsigned short *)a.k_scales)[scale_at] = ks;
        ((unsigned short *)a.v_scales)[scale_at] = vs;
    }
}

template <int D>
__global__ void kv_asym4_fp16_k(inference_cuda_kv_asym4_fp16_args a) {
    __shared__ float smem[D];
    const int kvh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const long long base = a.pos_dev != nullptr ? (long long)(*(const int *)a.pos_dev)
                                                : (long long)a.pos0;
    if (base < 0 || base + a.rows > (long long)a.cells) {
        if (a.status != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            atomicOr((int *)a.status, kStatusInvalidStepState);
        }
        return;
    }
    const size_t cell = (size_t)(base + t);
    // Fp16 KV layout is [position][kv head][head_dim] (see state_layout.rs and attn_decode.cu).
    const size_t idx = (cell * (size_t)a.n_kv_head + (size_t)kvh) * D + d;
    __half *kc = (__half *)a.k_cache;
    __half *vc = (__half *)a.v_cache;
    const float sgn = rademacher_sign(a.sign_seed, d);

    auto roundtrip_asym4 = [&](float x) -> __half {
        const float r = fwht_block<D>(x * sgn, smem);
        const float mn = warp_min_a(r);
        const float mx = warp_max_a(r);
        const __half hmin = __float2half_rn(mn);
        const float fmin = __half2float(hmin);
        const __half hscale = __float2half_rn(__fdiv_rn(fmaxf(mx - fmin, 0.0f), 15.0f));
        const unsigned short sbits = __half_as_ushort(hscale);
        const float fscale = __half2float(hscale);
        const int q = (sbits == 0) ? 0 : max(0, min(15, __float2int_rn(__fdiv_rn(r - fmin, fscale))));
        return __float2half_rn(fmaf((float)q, fscale, fmin));
    };

    const __half kq = roundtrip_asym4(__half2float(kc[idx]));
    __syncthreads();
    const __half vq = roundtrip_asym4(__half2float(vc[idx]));
    kc[idx] = kq;
    vc[idx] = vq;
}

template <int D>
__global__ void kv4_pack_k(inference_cuda_kv4_pack_args a) {
    __shared__ float smem[D];
    __shared__ unsigned char qk_nib[D];
    __shared__ unsigned char qv_nib[D];
    const int kvh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const size_t cell = (size_t)((long long)a.pos0 + t);
    const size_t in_at = ((size_t)t * a.n_kv_head + kvh) * D + d;

    float kx = ((const float *)a.k)[in_at];
    float vx = ((const float *)a.v)[in_at];
    if (a.sign_seed != INFERENCE_CUDA_HADAMARD_SKIP_SEED) {
        const float sgn = rademacher_sign(a.sign_seed, d);
        kx = fwht_block<D>(kx * sgn, smem);
        __syncthreads();
        vx = fwht_block<D>(vx * sgn, smem);
    }

    const float kmax = warp_max_a(fabsf(kx));
    const float vmax = warp_max_a(fabsf(vx));
    const unsigned short ks = __half_as_ushort(__float2half_rn(__fdiv_rn(kmax, 7.0f)));
    const unsigned short vs = __half_as_ushort(__float2half_rn(__fdiv_rn(vmax, 7.0f)));
    const float kden = __half2float(__ushort_as_half(ks));
    const float vden = __half2float(__ushort_as_half(vs));

    qk_nib[d] = (unsigned char)(quant_sym(kx, kden, ks, 7) + 8);
    qv_nib[d] = (unsigned char)(quant_sym(vx, vden, vs, 7) + 8);
    __syncthreads();

    if (d < D / 2) {
        const size_t pack_at = ((size_t)kvh * a.cells + cell) * (D / 2) + d;
        ((unsigned char *)a.k_packed)[pack_at] =
            (unsigned char)((qk_nib[2 * d] & 0x0Fu) | ((qk_nib[2 * d + 1] & 0x0Fu) << 4));
        ((unsigned char *)a.v_packed)[pack_at] =
            (unsigned char)((qv_nib[2 * d] & 0x0Fu) | ((qv_nib[2 * d + 1] & 0x0Fu) << 4));
    }
    if ((d & (kGroup - 1)) == 0) {
        const int groups = D / kGroup;
        const size_t scale_at = ((size_t)kvh * a.cells + cell) * groups + d / kGroup;
        ((unsigned short *)a.k_scales)[scale_at] = ks;
        ((unsigned short *)a.v_scales)[scale_at] = vs;
    }
}

/* Split-K direct 4-bit nibble decode attention:
 * One block per (query_head, split), D/2 threads (one byte = 2 channels per thread) so each
 * thread loads ONE packed uint8_t per cached token for K and V (half the HBM payload of Int8!). */
template <int D>
__global__ void attn_decode_q4_part_k(inference_cuda_attn_decode_q4_args a) {
    constexpr int kHalfD = D / 2;
    constexpr int kWarps = kHalfD / 32;  // 4 warps for D=256, 2 warps for D=128
    __shared__ float s_dot[kWarps];

    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;  // 0 .. D/2 - 1 (handles channels 2*tid and 2*tid+1)
    const int g = a.n_head / a.n_kv_head;
    const int kvh = h / g;
    const int c0 = 2 * tid;
    const int grp = c0 / kGroup;
    const int groups = D / kGroup;

    const float *q_ptr = (const float *)a.q + (size_t)h * D;
    const float q0 = q_ptr[c0] * a.scale;
    const float q1 = q_ptr[c0 + 1] * a.scale;

    const int chunk = (a.kv_len + a.splits - 1) / a.splits;
    const int start = sp * chunk;
    const int end = min(start + chunk, a.kv_len);

    const unsigned char *kp_base = (const unsigned char *)a.k_packed + (size_t)kvh * a.cells * kHalfD;
    const unsigned short *ks_base = (const unsigned short *)a.k_scales + (size_t)kvh * a.cells * groups;
    const unsigned char *vp_base = (const unsigned char *)a.v_packed + (size_t)kvh * a.cells * kHalfD;
    const unsigned short *vs_base = (const unsigned short *)a.v_scales + (size_t)kvh * a.cells * groups;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const int warp = tid / 32;
    const int lane = tid & 31;

    for (int j = start; j < end; ++j) {
        const unsigned char kb = kp_base[(size_t)j * kHalfD + tid];
        const float ks = __half2float(__ushort_as_half(ks_base[(size_t)j * groups + grp]));
        const float k0 = (float)((int)(kb & 0x0Fu) - 8) * ks;
        const float k1 = (float)((int)(kb >> 4) - 8) * ks;

        float partial = warp_sum(q0 * k0 + q1 * k1);
        if (lane == 0) s_dot[warp] = partial;
        __syncthreads();
        float score = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) score += s_dot[w];

        const float new_m = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
        const float w_j = expf(score - new_m);
        m_max = new_m;
        l_sum = l_sum * alpha + w_j;

        const unsigned char vb = vp_base[(size_t)j * kHalfD + tid];
        const float vs = __half2float(__ushort_as_half(vs_base[(size_t)j * groups + grp]));
        const float v0 = (float)((int)(vb & 0x0Fu) - 8) * vs;
        const float v1 = (float)((int)(vb >> 4) - 8) * vs;
        acc0 = fmaf(w_j, v0, acc0 * alpha);
        acc1 = fmaf(w_j, v1, acc1 * alpha);
        __syncthreads();
    }

    float *dst = (float *)a.part + ((size_t)h * a.splits + sp) * (2 + D);
    if (tid == 0) {
        dst[0] = m_max;
        dst[1] = l_sum;
    }
    dst[2 + c0] = acc0;
    dst[2 + c0 + 1] = acc1;
}

template <int D>
__global__ void attn_decode_q4_combine_k(inference_cuda_attn_decode_q4_args a) {
    __shared__ float s_m[kMaxSplits];
    __shared__ float s_l[kMaxSplits];
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const float *src = (const float *)a.part + (size_t)h * a.splits * (2 + D);

    if (d < a.splits) {
        s_m[d] = src[(size_t)d * (2 + D) + 0];
        s_l[d] = src[(size_t)d * (2 + D) + 1];
    }
    __syncthreads();

    float M = -INFINITY;
    for (int s = 0; s < a.splits; ++s) M = fmaxf(M, s_m[s]);
    float L = 0.0f;
    float A = 0.0f;
    for (int s = 0; s < a.splits; ++s) {
        if (s_l[s] > 0.0f && s_m[s] != -INFINITY) {
            const float w = expf(s_m[s] - M);
            L += s_l[s] * w;
            A += src[(size_t)s * (2 + D) + 2 + d] * w;
        }
    }
    ((float *)a.out)[(size_t)h * D + d] = (L > 0.0f) ? (A / L) : 0.0f;
}

bool aligned(const void *p, size_t n) { return ((uintptr_t)p & (n - 1)) == 0; }

}  // namespace

extern "C" int inference_cuda_hadamard_rows_launch(const inference_cuda_hadamard_rows_args *a,
                                                   void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (a == nullptr || a->x == nullptr || !aligned(a->x, 4) ||
            (a->proj != nullptr && !aligned(a->proj, 4)) ||
            a->rows < 1 || a->rows > kMaxRows || a->n_head < 1 || a->n_head > kMaxHeads ||
            (a->head_dim != 128 && a->head_dim != 256) ||
            (a->inverse != 0 && a->inverse != 1) || a->reserved != 0 ||
            (a->proj != nullptr && a->ld < a->n_head * 2 * a->head_dim)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const dim3 grid((unsigned)a->n_head, (unsigned)a->rows);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (a->head_dim == 256) {
            hadamard_rows_k<256><<<grid, 256, 0, s>>>((float *)a->x, (const float *)a->proj,
                                                      a->sign_seed, a->n_head, a->ld, a->inverse);
        } else {
            hadamard_rows_k<128><<<grid, 128, 0, s>>>((float *)a->x, (const float *)a->proj,
                                                      a->sign_seed, a->n_head, a->ld, a->inverse);
        }
        Failure f;
        f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, f.stage);
        return (int)f.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_kv_int4_carrier_launch(const inference_cuda_kv_int4_carrier_args *a,
                                                     void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (a == nullptr || a->k == nullptr || a->v == nullptr || a->k_codes == nullptr ||
            a->k_scales == nullptr || a->v_codes == nullptr || a->v_scales == nullptr ||
            !aligned(a->k, 4) || !aligned(a->v, 4) || !aligned(a->k_codes, 4) ||
            !aligned(a->k_scales, 4) || !aligned(a->v_codes, 4) || !aligned(a->v_scales, 4) ||
            (a->pos_dev != nullptr && (!aligned(a->pos_dev, 4) || a->status == nullptr || !aligned(a->status, 4))) ||
            a->rows < 1 || a->rows > kMaxRows || a->n_kv_head < 1 || a->n_kv_head > kMaxKvHeads ||
            (a->head_dim != 128 && a->head_dim != 256) || a->cells < 1 || a->cells > kMaxCells ||
            a->sink_tokens < 0 ||
            (a->pos_dev == nullptr && (a->pos0 < 0 || (long long)a->pos0 + a->rows > a->cells))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const dim3 grid((unsigned)a->n_kv_head, (unsigned)a->rows);
        kv_int4_carrier_k<<<grid, (unsigned)a->head_dim, 0, static_cast<cudaStream_t>(stream)>>>(*a);
        Failure f;
        f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, f.stage);
        return (int)f.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_kv_asym4_fp16_launch(const inference_cuda_kv_asym4_fp16_args *a,
                                                   void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (a == nullptr || a->k_cache == nullptr || a->v_cache == nullptr ||
            !aligned(a->k_cache, 4) || !aligned(a->v_cache, 4) ||
            (a->pos_dev != nullptr && (!aligned(a->pos_dev, 4) || a->status == nullptr || !aligned(a->status, 4))) ||
            a->rows < 1 || a->rows > kMaxRows || a->n_kv_head < 1 || a->n_kv_head > kMaxKvHeads ||
            (a->head_dim != 128 && a->head_dim != 256) || a->cells < 1 || a->cells > kMaxCells ||
            a->reserved != 0 ||
            (a->pos_dev == nullptr && (a->pos0 < 0 || (long long)a->pos0 + a->rows > a->cells))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const dim3 grid((unsigned)a->n_kv_head, (unsigned)a->rows);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (a->head_dim == 256) {
            kv_asym4_fp16_k<256><<<grid, 256, 0, s>>>(*a);
        } else {
            kv_asym4_fp16_k<128><<<grid, 128, 0, s>>>(*a);
        }
        Failure f;
        f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, f.stage);
        return (int)f.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_kv4_pack_launch(const inference_cuda_kv4_pack_args *a, void *stream,
                                              int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (a == nullptr || a->k == nullptr || a->v == nullptr || a->k_packed == nullptr ||
            a->k_scales == nullptr || a->v_packed == nullptr || a->v_scales == nullptr ||
            !aligned(a->k, 4) || !aligned(a->v, 4) || !aligned(a->k_packed, 4) ||
            !aligned(a->k_scales, 4) || !aligned(a->v_packed, 4) || !aligned(a->v_scales, 4) ||
            a->pos0 < 0 || a->rows < 1 || a->rows > kMaxRows || a->n_kv_head < 1 ||
            a->n_kv_head > kMaxKvHeads || (a->head_dim != 128 && a->head_dim != 256) ||
            a->cells < 1 || a->cells > kMaxCells || (long long)a->pos0 + a->rows > a->cells ||
            a->reserved != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const dim3 grid((unsigned)a->n_kv_head, (unsigned)a->rows);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (a->head_dim == 256) {
            kv4_pack_k<256><<<grid, 256, 0, s>>>(*a);
        } else {
            kv4_pack_k<128><<<grid, 128, 0, s>>>(*a);
        }
        Failure f;
        f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, f.stage);
        return (int)f.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_decode_q4_launch(const inference_cuda_attn_decode_q4_args *a,
                                                    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (a == nullptr || a->q == nullptr || a->k_packed == nullptr || a->k_scales == nullptr ||
            a->v_packed == nullptr || a->v_scales == nullptr || a->part == nullptr ||
            a->out == nullptr || !aligned(a->q, 4) || !aligned(a->k_packed, 4) ||
            !aligned(a->k_scales, 4) || !aligned(a->v_packed, 4) || !aligned(a->v_scales, 4) ||
            !aligned(a->part, 4) || !aligned(a->out, 4) ||
            !isfinite(a->scale) || a->scale <= 0.0f || a->n_head < 1 || a->n_head > kMaxHeads ||
            a->n_kv_head < 1 || a->n_kv_head > kMaxKvHeads || (a->n_head % a->n_kv_head) != 0 ||
            (a->head_dim != 128 && a->head_dim != 256) || a->cells < 1 || a->cells > kMaxCells ||
            a->kv_len < 1 || a->kv_len > a->cells || a->splits < 1 || a->splits > kMaxSplits ||
            a->reserved != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const dim3 pgrid((unsigned)a->n_head, (unsigned)a->splits);
        Failure f;
        if (a->head_dim == 256) {
            attn_decode_q4_part_k<256><<<pgrid, 128, 0, s>>>(*a);
            f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (f.ok()) {
                attn_decode_q4_combine_k<256><<<(unsigned)a->n_head, 256, 0, s>>>(*a);
                f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        } else {
            attn_decode_q4_part_k<128><<<pgrid, 64, 0, s>>>(*a);
            f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (f.ok()) {
                attn_decode_q4_combine_k<128><<<(unsigned)a->n_head, 128, 0, s>>>(*a);
                f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        }
        report_stage(out_stage, f.stage);
        return (int)f.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
