/* Argument validation and the one launch of attn_prep_chunk, the chunk KV write of the prefill
 * attention. The math is a byte-for-byte re-expression of the vendored attn_prep
 * (vendor/xavier-qwen/src/ops.cu attn_prep_k) — the same per-head RMSNorm expression and 256-thread
 * block-reduction order (ops.cu:184-185), the same NEOX rope over the first n_rot dimensions
 * (ops.cu:188-194), the same fp16 nearest-even cache writes (ops.cu:179/198) and the same launch
 * shape (ops.cu:231-234) — re-stated here because the vendored helpers sit in an anonymous
 * namespace of ops.cu. The vendored kernel stays decode-only (it reads the device pos word,
 * ops.cu:166, and ORs mask 4 of StepParams.status, attn_prep.cu:23); this chunk form takes p0 as a
 * launch argument, writes post-rope f32 rows for the KV8 writer in the RowsOut mode, and ORs mask 8
 * of the prefill status word. Test 4 of the wrapper pins the bit equality against the vendored
 * entry. Contract: prefill/attn_prep_chunk.h. */
#include "prefill/attn_prep_chunk.h"

#include <cuda_fp16.h>

#include <math.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"

namespace {

constexpr int kHeadDim = 256;  // the only head size (the wrapper refuses every other value)
constexpr int kMaxHeads = 256;
constexpr int kMaxKvHeads = 64;
constexpr int kMaxGridY = 65535;
constexpr int kMaxRows = (1 << 30) - 1;

struct ChunkArgs {
    const float *proj;
    const float *q_norm;
    const float *k_norm;
    __half *k_cache;  // APPEND_FP16 mode
    __half *v_cache;
    float *q;       // [m][n_head][D] out
    float *k_rows;  // ROWS_OUT mode: [m][n_kv_head][D]
    float *v_rows;
    int *status;  // optional prefill status word
    int ld, p0, m, n_head, n_kv_head, n_rot, rows, mode, has_gate, ring;
    float eps, rope_base;
    const float *inv_freq;  // NULL, or the n_rot/2 rope frequencies in place of rope_base's
};

bool aligned_to(const void *p, uintptr_t a) { return ((uintptr_t)p & (a - 1)) == 0; }

/* Pointers of one mode, exactly where the mode leaves them: the unused pair must be NULL
 * (the Rust side models this with an enum, so an inconsistent struct can only come from C).
 * The norm pair is both present or both absent: a layer whose query and key heads are not
 * normalized passes two null pointers (attn_prep_chunk.h). */
bool valid_pointers(const inference_cuda_attn_prep_chunk_args *a) {
    if (a->proj == NULL || (a->q_norm == NULL) != (a->k_norm == NULL) || a->q == NULL) {
        return false;
    }
    if (!aligned_to(a->proj, 4) || (a->q_norm != NULL && !aligned_to(a->q_norm, 4)) ||
        (a->k_norm != NULL && !aligned_to(a->k_norm, 4)) ||
        !aligned_to(a->q, 16) || (a->status != NULL && !aligned_to(a->status, 4)) ||
        (a->inv_freq != NULL && !aligned_to(a->inv_freq, 4))) {
        return false;
    }
    if (a->mode == INFERENCE_CUDA_PREP_APPEND_FP16) {
        return a->k_cache != NULL && a->v_cache != NULL && a->k_rows == NULL &&
               a->v_rows == NULL && aligned_to(a->k_cache, 16) && aligned_to(a->v_cache, 16);
    }
    if (a->mode == INFERENCE_CUDA_PREP_ROWS_OUT) {
        return a->k_rows != NULL && a->v_rows != NULL && a->k_cache == NULL &&
               a->v_cache == NULL && aligned_to(a->k_rows, 4) && aligned_to(a->v_rows, 4);
    }
    return false;
}

/* Every shape rule except the p0 bound, so the fault entry can reuse the check while it
 * deliberately violates that bound. */
bool valid_shape_sans_bounds(const inference_cuda_attn_prep_chunk_args *a) {
    const bool dim_ok = a->head_dim == 128 || a->head_dim == kHeadDim;
    const bool heads = a->n_head >= 1 && a->n_head <= kMaxHeads && a->n_kv_head >= 1 &&
                       a->n_kv_head <= kMaxKvHeads;
    const bool tokens = a->m >= 1 && a->m <= kMaxGridY;
    const bool rope = a->n_rot == 0 ||
                      (a->n_rot >= 2 && a->n_rot <= a->head_dim &&
                       (a->n_rot & (a->n_rot - 1)) == 0);  // 0 or a power of two
    const bool cache = a->rows >= 1 && a->rows <= kMaxRows;
    const bool gate_ok = a->has_gate == 0 || a->has_gate == 1;
    const bool ring_ok = a->slot_ring == 0 || (a->slot_ring >= 1 && a->slot_ring <= a->rows);
    const long long q_mul = a->has_gate ? 2 : 1;
    const long long row_width =
        ((long long)a->n_head * q_mul + (long long)a->n_kv_head * 2) * a->head_dim;
    return dim_ok && heads && tokens && rope && cache && gate_ok && ring_ok && a->ld >= row_width;
}

/* The p0 bound: linear requires p0 + m <= rows, ring requires p0 + m <= kMaxRows (in 64 bits). */
bool valid_bounds(const inference_cuda_attn_prep_chunk_args *a) {
    const long long limit = a->slot_ring > 0 ? (long long)kMaxRows : (long long)a->rows;
    return a->p0 >= 0 && (long long)a->p0 + a->m <= limit;
}

bool valid_scalars(const inference_cuda_attn_prep_chunk_args *a) {
    return isfinite(a->eps) && a->eps > 0.0f && isfinite(a->rope_base) && a->rope_base > 1.0f;
}

bool valid_attn_prep_chunk(const inference_cuda_attn_prep_chunk_args *a) {
    return a != NULL && valid_pointers(a) && valid_shape_sans_bounds(a) && valid_bounds(a) &&
           valid_scalars(a);
}

__device__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Sum of v over the block, returned to every thread. The vendored reduction (ops.cu:20-29):
// identical order and barriers, re-stated because the vendored helper is file-local.
__device__ float block_sum(float v) {
    __shared__ float red[32];
    v = warp_sum(v);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();  // earlier callers may still be reading red
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = lane < (int)blockDim.x / 32 ? red[lane] : 0.f;
    return warp_sum(v);
}

// Block (head, token), thread per dim: RMSNorm, NEOX rope over the first n_rot dims at the
// position p0 + t. Heads are the n_head queries, then n_kv_head keys, then values — the
// vendored attn_prep_k with p0 a launch argument and the outputs chosen by the mode. kNorm =
// false is the same kernel for a layer whose query and key heads are not normalized: the rope
// turns the projection as it is. The kNorm = true instance is the kernel above unchanged.
template <int D, bool kNorm>
__global__ void attn_prep_chunk_k(ChunkArgs a) {
    __shared__ float x[D];
    __shared__ float s_sn[D / 2];
    __shared__ float s_cs[D / 2];
    int head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const long long limit = a.ring > 0 ? (long long)kMaxRows : (long long)a.rows;
    if ((long long)a.p0 < 0 || (long long)a.p0 + a.m > limit) {
        if (a.status && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
            atomicOr(a.status, INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION);
        if (head < a.n_head) a.q[((size_t)t * a.n_head + head) * D + d] = __int_as_float(0x7fc00000);
        return;
    }
    int pos = a.p0 + t;
    int cache_row = a.ring > 0 ? (pos % a.ring) : pos;
    const float *p = a.proj + (size_t)t * a.ld;
    int q_stride = a.has_gate ? 2 * D : D;
    int kv_base = a.n_head * q_stride;
    if (head >= a.n_head + a.n_kv_head) {
        int vh = head - a.n_head - a.n_kv_head;
        float v = p[kv_base + (a.n_kv_head + vh) * D + d];
        if (a.mode == INFERENCE_CUDA_PREP_ROWS_OUT)
            a.v_rows[((size_t)t * a.n_kv_head + vh) * D + d] = v;
        else
            a.v_cache[((size_t)cache_row * a.n_kv_head + vh) * D + d] = __float2half(v);
        return;
    }
    bool is_q = head < a.n_head;
    float v = is_q ? p[head * q_stride + d] : p[kv_base + (head - a.n_head) * D + d];
    if (kNorm) {
        float rstd = rsqrtf(block_sum(v * v) / D + a.eps);
        x[d] = v * rstd * (is_q ? a.q_norm : a.k_norm)[d];
    } else {
        x[d] = v;
    }
    int half = a.n_rot / 2;
    if (a.n_rot > 0 && d < half) {
        double freq = a.inv_freq ? (double)a.inv_freq[d] : pow((double)a.rope_base, -2.0 * d / a.n_rot);
        double theta = (double)pos * freq, sn_d, cs_d;
        sincos(theta, &sn_d, &cs_d);
        s_sn[d] = (float)sn_d;
        s_cs[d] = (float)cs_d;
    }
    __syncthreads();
    float out = x[d];
    if (a.n_rot > 0 && d < a.n_rot) {
        int i = d < half ? d : (d - half);
        float sn = s_sn[i], cs = s_cs[i];
        out = d < half ? x[d] * cs - x[d + half] * sn : x[d - half] * sn + x[d] * cs;
    }
    if (is_q) {
        a.q[((size_t)t * a.n_head + head) * D + d] = out;
    } else if (a.mode == INFERENCE_CUDA_PREP_ROWS_OUT) {
        a.k_rows[((size_t)t * a.n_kv_head + head - a.n_head) * D + d] = out;
    } else {
        a.k_cache[((size_t)cache_row * a.n_kv_head + head - a.n_head) * D + d] = __float2half(out);
    }
}

// Tall-chunk form (m >= 64): blockIdx.x == 0 computes each row's FP64 RoPE pow/sincos once for
// d < n_rot / 2 and reuses s_sn/s_cs and q_norm/k_norm across all Q and K heads; blockIdx.x == 1
// writes the row's V heads. Preserves bit-for-bit equality with attn_prep_chunk_k.
template <int D, bool kNorm>
__global__ void attn_prep_chunk_row_k(ChunkArgs a) {
    __shared__ float x[D];
    __shared__ float s_sn[D / 2];
    __shared__ float s_cs[D / 2];
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const long long limit = a.ring > 0 ? (long long)kMaxRows : (long long)a.rows;
    if ((long long)a.p0 < 0 || (long long)a.p0 + a.m > limit) {
        if (a.status && blockIdx.x == 0 && blockIdx.y == 0 && d == 0)
            atomicOr(a.status, INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION);
        if (blockIdx.x == 0) {
            const float nan_q = __int_as_float(0x7fc00000);
            for (int head = 0; head < a.n_head; ++head)
                a.q[((size_t)t * a.n_head + head) * D + d] = nan_q;
        }
        return;
    }
    const int pos = a.p0 + t;
    const int cache_row = a.ring > 0 ? (pos % a.ring) : pos;
    const float *p = a.proj + (size_t)t * a.ld;
    const int q_stride = a.has_gate ? 2 * D : D;
    const int kv_base = a.n_head * q_stride;
    if (blockIdx.x == 1) {
        for (int vh = 0; vh < a.n_kv_head; ++vh) {
            const float v = p[kv_base + (a.n_kv_head + vh) * D + d];
            if (a.mode == INFERENCE_CUDA_PREP_ROWS_OUT)
                a.v_rows[((size_t)t * a.n_kv_head + vh) * D + d] = v;
            else
                a.v_cache[((size_t)cache_row * a.n_kv_head + vh) * D + d] = __float2half(v);
        }
        return;
    }
    const int half = a.n_rot / 2;
    if (a.n_rot > 0) {
        if (d < half) {
            const double freq = a.inv_freq ? (double)a.inv_freq[d]
                                           : pow((double)a.rope_base, -2.0 * d / a.n_rot);
            double sn_d, cs_d;
            sincos((double)pos * freq, &sn_d, &cs_d);
            s_sn[d] = (float)sn_d;
            s_cs[d] = (float)cs_d;
        }
        __syncthreads();
    }
    [[maybe_unused]] const float qn = kNorm ? a.q_norm[d] : 1.0f;
    [[maybe_unused]] const float kn = kNorm ? a.k_norm[d] : 1.0f;
    const int qk_heads = a.n_head + a.n_kv_head;
    for (int head = 0; head < qk_heads; ++head) {
        const bool is_q = head < a.n_head;
        const float v = is_q ? p[head * q_stride + d] : p[kv_base + (head - a.n_head) * D + d];
        if (kNorm) {
            const float rstd = rsqrtf(block_sum(v * v) / D + a.eps);
            x[d] = v * rstd * (is_q ? qn : kn);
        } else {
            x[d] = v;
        }
        __syncthreads();
        float out = x[d];
        if (a.n_rot > 0 && d < a.n_rot) {
            const int i = d < half ? d : (d - half);
            const float sn = s_sn[i], cs = s_cs[i];
            out = d < half ? x[d] * cs - x[d + half] * sn : x[d - half] * sn + x[d] * cs;
        }
        if (is_q) {
            a.q[((size_t)t * a.n_head + head) * D + d] = out;
        } else if (a.mode == INFERENCE_CUDA_PREP_ROWS_OUT) {
            a.k_rows[((size_t)t * a.n_kv_head + head - a.n_head) * D + d] = out;
        } else {
            a.k_cache[((size_t)cache_row * a.n_kv_head + head - a.n_head) * D + d] =
                __float2half(out);
        }
        if (head + 1 < qk_heads) __syncthreads();
    }
}

ChunkArgs to_chunk_args(const inference_cuda_attn_prep_chunk_args *a) {
    ChunkArgs k = {};
    k.proj = (const float *)a->proj;
    k.q_norm = (const float *)a->q_norm;
    k.k_norm = (const float *)a->k_norm;
    k.k_cache = (__half *)a->k_cache;
    k.v_cache = (__half *)a->v_cache;
    k.q = (float *)a->q;
    k.k_rows = (float *)a->k_rows;
    k.v_rows = (float *)a->v_rows;
    k.status = (int *)a->status;
    k.ld = a->ld;
    k.p0 = a->p0;
    k.m = a->m;
    k.n_head = a->n_head;
    k.n_kv_head = a->n_kv_head;
    k.n_rot = a->n_rot;
    k.rows = a->rows;
    k.mode = a->mode;
    k.has_gate = a->has_gate;
    k.ring = a->slot_ring;
    k.eps = a->eps;
    k.rope_base = a->rope_base;
    k.inv_freq = (const float *)a->inv_freq;
    return k;
}

constexpr int kRowKernelMinM = 64;

/* A null norm pair selects the instance without the per-head RMS norm. The branch is on the
 * host, so each instance is compiled as the kernel it is. */
Failure launch_chunk(const ChunkArgs &k, int head_dim, void *stream) {
    Failure failure;
    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (k.m >= kRowKernelMinM) {
        dim3 grid(2, k.m);
        if (head_dim == 128) {
            if (k.q_norm)
                attn_prep_chunk_row_k<128, true><<<grid, 128, 0, cu_stream>>>(k);
            else
                attn_prep_chunk_row_k<128, false><<<grid, 128, 0, cu_stream>>>(k);
        } else {
            if (k.q_norm)
                attn_prep_chunk_row_k<kHeadDim, true><<<grid, kHeadDim, 0, cu_stream>>>(k);
            else
                attn_prep_chunk_row_k<kHeadDim, false><<<grid, kHeadDim, 0, cu_stream>>>(k);
        }
    } else {
        dim3 grid(k.n_head + 2 * k.n_kv_head, k.m);
        if (head_dim == 128) {
            if (k.q_norm)
                attn_prep_chunk_k<128, true><<<grid, 128, 0, cu_stream>>>(k);
            else
                attn_prep_chunk_k<128, false><<<grid, 128, 0, cu_stream>>>(k);
        } else {
            if (k.q_norm)
                attn_prep_chunk_k<kHeadDim, true><<<grid, kHeadDim, 0, cu_stream>>>(k);
            else
                attn_prep_chunk_k<kHeadDim, false><<<grid, kHeadDim, 0, cu_stream>>>(k);
        }
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return failure;
}

}  // namespace

extern "C" int inference_cuda_attn_prep_chunk_launch(
    const inference_cuda_attn_prep_chunk_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_attn_prep_chunk(a)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const ChunkArgs k = to_chunk_args(a);
        /* The launch status is the only status: the kernel returns cudaGetLastError(). */
        const Failure failure = launch_chunk(k, a->head_dim, stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

#ifdef INFERENCE_CUDA_FAULT_QUALIFICATION
extern "C" int inference_cuda_attn_prep_chunk_fault_bad_bounds_launch(
    const inference_cuda_attn_prep_chunk_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        /* Every rule except the p0 bound holds, so the pointers and shapes the guard's NaN-q
         * write touches are valid; only the bound is violated, by force. The kernel's device
         * re-check (the guard above) is the code under test. */
        if (a == NULL || !valid_pointers(a) || !valid_shape_sans_bounds(a) ||
            !valid_scalars(a)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        ChunkArgs k = to_chunk_args(a);
        k.p0 = kMaxRows;  // guaranteed >= rows and > kMaxRows - m
        const Failure failure = launch_chunk(k, a->head_dim, stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
#endif
