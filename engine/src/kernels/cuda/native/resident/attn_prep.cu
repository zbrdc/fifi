/* Argument validation and the one launch of the vendored attn_prep (with its poison-guard
 * patch). No kernel is written here.
 * Contract: resident/attn_prep.h. */
#include "resident/attn_prep.h"

#include <math.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "ops.h"

namespace {

constexpr int kHead = 256;  // the vendored kernel's only head size (kern::kHeadDim)
constexpr int kMaxHeads = 256;
constexpr int kMaxKvHeads = 64;
constexpr int kMaxGridY = 65535;
constexpr int kMaxRows = (1 << 30) - 1;
// Mask 4 of StepParams.status (invalid step state); equals INFERENCE_CUDA_STATUS_INVALID_STEP_STATE
// of resident/step_params.h. Repeated here so that this file does not depend on that header.
constexpr int kStatusInvalidStepState = 4;

bool aligned_to(const void *p, uintptr_t a) { return ((uintptr_t)p & (a - 1)) == 0; }

/* The norm pair is both present or both absent: a layer whose query and key heads are not
 * normalized passes two null pointers (attn_prep.h). */
bool valid_pointers(const inference_cuda_attn_prep_args *a) {
    const bool norms = (a->q_norm == NULL) == (a->k_norm == NULL);
    return norms && a->proj != NULL && a->k_cache != NULL && a->v_cache != NULL && a->q != NULL &&
           a->pos != NULL && a->status != NULL && aligned_to(a->proj, 4) &&
           (a->q_norm == NULL || aligned_to(a->q_norm, 4)) &&
           (a->k_norm == NULL || aligned_to(a->k_norm, 4)) && aligned_to(a->pos, 4) &&
           aligned_to(a->status, 4) &&
           aligned_to(a->q, 16) && aligned_to(a->k_cache, 16) && aligned_to(a->v_cache, 16) &&
           (a->inv_freq == NULL || aligned_to(a->inv_freq, 4));
}

/* Supports head_dim 128/256, has_gate 0/1, linear or ring slot mode, and n_rot 0 (NoPE)
 * or a power of two up to head_dim. */
bool supported_configuration(const inference_cuda_attn_prep_args *a) {
    const bool dim_ok = a->head_dim == 128 || a->head_dim == kHead;
    const bool gate_ok = a->has_gate == 0 || a->has_gate == 1;
    const bool slot_ok =
        (a->slot_mode == INFERENCE_CUDA_SLOT_POSITION && a->slot_ring == 0) ||
        (a->slot_mode == INFERENCE_CUDA_SLOT_RING && a->slot_ring >= 1 && a->slot_ring <= a->rows);
    return dim_ok && gate_ok && slot_ok;
}

bool valid_shape(const inference_cuda_attn_prep_args *a) {
    const bool heads = a->n_head >= 1 && a->n_head <= kMaxHeads && a->n_kv_head >= 1 &&
                       a->n_kv_head <= kMaxKvHeads;
    const bool tokens = a->m >= 1 && a->m <= kMaxGridY;
    const bool rope = a->n_rot == 0 ||
                      (a->n_rot >= 2 && a->n_rot <= a->head_dim &&
                       (a->n_rot & (a->n_rot - 1)) == 0);  // 0 or power of two
    const bool cache = a->rows >= a->m && a->rows <= kMaxRows;
    const long long q_mul = a->has_gate ? 2 : 1;
    const long long row_width =
        ((long long)a->n_head * q_mul + (long long)a->n_kv_head * 2) * a->head_dim;
    return heads && tokens && rope && cache && a->ld >= row_width;
}

bool valid_scalars(const inference_cuda_attn_prep_args *a) {
    return isfinite(a->eps) && a->eps > 0.0f && isfinite(a->rope_base) && a->rope_base > 1.0f;
}

bool valid_attn_prep(const inference_cuda_attn_prep_args *a) {
    return a != NULL && valid_pointers(a) && supported_configuration(a) && valid_shape(a) &&
           valid_scalars(a);
}

__device__ float prep_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ float prep_block_sum(float v) {
    __shared__ float red[32];
    v = prep_warp_sum(v);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = lane < (int)blockDim.x / 32 ? red[lane] : 0.f;
    return prep_warp_sum(v);
}

__device__ __forceinline__ void write_kv_elem(__half *dst, float v) {
    *dst = __float2half(v);
}

__device__ __forceinline__ void write_kv_elem(float *dst, float v) { *dst = v; }

template <typename OutT>
struct FlexPrepArgs {
    const float *proj;
    const float *q_norm;
    const float *k_norm;
    OutT *k_cache;
    OutT *v_cache;
    float *q;
    const int *pos_dev;
    int *status_dev;
    const float *inv_freq;
    int ld, m, n_head, n_kv_head, n_rot, rows, has_gate, ring;
    float eps, rope_base;
};

template <typename OutT, int D, bool kNorm, bool kRowsOut>
__global__ void attn_prep_flex_k(FlexPrepArgs<OutT> a) {
    __shared__ float x[D];
    int head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    long long first = *a.pos_dev;
    bool valid = a.ring > 0 ? (first >= 0 && first + a.m <= kMaxRows)
                            : (first >= 0 && first + a.m <= a.rows);
    if (!valid) {
        if (a.status_dev && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
            atomicOr(a.status_dev, kStatusInvalidStepState);
        if (head < a.n_head) a.q[((size_t)t * a.n_head + head) * D + d] = __int_as_float(0x7fc00000);
        return;
    }
    int pos = (int)first + t;
    int cache_row = kRowsOut ? t : (a.ring > 0 ? (pos % a.ring) : pos);
    const float *p = a.proj + (size_t)t * a.ld;
    int q_stride = a.has_gate ? 2 * D : D;
    int kv_base = a.n_head * q_stride;
    if (head >= a.n_head + a.n_kv_head) {
        int vh = head - a.n_head - a.n_kv_head;
        float v = p[kv_base + (a.n_kv_head + vh) * D + d];
        write_kv_elem(&a.v_cache[((size_t)cache_row * a.n_kv_head + vh) * D + d], v);
        return;
    }
    bool is_q = head < a.n_head;
    float v = is_q ? p[head * q_stride + d] : p[kv_base + (head - a.n_head) * D + d];
    if (kNorm) {
        float rstd = rsqrtf(prep_block_sum(v * v) / D + a.eps);
        x[d] = v * rstd * (is_q ? a.q_norm : a.k_norm)[d];
    } else {
        x[d] = v;
    }
    __syncthreads();
    float out = x[d];
    if (a.n_rot > 0 && d < a.n_rot) {
        int half = a.n_rot / 2;
        int i = d % half;
        double freq = a.inv_freq ? (double)a.inv_freq[i] : pow((double)a.rope_base, -2.0 * i / a.n_rot);
        double theta = (double)pos * freq, sn_d, cs_d;
        sincos(theta, &sn_d, &cs_d);
        float sn = (float)sn_d, cs = (float)cs_d;
        out = d < half ? x[d] * cs - x[d + half] * sn : x[d - half] * sn + x[d] * cs;
    }
    if (is_q)
        a.q[((size_t)t * a.n_head + head) * D + d] = out;
    else
        write_kv_elem(&a.k_cache[((size_t)cache_row * a.n_kv_head + head - a.n_head) * D + d], out);
}

template <typename OutT, bool kRowsOut, typename ArgsT>
Failure launch_flex_typed(const ArgsT *a, OutT *k_dst, OutT *v_dst, int rows, void *stream) {
    FlexPrepArgs<OutT> k = {};
    k.proj = (const float *)a->proj;
    k.q_norm = (const float *)a->q_norm;
    k.k_norm = (const float *)a->k_norm;
    k.k_cache = k_dst;
    k.v_cache = v_dst;
    k.q = (float *)a->q;
    k.pos_dev = (const int *)a->pos;
    k.status_dev = (int *)a->status;
    k.inv_freq = (const float *)a->inv_freq;
    k.ld = a->ld;
    k.m = a->m;
    k.n_head = a->n_head;
    k.n_kv_head = a->n_kv_head;
    k.n_rot = a->n_rot;
    k.rows = rows;
    k.has_gate = a->has_gate;
    k.ring = a->slot_mode == INFERENCE_CUDA_SLOT_RING ? a->slot_ring : 0;
    k.eps = a->eps;
    k.rope_base = a->rope_base;
    dim3 grid(a->n_head + 2 * a->n_kv_head, a->m);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    bool has_norm = a->q_norm != NULL && a->k_norm != NULL;
    if (a->head_dim == 128) {
        if (has_norm)
            attn_prep_flex_k<OutT, 128, true, kRowsOut><<<grid, 128, 0, cu_stream>>>(k);
        else
            attn_prep_flex_k<OutT, 128, false, kRowsOut><<<grid, 128, 0, cu_stream>>>(k);
    } else {
        if (has_norm)
            attn_prep_flex_k<OutT, kHead, true, kRowsOut><<<grid, kHead, 0, cu_stream>>>(k);
        else
            attn_prep_flex_k<OutT, kHead, false, kRowsOut><<<grid, kHead, 0, cu_stream>>>(k);
    }
    Failure failure;
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return failure;
}

Failure launch_flex(const inference_cuda_attn_prep_args *a, void *stream) {
    return launch_flex_typed<__half, false>(a, (__half *)a->k_cache, (__half *)a->v_cache,
                                            a->rows, stream);
}

Failure launch_flex_rows(const inference_cuda_attn_prep_rows_args *a, void *stream) {
    return launch_flex_typed<float, true>(a, (float *)a->k_rows, (float *)a->v_rows, a->cells,
                                          stream);
}

}  // namespace

extern "C" int inference_cuda_attn_prep_launch(const inference_cuda_attn_prep_args *a, void *stream,
                                               int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_attn_prep(a)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (!(a->has_gate == 1 && a->slot_mode == INFERENCE_CUDA_SLOT_POSITION && a->n_rot >= 2)) {
            const Failure failure = launch_flex(a, stream);
            report_stage(out_stage, failure.stage);
            return (int)failure.err;
        }
        kern::AttnArgs k = {};
        k.proj = (const float *)a->proj;
        k.ld = a->ld;
        k.n_head = a->n_head;
        k.n_kv_head = a->n_kv_head;
        k.head_dim = a->head_dim;
        k.n_rot = a->n_rot;
        k.q_norm = (const float *)a->q_norm;
        k.k_norm = (const float *)a->k_norm;
        k.eps = a->eps;
        k.rope_base = a->rope_base;
        k.inv_freq = (const float *)a->inv_freq;
        k.k_cache = (__half *)a->k_cache;
        k.v_cache = (__half *)a->v_cache;
        k.q = (float *)a->q;
        k.m = a->m;
        k.pos_dev = (const int *)a->pos;
        k.rows = a->rows;
        k.status_dev = (int *)a->status;
        k.status_bits = kStatusInvalidStepState;
        /* The launch status is the only status: attn_prep returns cudaGetLastError(). */
        Failure failure;
        failure.record(kern::attn_prep(k, (cudaStream_t)stream), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

/* The f32 rows entry of the same kernel (the Int8G32 KV handoff), for its Rust wrapper.
 * Contract: resident/attn_prep.h. */
namespace {

constexpr int kMaxDecodeTokens = 16;  // kv8_append's decode bound: rows 1..=16 only

/* Every rule of the fp16 entry's valid_attn_prep with the rows buffers in place of the caches, the
 * cell count in place of the cache rows and the decode bound in place of the grid-y bound, one
 * conjunct per guard. The null test comes first, as its own early return, because the pointer
 * conjuncts read fields of *a; the fp16 entry leads with the same test as its first conjunct. */
bool valid_attn_prep_rows(const inference_cuda_attn_prep_rows_args *a) {
    if (a == NULL) return false;
    const bool pointers = a->proj != NULL && (a->q_norm == NULL) == (a->k_norm == NULL) &&
                          a->k_rows != NULL && a->v_rows != NULL && a->q != NULL && a->pos != NULL &&
                          a->status != NULL && aligned_to(a->proj, 4) &&
                          (a->q_norm == NULL || aligned_to(a->q_norm, 4)) &&
                          (a->k_norm == NULL || aligned_to(a->k_norm, 4)) && aligned_to(a->pos, 4) &&
                          aligned_to(a->status, 4) && aligned_to(a->q, 16) &&
                          aligned_to(a->k_rows, 16) && aligned_to(a->v_rows, 16) &&
                          (a->inv_freq == NULL || aligned_to(a->inv_freq, 4));
    const bool dim_ok = a->head_dim == 128 || a->head_dim == kHead;
    const bool gate_ok = a->has_gate == 0 || a->has_gate == 1;
    const bool config = dim_ok && gate_ok &&
                        a->slot_mode == INFERENCE_CUDA_SLOT_POSITION && a->slot_ring == 0;
    const bool heads = a->n_head >= 1 && a->n_head <= kMaxHeads && a->n_kv_head >= 1 &&
                       a->n_kv_head <= kMaxKvHeads;
    const bool tokens = a->m >= 1 && a->m <= kMaxDecodeTokens;
    const bool rope = a->n_rot == 0 ||
                      (a->n_rot >= 2 && a->n_rot <= a->head_dim &&
                       (a->n_rot & (a->n_rot - 1)) == 0);  // 0 or power of two
    const bool cells = a->cells >= a->m && a->cells <= kMaxRows;
    const long long q_mul = a->has_gate ? 2 : 1;
    const long long row_width =
        ((long long)a->n_head * q_mul + (long long)a->n_kv_head * 2) * a->head_dim;
    return pointers && config && heads && tokens && rope && cells &&
           a->ld >= row_width && isfinite(a->eps) && a->eps > 0.0f && isfinite(a->rope_base) &&
           a->rope_base > 1.0f;
}

}  // namespace

extern "C" int inference_cuda_attn_prep_rows_launch(const inference_cuda_attn_prep_rows_args *a,
                                                    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_attn_prep_rows(a)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (!(a->head_dim == kHead && a->has_gate == 1 && a->n_rot >= 2)) {
            const Failure failure = launch_flex_rows(a, stream);
            report_stage(out_stage, failure.stage);
            return (int)failure.err;
        }
        kern::AttnArgs k = {};
        k.proj = (const float *)a->proj;
        k.ld = a->ld;
        k.n_head = a->n_head;
        k.n_kv_head = a->n_kv_head;
        k.head_dim = a->head_dim;
        k.n_rot = a->n_rot;
        k.q_norm = (const float *)a->q_norm;
        k.k_norm = (const float *)a->k_norm;
        k.eps = a->eps;
        k.rope_base = a->rope_base;
        k.inv_freq = (const float *)a->inv_freq;
        k.k_rows = (float *)a->k_rows;
        k.v_rows = (float *)a->v_rows;
        k.q = (float *)a->q;
        k.m = a->m;
        k.pos_dev = (const int *)a->pos;
        k.rows = a->cells;
        k.status_dev = (int *)a->status;
        k.status_bits = kStatusInvalidStepState;
        /* The launch status is the only status: attn_prep returns cudaGetLastError(). */
        Failure failure;
        failure.record(kern::attn_prep(k, (cudaStream_t)stream), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_prep_f32_cache_launch(
    const inference_cuda_attn_prep_rows_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_attn_prep_rows(a)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Failure failure = launch_flex_typed<float, false>(
            a, (float *)a->k_rows, (float *)a->v_rows, a->cells, stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
