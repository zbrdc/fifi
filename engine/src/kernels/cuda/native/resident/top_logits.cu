/* Test-only bounded readback. Serial double reduction favors auditability over speed. */
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "abi.h"
#include "device.h"
#include "resident/top_logits.h"

namespace {
__global__ void top_logits_kernel(const float *x, int n, unsigned *ids, float *lp,
                                  unsigned *status) {
    *status = 0;
    float best[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (int k = 0; k < 5; ++k) ids[k] = UINT32_MAX;
    for (int i = 0; i < n; ++i) {
        if (!isfinite(x[i])) { *status = 1; return; }
        for (int k = 0; k < 5; ++k) {
            if (x[i] > best[k]) {
                for (int j = 4; j > k; --j) { best[j] = best[j-1]; ids[j] = ids[j-1]; }
                best[k] = x[i]; ids[k] = (unsigned)i; break;
            }
        }
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += exp((double)x[i] - (double)best[0]);
    const double normalizer = log(sum);
    for (int k = 0; k < 5; ++k) lp[k] = (float)((double)best[k] - best[0] - normalizer);
}
}
extern "C" int inference_cuda_top_logits_launch(const inference_cuda_top_logits_args *a,
                                                void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!a || !stream || !a->out || !a->x || a->n < 5 || a->n > 4194304)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const uintptr_t out = (uintptr_t)a->out, x = (uintptr_t)a->x;
        if (out % 4 || x % 4) return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t bytes = (size_t)a->n * 4;
        if (!(out <= x ? 44 <= x - out : bytes <= out - x))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        top_logits_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(
            (const float *)a->x, a->n, (unsigned *)a->out,
            (float *)a->out + 5, (unsigned *)a->out + 10);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) { return INFERENCE_CUDA_NATIVE_EXCEPTION; }
}

/* Warp-level compact reduction: each lane keeps its top five and online (max, Z, S); a shuffle
 * tree merges top five and the statistics warp-wide, and the warp leaders merge in fixed warp
 * order. This removes the per-thread shared arrays so 1,024-thread blocks remain below the shared
 * memory limit. Ordering stays deterministic: value descending, ties to the lower id. */
namespace {
constexpr int kWarpRowScoreThreads = 256;
constexpr int kRowScoreTop = 5;
constexpr int kMaxWarps = 32;
constexpr int kPow2TableSize = 64;
constexpr float kExpCutoff = -40.0f;
constexpr double kInvLn2Times64 = 92.332482616893658;
constexpr double kLn2Over64 = 0.010830424696249145;
constexpr float kLn2Over64Hi = (float)kLn2Over64;
constexpr float kLn2Over64Mi = (float)(kLn2Over64 - (double)kLn2Over64Hi);
constexpr float kLn2Over64Lo =
    (float)((kLn2Over64 - (double)kLn2Over64Hi) - (double)kLn2Over64Mi);

struct Df {
    float hi;
    float lo;
};

__device__ __forceinline__ Df two_sum(float a, float b) {
    const float s = a + b;
    const float v = s - a;
    const float e = (a - (s - v)) + (b - v);
    return Df{s, e};
}

__device__ __forceinline__ Df two_diff(float a, float b) {
    const float s = a - b;
    const float v = s - a;
    const float e = (a - (s - v)) - (b + v);
    return Df{s, e};
}

__device__ __forceinline__ Df fast_two_sum(float a, float b) {
    const float s = a + b;
    const float e = b - (s - a);
    return Df{s, e};
}

__device__ __forceinline__ Df df_add(Df a, Df b) {
    Df s = two_sum(a.hi, b.hi);
    s.lo += a.lo + b.lo;
    return fast_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ Df df_add_f(Df a, float b) {
    Df s = two_sum(a.hi, b);
    s.lo += a.lo;
    return fast_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ Df df_mul(Df a, Df b) {
    const float p = a.hi * b.hi;
    const float e = fmaf(a.hi, b.hi, -p);
    const float lo = fmaf(a.hi, b.lo, fmaf(a.lo, b.hi, e));
    return fast_two_sum(p, lo);
}

__device__ __forceinline__ void init_pow2_table(float *s_pow2_hi, float *s_pow2_lo, int tid) {
    static_assert(kWarpRowScoreThreads >= kPow2TableSize, "block must populate full pow2 table");
    if (tid < kPow2TableSize) {
        const double p = exp2((double)tid * (1.0 / (double)kPow2TableSize));
        const float hi = (float)p;
        s_pow2_hi[tid] = hi;
        s_pow2_lo[tid] = (float)(p - (double)hi);
    }
}

/* Computes exp(delta) for delta in (kExpCutoff, 0] in double-float arithmetic to avoid 1:64 FP64
 * ALU throughput while keeping worst-case entropy error < 1e-8 (over 100x below 1e-6). */
__device__ __forceinline__ Df exp_neg_df(Df delta, const float *s_pow2_hi, const float *s_pow2_lo) {
    const int idx = (int)rintf(delta.hi * (float)kInvLn2Times64);
    const int m = idx & (kPow2TableSize - 1);
    const int q = (idx - m) / kPow2TableSize;
    const float fi = (float)idx;
    float r = fmaf(-fi, kLn2Over64Hi, delta.hi);
    r = fmaf(-fi, kLn2Over64Mi, r);
    r = fmaf(-fi, kLn2Over64Lo, r) + delta.lo;
    const float corr = r * fmaf(r, fmaf(r, fmaf(r, 1.0f / 24.0f, 1.0f / 6.0f), 0.5f), 1.0f);
    const float t_hi = s_pow2_hi[m];
    const float t_lo = s_pow2_lo[m];
    const Df w = fast_two_sum(t_hi, fmaf(t_hi, corr, t_lo));
    const float scale_q = __int_as_float((q + 127) << 23);
    return Df{w.hi * scale_q, w.lo * scale_q};
}

__device__ __forceinline__ bool warp_ranks_before(float value, unsigned id, float other,
                                                  unsigned other_id) {
    return value > other || (value == other && id < other_id);
}

struct TopFive {
    float v0, v1, v2, v3, v4;
    unsigned i0, i1, i2, i3, i4;
};

__device__ __forceinline__ TopFive top_empty() {
    return TopFive{-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY,
                   UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
}

__device__ __forceinline__ void top_insert(TopFive &t, float value, unsigned id) {
    if (!warp_ranks_before(value, id, t.v4, t.i4)) return;
    if (warp_ranks_before(value, id, t.v0, t.i0)) {
        t.v4 = t.v3; t.i4 = t.i3;
        t.v3 = t.v2; t.i3 = t.i2;
        t.v2 = t.v1; t.i2 = t.i1;
        t.v1 = t.v0; t.i1 = t.i0;
        t.v0 = value; t.i0 = id;
    } else if (warp_ranks_before(value, id, t.v1, t.i1)) {
        t.v4 = t.v3; t.i4 = t.i3;
        t.v3 = t.v2; t.i3 = t.i2;
        t.v2 = t.v1; t.i2 = t.i1;
        t.v1 = value; t.i1 = id;
    } else if (warp_ranks_before(value, id, t.v2, t.i2)) {
        t.v4 = t.v3; t.i4 = t.i3;
        t.v3 = t.v2; t.i3 = t.i2;
        t.v2 = value; t.i2 = id;
    } else if (warp_ranks_before(value, id, t.v3, t.i3)) {
        t.v4 = t.v3; t.i4 = t.i3;
        t.v3 = value; t.i3 = id;
    } else if (warp_ranks_before(value, id, t.v4, t.i4)) {
        t.v4 = value; t.i4 = id;
    }
}

__device__ __forceinline__ TopFive merge_five(const TopFive &a, const TopFive &b) {
    float a0 = a.v0, a1 = a.v1, a2 = a.v2, a3 = a.v3, a4 = a.v4;
    unsigned ai0 = a.i0, ai1 = a.i1, ai2 = a.i2, ai3 = a.i3, ai4 = a.i4;
    float b0 = b.v0, b1 = b.v1, b2 = b.v2, b3 = b.v3, b4 = b.v4;
    unsigned bi0 = b.i0, bi1 = b.i1, bi2 = b.i2, bi3 = b.i3, bi4 = b.i4;
    TopFive r;
#define MERGE_PICK(V, I) do { \
    const bool take_a = warp_ranks_before(a0, ai0, b0, bi0); \
    r.V = take_a ? a0 : b0; r.I = take_a ? ai0 : bi0; \
    if (take_a) { \
        a0 = a1; ai0 = ai1; a1 = a2; ai1 = ai2; a2 = a3; ai2 = ai3; \
        a3 = a4; ai3 = ai4; a4 = -INFINITY; ai4 = UINT32_MAX; \
    } else { \
        b0 = b1; bi0 = bi1; b1 = b2; bi1 = bi2; b2 = b3; bi2 = bi3; \
        b3 = b4; bi3 = bi4; b4 = -INFINITY; bi4 = UINT32_MAX; \
    } \
} while (0)
    MERGE_PICK(v0, i0);
    MERGE_PICK(v1, i1);
    MERGE_PICK(v2, i2);
    MERGE_PICK(v3, i3);
    MERGE_PICK(v4, i4);
#undef MERGE_PICK
    return r;
}

__device__ __forceinline__ void combine_stats(float &max_value, double &z,
                                              double &s, float other_max,
                                              double other_z, double other_s) {
    if (other_z <= 0.0) return;
    if (z <= 0.0) {
        max_value = other_max;
        z = other_z;
        s = other_s;
        return;
    }
    const double old_z = z;
    const double old_s = s;
    const float merged_max = max_value > other_max ? max_value : other_max;
    const double delta_a = (double)max_value - (double)merged_max;
    const double delta_b = (double)other_max - (double)merged_max;
    const double scale_a = exp(delta_a);
    const double scale_b = exp(delta_b);
    z = old_z * scale_a + other_z * scale_b;
    s = scale_a * (old_s + delta_a * old_z) +
        scale_b * (other_s + delta_b * other_z);
    max_value = merged_max;
}

__device__ __forceinline__ void row_score_scan_row(
    const float *x, int n, int vocab_offset, int tid, int stride, const float *s_pow2_hi,
    const float *s_pow2_lo, TopFive &best, int &unmasked, float &max_seen, double &z, double &s,
    bool &bad) {
    Df z_df{0.0f, 0.0f};
    Df s_df{0.0f, 0.0f};
    for (int i = tid; i < n; i += stride) {
        const float value = x[i];
        if (isnan(value) || value == INFINITY) { bad = true; break; }
        if (!isfinite(value)) continue;
        ++unmasked;
        top_insert(best, value, (unsigned)(vocab_offset + i));
        if (value > max_seen) {
            if (z_df.hi == 0.0f) {
                max_seen = value;
                z_df = Df{1.0f, 0.0f};
                s_df = Df{0.0f, 0.0f};
            } else {
                const float delta_hi = max_seen - value;
                if (!(delta_hi > kExpCutoff)) {
                    z_df = Df{1.0f, 0.0f};
                    s_df = Df{0.0f, 0.0f};
                } else {
                    const Df delta = two_diff(max_seen, value);
                    const Df scale = exp_neg_df(delta, s_pow2_hi, s_pow2_lo);
                    s_df = df_mul(scale, df_add(s_df, df_mul(delta, z_df)));
                    z_df = df_add_f(df_mul(scale, z_df), 1.0f);
                }
                max_seen = value;
            }
        } else {
            const float delta_hi = value - max_seen;
            if (!(delta_hi > kExpCutoff)) continue;
            const Df delta = two_diff(value, max_seen);
            const Df weight = exp_neg_df(delta, s_pow2_hi, s_pow2_lo);
            z_df = df_add(z_df, weight);
            s_df = df_add(s_df, df_mul(weight, delta));
        }
    }
    z = (double)z_df.hi + (double)z_df.lo;
    s = (double)s_df.hi + (double)s_df.lo;
}

__device__ __forceinline__ void row_score_warp_body(const float *x, int n, unsigned selected,
                                                    unsigned *ids, float *lp, float *summary,
                                                    unsigned *count, unsigned *status) {
    __shared__ float warp_best[kMaxWarps][kRowScoreTop];
    __shared__ unsigned warp_id[kMaxWarps][kRowScoreTop];
    __shared__ int warp_unmasked[kMaxWarps];
    __shared__ float warp_max[kMaxWarps];
    __shared__ double warp_z[kMaxWarps];
    __shared__ double warp_s[kMaxWarps];
    __shared__ float s_pow2_hi[kPow2TableSize];
    __shared__ float s_pow2_lo[kPow2TableSize];
    __shared__ int block_status;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int stride = blockDim.x;
    if (tid == 0) block_status = 0;
    init_pow2_table(s_pow2_hi, s_pow2_lo, tid);
    __syncthreads();

    TopFive best = top_empty();
    int unmasked = 0;
    bool bad = false;
    float max_seen = -INFINITY;
    double z = 0.0;
    double s = 0.0;
    row_score_scan_row(x, n, 0, tid, stride, s_pow2_hi, s_pow2_lo, best, unmasked, max_seen, z, s,
                       bad);
    if (bad) atomicExch(&block_status, 1);

    for (int offset = 16; offset > 0; offset >>= 1) {
        const TopFive other{
            __shfl_down_sync(0xffffffffu, best.v0, offset),
            __shfl_down_sync(0xffffffffu, best.v1, offset),
            __shfl_down_sync(0xffffffffu, best.v2, offset),
            __shfl_down_sync(0xffffffffu, best.v3, offset),
            __shfl_down_sync(0xffffffffu, best.v4, offset),
            __shfl_down_sync(0xffffffffu, best.i0, offset),
            __shfl_down_sync(0xffffffffu, best.i1, offset),
            __shfl_down_sync(0xffffffffu, best.i2, offset),
            __shfl_down_sync(0xffffffffu, best.i3, offset),
            __shfl_down_sync(0xffffffffu, best.i4, offset)};
        const float other_max = __shfl_down_sync(0xffffffffu, max_seen, offset);
        const double other_z = __shfl_down_sync(0xffffffffu, z, offset);
        const double other_s = __shfl_down_sync(0xffffffffu, s, offset);
        const int other_unmasked = __shfl_down_sync(0xffffffffu, unmasked, offset);
        if (lane + offset < 32) {
            best = merge_five(best, other);
            combine_stats(max_seen, z, s, other_max, other_z, other_s);
            unmasked += other_unmasked;
        }
    }
    if (lane == 0) {
#pragma unroll
        warp_best[warp][0] = best.v0; warp_id[warp][0] = best.i0;
        warp_best[warp][1] = best.v1; warp_id[warp][1] = best.i1;
        warp_best[warp][2] = best.v2; warp_id[warp][2] = best.i2;
        warp_best[warp][3] = best.v3; warp_id[warp][3] = best.i3;
        warp_best[warp][4] = best.v4; warp_id[warp][4] = best.i4;
        warp_unmasked[warp] = unmasked;
        warp_max[warp] = max_seen;
        warp_z[warp] = z;
        warp_s[warp] = s;
    }
    __syncthreads();
    if (tid != 0) return;

    TopFive merged = top_empty();
    int total = 0;
    float block_max = -INFINITY;
    double block_z = 0.0;
    double block_s = 0.0;
    const int warps = blockDim.x >> 5;
    for (int w = 0; w < warps; ++w) {
        total += warp_unmasked[w];
        combine_stats(block_max, block_z, block_s, warp_max[w], warp_z[w], warp_s[w]);
#pragma unroll
        for (int k = 0; k < kRowScoreTop; ++k)
            top_insert(merged, warp_best[w][k], warp_id[w][k]);
    }
    if (block_status != 0) {
        *status = 1;
    } else if (total < 2) {
        *status = 2;
    } else if (selected >= (unsigned)n) {
        *status = 3;
    } else if (!isfinite(x[selected])) {
        *status = 4;
    } else {
        *status = 0;
    }
    if (*status != 0) return;

    const double normalizer = log(block_z);
    const double entropy = normalizer - block_s / block_z;
    const int top_count = total < kRowScoreTop ? total : kRowScoreTop;
    *count = (unsigned)top_count;
    summary[0] = (float)((double)x[selected] - (double)block_max - normalizer);
    summary[1] = (float)entropy;
    summary[2] = (float)((double)block_max - (double)x[selected]);
#define WRITE_TOP(K, V, I) do {     if ((K) < top_count) {         ids[K] = (I);         const int index = (int)(I);         lp[K] = (float)((double)x[index] - (double)block_max - normalizer);     } else {         ids[K] = 0; lp[K] = 0.0f;     } } while (0)
    WRITE_TOP(0, merged.v0, merged.i0);
    WRITE_TOP(1, merged.v1, merged.i1);
    WRITE_TOP(2, merged.v2, merged.i2);
    WRITE_TOP(3, merged.v3, merged.i3);
    WRITE_TOP(4, merged.v4, merged.i4);
#undef WRITE_TOP
}

__global__ void row_score_warp_kernel(const float *x, int n, unsigned selected,
                                     unsigned *ids, float *lp, float *summary,
                                     unsigned *count, unsigned *status) {
    row_score_warp_body(x, n, selected, ids, lp, summary, count, status);
}

struct RowScoreSelectedBatch {
    unsigned ids[INFERENCE_CUDA_ROW_SCORE_BATCH_MAX];
};

__global__ void row_score_batch_kernel(const float *x, int n, int row_stride,
                                       RowScoreSelectedBatch selected, unsigned char *out) {
    const int row = blockIdx.x;
    const float *row_x = x + (size_t)row * (size_t)row_stride;
    unsigned char *row_out = out + (size_t)row * 60u;
    row_score_warp_body(row_x, n, selected.ids[row], (unsigned *)row_out,
                        (float *)row_out + 5, (float *)row_out + 10, (unsigned *)row_out + 13,
                        (unsigned *)row_out + 14);
}

struct alignas(8) RowScoreAccum {
    float top_v[kRowScoreTop];
    unsigned top_i[kRowScoreTop];
    int unmasked;
    unsigned status;
    float max_seen;
    float selected_logit;
    double z;
    double s;
    unsigned selected_seen;
    unsigned pad;
};
static_assert(sizeof(RowScoreAccum) == INFERENCE_CUDA_ROW_SCORE_ACCUM_BYTES, "accum size");

__global__ void row_score_batch_tile_kernel(const float *x, int tile_n, int row_stride,
                                            int vocab_offset, int total_vocab, unsigned flags,
                                            RowScoreSelectedBatch selected, RowScoreAccum *accum,
                                            unsigned char *out) {
    __shared__ float warp_best[kMaxWarps][kRowScoreTop];
    __shared__ unsigned warp_id[kMaxWarps][kRowScoreTop];
    __shared__ int warp_unmasked[kMaxWarps];
    __shared__ float warp_max[kMaxWarps];
    __shared__ double warp_z[kMaxWarps];
    __shared__ double warp_s[kMaxWarps];
    __shared__ float s_pow2_hi[kPow2TableSize];
    __shared__ float s_pow2_lo[kPow2TableSize];
    __shared__ int block_status;
    const int row = blockIdx.x;
    const float *row_x = x + (size_t)row * (size_t)row_stride;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int stride = blockDim.x;
    if (tid == 0) block_status = 0;
    init_pow2_table(s_pow2_hi, s_pow2_lo, tid);
    __syncthreads();

    TopFive best = top_empty();
    int unmasked = 0;
    bool bad = false;
    float max_seen = -INFINITY;
    double z = 0.0;
    double s = 0.0;
    row_score_scan_row(row_x, tile_n, vocab_offset, tid, stride, s_pow2_hi, s_pow2_lo, best,
                       unmasked, max_seen, z, s, bad);
    if (bad) atomicExch(&block_status, 1);

    for (int offset = 16; offset > 0; offset >>= 1) {
        const TopFive other{
            __shfl_down_sync(0xffffffffu, best.v0, offset),
            __shfl_down_sync(0xffffffffu, best.v1, offset),
            __shfl_down_sync(0xffffffffu, best.v2, offset),
            __shfl_down_sync(0xffffffffu, best.v3, offset),
            __shfl_down_sync(0xffffffffu, best.v4, offset),
            __shfl_down_sync(0xffffffffu, best.i0, offset),
            __shfl_down_sync(0xffffffffu, best.i1, offset),
            __shfl_down_sync(0xffffffffu, best.i2, offset),
            __shfl_down_sync(0xffffffffu, best.i3, offset),
            __shfl_down_sync(0xffffffffu, best.i4, offset)};
        const float other_max = __shfl_down_sync(0xffffffffu, max_seen, offset);
        const double other_z = __shfl_down_sync(0xffffffffu, z, offset);
        const double other_s = __shfl_down_sync(0xffffffffu, s, offset);
        const int other_unmasked = __shfl_down_sync(0xffffffffu, unmasked, offset);
        if (lane + offset < 32) {
            best = merge_five(best, other);
            combine_stats(max_seen, z, s, other_max, other_z, other_s);
            unmasked += other_unmasked;
        }
    }
    if (lane == 0) {
#pragma unroll
        warp_best[warp][0] = best.v0; warp_id[warp][0] = best.i0;
        warp_best[warp][1] = best.v1; warp_id[warp][1] = best.i1;
        warp_best[warp][2] = best.v2; warp_id[warp][2] = best.i2;
        warp_best[warp][3] = best.v3; warp_id[warp][3] = best.i3;
        warp_best[warp][4] = best.v4; warp_id[warp][4] = best.i4;
        warp_unmasked[warp] = unmasked;
        warp_max[warp] = max_seen;
        warp_z[warp] = z;
        warp_s[warp] = s;
    }
    __syncthreads();
    if (tid != 0) return;

    TopFive merged = top_empty();
    int total = 0;
    float block_max = -INFINITY;
    double block_z = 0.0;
    double block_s = 0.0;
    const int warps = blockDim.x >> 5;
    for (int w = 0; w < warps; ++w) {
        total += warp_unmasked[w];
        combine_stats(block_max, block_z, block_s, warp_max[w], warp_z[w], warp_s[w]);
#pragma unroll
        for (int k = 0; k < kRowScoreTop; ++k)
            top_insert(merged, warp_best[w][k], warp_id[w][k]);
    }
    const unsigned sel = selected.ids[row];
    unsigned sel_seen = 0u;
    float sel_logit = -INFINITY;
    if (sel >= (unsigned)vocab_offset && sel < (unsigned)vocab_offset + (unsigned)tile_n) {
        sel_seen = 1u;
        sel_logit = row_x[sel - (unsigned)vocab_offset];
    }
    unsigned cur_status = block_status != 0 ? 1u : 0u;

    if ((flags & INFERENCE_CUDA_ROW_SCORE_TILE_FIRST) == 0u) {
        const RowScoreAccum prev = accum[row];
        const TopFive prev_top{prev.top_v[0], prev.top_v[1], prev.top_v[2], prev.top_v[3],
                               prev.top_v[4], prev.top_i[0], prev.top_i[1], prev.top_i[2],
                               prev.top_i[3], prev.top_i[4]};
        float m_acc = prev.max_seen;
        double z_acc = prev.z;
        double s_acc = prev.s;
        combine_stats(m_acc, z_acc, s_acc, block_max, block_z, block_s);
        merged = merge_five(prev_top, merged);
        total += prev.unmasked;
        cur_status = (prev.status != 0u || cur_status != 0u) ? 1u : 0u;
        block_max = m_acc;
        block_z = z_acc;
        block_s = s_acc;
        if (sel_seen == 0u && prev.selected_seen != 0u) {
            sel_seen = 1u;
            sel_logit = prev.selected_logit;
        }
    }

    if ((flags & INFERENCE_CUDA_ROW_SCORE_TILE_LAST) == 0u) {
        RowScoreAccum next{};
        next.top_v[0] = merged.v0; next.top_i[0] = merged.i0;
        next.top_v[1] = merged.v1; next.top_i[1] = merged.i1;
        next.top_v[2] = merged.v2; next.top_i[2] = merged.i2;
        next.top_v[3] = merged.v3; next.top_i[3] = merged.i3;
        next.top_v[4] = merged.v4; next.top_i[4] = merged.i4;
        next.unmasked = total;
        next.status = cur_status;
        next.max_seen = block_max;
        next.selected_logit = sel_logit;
        next.z = block_z;
        next.s = block_s;
        next.selected_seen = sel_seen;
        next.pad = 0u;
        accum[row] = next;
        return;
    }

    unsigned char *row_out = out + (size_t)row * 60u;
    unsigned *ids = (unsigned *)row_out;
    float *lp = (float *)row_out + 5;
    float *summary = (float *)row_out + 10;
    unsigned *count_out = (unsigned *)row_out + 13;
    unsigned *status_out = (unsigned *)row_out + 14;
    if (cur_status != 0u) {
        *status_out = 1u;
    } else if (total < 2) {
        *status_out = 2u;
    } else if (sel_seen == 0u || sel >= (unsigned)total_vocab) {
        *status_out = 3u;
    } else if (!isfinite(sel_logit)) {
        *status_out = 4u;
    } else {
        *status_out = 0u;
    }
    if (*status_out != 0u) return;

    const double normalizer = log(block_z);
    const double entropy = normalizer - block_s / block_z;
    const int top_count = total < kRowScoreTop ? total : kRowScoreTop;
    *count_out = (unsigned)top_count;
    summary[0] = (float)((double)sel_logit - (double)block_max - normalizer);
    summary[1] = (float)entropy;
    summary[2] = (float)((double)block_max - (double)sel_logit);
#define WRITE_TILED_TOP(K, V, I) do { \
    if ((K) < top_count) { \
        ids[K] = (I); \
        lp[K] = (float)((double)(V) - (double)block_max - normalizer); \
    } else { \
        ids[K] = 0u; lp[K] = 0.0f; \
    } \
} while (0)
    WRITE_TILED_TOP(0, merged.v0, merged.i0);
    WRITE_TILED_TOP(1, merged.v1, merged.i1);
    WRITE_TILED_TOP(2, merged.v2, merged.i2);
    WRITE_TILED_TOP(3, merged.v3, merged.i3);
    WRITE_TILED_TOP(4, merged.v4, merged.i4);
#undef WRITE_TILED_TOP
}
}

extern "C" int inference_cuda_row_score_launch(const inference_cuda_row_score_args *a,
                                               void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!a || !stream || !a->out || !a->x || a->n < 2 || a->n > 4194304)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (a->selected < 0 || (unsigned)a->selected >= (unsigned)a->n)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const uintptr_t out = (uintptr_t)a->out, x = (uintptr_t)a->x;
        if (out % 4 || x % 4) return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t bytes = (size_t)a->n * 4;
        if (!(out <= x ? 60 <= x - out : bytes <= out - x))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        row_score_warp_kernel<<<1, kWarpRowScoreThreads, 0, (cudaStream_t)stream>>>(
            (const float *)a->x, a->n, (unsigned)a->selected, (unsigned *)a->out,
            (float *)a->out + 5, (float *)a->out + 10, (unsigned *)a->out + 13,
            (unsigned *)a->out + 14);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) { return INFERENCE_CUDA_NATIVE_EXCEPTION; }
}

extern "C" int inference_cuda_row_score_batch_launch(const inference_cuda_row_score_batch_args *a,
                                                     void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!a || !stream || !a->out || !a->x || a->n < 2 || a->n > 4194304)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (a->row_stride < a->n || a->row_stride > 4194304)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (a->count < 1 || a->count > INFERENCE_CUDA_ROW_SCORE_BATCH_MAX)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const uintptr_t out = (uintptr_t)a->out, x = (uintptr_t)a->x;
        if (out % 4 || x % 4) return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t out_bytes = (size_t)a->count * 60u;
        const size_t in_bytes =
            ((size_t)(a->count - 1) * (size_t)a->row_stride + (size_t)a->n) * 4u;
        if (!(out <= x ? out_bytes <= x - out : in_bytes <= out - x))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        RowScoreSelectedBatch selected{};
        for (int i = 0; i < a->count; ++i) {
            if (a->selected[i] >= (unsigned)a->n) return INFERENCE_CUDA_INVALID_ARGUMENT;
            selected.ids[i] = a->selected[i];
        }
        Failure failure;
        row_score_batch_kernel<<<(unsigned)a->count, kWarpRowScoreThreads, 0,
                                 (cudaStream_t)stream>>>(
            (const float *)a->x, a->n, a->row_stride, selected, (unsigned char *)a->out);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) { return INFERENCE_CUDA_NATIVE_EXCEPTION; }
}

extern "C" int inference_cuda_row_score_batch_tile_launch(
    const inference_cuda_row_score_batch_tile_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!a || !stream || !a->out || !a->accum || !a->x || a->total_vocab < 2 ||
            a->total_vocab > 4194304 || a->tile_n < 1 || a->tile_n > a->total_vocab ||
            a->row_stride < a->tile_n || a->row_stride > 4194304 || a->count < 1 ||
            a->count > INFERENCE_CUDA_ROW_SCORE_BATCH_MAX || a->vocab_offset < 0 ||
            a->vocab_offset > a->total_vocab - a->tile_n ||
            (a->flags & ~(INFERENCE_CUDA_ROW_SCORE_TILE_FIRST |
                          INFERENCE_CUDA_ROW_SCORE_TILE_LAST)) != 0u)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const uintptr_t out = (uintptr_t)a->out;
        const uintptr_t acc = (uintptr_t)a->accum;
        const uintptr_t x = (uintptr_t)a->x;
        if (out % 4 || acc % 8 || x % 4) return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t out_bytes = (size_t)a->count * 60u;
        const size_t acc_bytes = (size_t)a->count * (size_t)INFERENCE_CUDA_ROW_SCORE_ACCUM_BYTES;
        const size_t in_bytes =
            ((size_t)(a->count - 1) * (size_t)a->row_stride + (size_t)a->tile_n) * 4u;
        auto apart = [](uintptr_t p, size_t pb, uintptr_t q, size_t qb) {
            return p <= q ? pb <= q - p : qb <= p - q;
        };
        if (!apart(out, out_bytes, x, in_bytes) || !apart(out, out_bytes, acc, acc_bytes) ||
            !apart(acc, acc_bytes, x, in_bytes))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        RowScoreSelectedBatch selected{};
        for (int i = 0; i < a->count; ++i) {
            if (a->selected[i] >= (unsigned)a->total_vocab) return INFERENCE_CUDA_INVALID_ARGUMENT;
            selected.ids[i] = a->selected[i];
        }
        Failure failure;
        row_score_batch_tile_kernel<<<(unsigned)a->count, kWarpRowScoreThreads, 0,
                                      (cudaStream_t)stream>>>(
            (const float *)a->x, a->tile_n, a->row_stride, a->vocab_offset, a->total_vocab,
            a->flags, selected, (RowScoreAccum *)a->accum, (unsigned char *)a->out);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) { return INFERENCE_CUDA_NATIVE_EXCEPTION; }
}
