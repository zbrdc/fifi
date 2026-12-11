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

namespace {
/* Compact scoring reduction: selected log-probability, full-row entropy, argmax/runner-up,
 * and a bounded top-five report. `-inf` is an intentional mask; NaN/+inf are refused.
 * One block scans the row in parallel; the merge keeps host ordering: value descending,
 * ties to the lower id. The selected value is read only after the block establishes `max`. */
constexpr int kRowScoreThreads = 512;
constexpr int kRowScoreTop = 5;

__device__ __forceinline__ bool ranks_before(float value, unsigned id, float other,
                                             unsigned other_id) {
    return value > other || (value == other && id < other_id);
}

__global__ void row_score_kernel(const float *x, int n, unsigned selected,
                                 unsigned *ids, float *lp, float *summary,
                                 unsigned *count, unsigned *status) {
    __shared__ float local_best[kRowScoreThreads][kRowScoreTop];
    __shared__ unsigned local_id[kRowScoreThreads][kRowScoreTop];
    __shared__ int local_unmasked[kRowScoreThreads];
    __shared__ double partial[kRowScoreThreads];
    __shared__ float block_max;
    __shared__ unsigned block_id[kRowScoreTop];
    __shared__ double block_normalizer;
    __shared__ int block_unmasked;
    __shared__ int block_status;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    if (tid == 0) block_status = 0;
    __syncthreads();
    float best[kRowScoreTop];
    unsigned best_id[kRowScoreTop];
    int unmasked = 0;
    bool bad = false;
#pragma unroll
    for (int k = 0; k < kRowScoreTop; ++k) {
        best[k] = -INFINITY;
        best_id[k] = UINT32_MAX;
    }
    for (int i = tid; i < n; i += stride) {
        const float value = x[i];
        if (isnan(value) || value == INFINITY) { bad = true; break; }
        if (!isfinite(value)) continue;
        ++unmasked;
#pragma unroll
        for (int k = 0; k < kRowScoreTop; ++k) {
            if (ranks_before(value, (unsigned)i, best[k], best_id[k])) {
                for (int j = kRowScoreTop - 1; j > k; --j) {
                    best[j] = best[j - 1];
                    best_id[j] = best_id[j - 1];
                }
                best[k] = value;
                best_id[k] = (unsigned)i;
                break;
            }
        }
    }
    if (bad) atomicExch(&block_status, 1);
#pragma unroll
    for (int k = 0; k < kRowScoreTop; ++k) {
        local_best[tid][k] = best[k];
        local_id[tid][k] = best_id[k];
    }
    local_unmasked[tid] = unmasked;
    __syncthreads();

    if (tid == 0) {
        float merged[kRowScoreTop];
        unsigned merged_id[kRowScoreTop];
#pragma unroll
        for (int k = 0; k < kRowScoreTop; ++k) {
            merged[k] = -INFINITY;
            merged_id[k] = UINT32_MAX;
        }
        int total = 0;
        for (int t = 0; t < blockDim.x; ++t) {
            total += local_unmasked[t];
#pragma unroll
            for (int k = 0; k < kRowScoreTop; ++k) {
                const float value = local_best[t][k];
                const unsigned id = local_id[t][k];
                if (id == UINT32_MAX) continue;
#pragma unroll
                for (int j = 0; j < kRowScoreTop; ++j) {
                    if (ranks_before(value, id, merged[j], merged_id[j])) {
                        for (int m = kRowScoreTop - 1; m > j; --m) {
                            merged[m] = merged[m - 1];
                            merged_id[m] = merged_id[m - 1];
                        }
                        merged[j] = value;
                        merged_id[j] = id;
                        break;
                    }
                }
            }
        }
        block_unmasked = total;
        block_max = merged[0];
        for (int k = 0; k < kRowScoreTop; ++k) block_id[k] = merged_id[k];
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
    }
    __syncthreads();
    if (*status != 0) return;

    const float max = block_max;
    double sum = 0.0;
    for (int i = tid; i < n; i += stride) {
        const float value = x[i];
        if (isfinite(value)) sum += exp((double)value - (double)max);
    }
    partial[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        for (int t = 0; t < blockDim.x; ++t) total += partial[t];
        block_normalizer = log(total);
    }
    __syncthreads();

    double entropy = 0.0;
    const double normalizer = block_normalizer;
    for (int i = tid; i < n; i += stride) {
        const float value = x[i];
        if (!isfinite(value)) continue;
        const double lp_i = (double)value - (double)max - normalizer;
        entropy -= exp(lp_i) * lp_i;
    }
    partial[tid] = entropy;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        for (int t = 0; t < blockDim.x; ++t) total += partial[t];
        const int top_count = block_unmasked < kRowScoreTop ? block_unmasked : kRowScoreTop;
        *count = (unsigned)top_count;
        summary[0] = (float)((double)x[selected] - (double)max - normalizer);
        summary[1] = (float)total;
        summary[2] = (float)((double)max - (double)x[selected]);
        for (int k = 0; k < top_count; ++k) {
            ids[k] = block_id[k];
            const int index = (int)block_id[k];
            lp[k] = (float)((double)x[index] - (double)max - normalizer);
        }
        for (int k = top_count; k < kRowScoreTop; ++k) {
            ids[k] = 0;
            lp[k] = 0.0f;
        }
    }
}
}

/* Fused compact reduction: one pass over the row accumulates the per-thread top five and the
 * online maximum, normalizer, and entropy numerator. The block merge keeps host ordering
 * (value descending, ties to the lower id) and rescales each thread's sums to the block max.
 * `-inf` is an intentional mask; NaN/+inf are refused. */
namespace {
__global__ void row_score_fused_kernel(const float *x, int n, unsigned selected,
                                      unsigned *ids, float *lp, float *summary,
                                      unsigned *count, unsigned *status) {
    __shared__ float local_best[kRowScoreThreads][kRowScoreTop];
    __shared__ unsigned local_id[kRowScoreThreads][kRowScoreTop];
    __shared__ int local_unmasked[kRowScoreThreads];
    __shared__ float local_max[kRowScoreThreads];
    __shared__ double local_z[kRowScoreThreads];
    __shared__ double local_s[kRowScoreThreads];
    __shared__ double partial_z[kRowScoreThreads];
    __shared__ double partial_s[kRowScoreThreads];
    __shared__ float block_max;
    __shared__ unsigned block_id[kRowScoreTop];
    __shared__ double block_normalizer;
    __shared__ int block_unmasked;
    __shared__ int block_status;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    if (tid == 0) block_status = 0;
    __syncthreads();
    float best[kRowScoreTop];
    unsigned best_id[kRowScoreTop];
    int unmasked = 0;
    bool bad = false;
    float max_seen = -INFINITY;
    double z = 0.0;
    double s = 0.0;
#pragma unroll
    for (int k = 0; k < kRowScoreTop; ++k) {
        best[k] = -INFINITY;
        best_id[k] = UINT32_MAX;
    }
    for (int i = tid; i < n; i += stride) {
        const float value = x[i];
        if (isnan(value) || value == INFINITY) { bad = true; break; }
        if (!isfinite(value)) continue;
        ++unmasked;
#pragma unroll
        for (int k = 0; k < kRowScoreTop; ++k) {
            if (ranks_before(value, (unsigned)i, best[k], best_id[k])) {
                for (int j = kRowScoreTop - 1; j > k; --j) {
                    best[j] = best[j - 1];
                    best_id[j] = best_id[j - 1];
                }
                best[k] = value;
                best_id[k] = (unsigned)i;
                break;
            }
        }
        if (value > max_seen) {
            if (z == 0.0) {
                max_seen = value;
                z = 1.0;
                s = 0.0;
            } else {
                const double delta = (double)max_seen - (double)value;
                const double scale = exp(delta);
                s = scale * (s + delta * z);
                z = scale * z + 1.0;
                max_seen = value;
            }
        } else {
            const double delta = (double)value - (double)max_seen;
            const double weight = exp(delta);
            z += weight;
            s += weight * delta;
        }
    }
    if (bad) atomicExch(&block_status, 1);
#pragma unroll
    for (int k = 0; k < kRowScoreTop; ++k) {
        local_best[tid][k] = best[k];
        local_id[tid][k] = best_id[k];
    }
    local_unmasked[tid] = unmasked;
    local_max[tid] = max_seen;
    local_z[tid] = z;
    local_s[tid] = s;
    __syncthreads();

    if (tid == 0) {
        float merged[kRowScoreTop];
        unsigned merged_id[kRowScoreTop];
#pragma unroll
        for (int k = 0; k < kRowScoreTop; ++k) {
            merged[k] = -INFINITY;
            merged_id[k] = UINT32_MAX;
        }
        int total = 0;
        for (int t = 0; t < blockDim.x; ++t) {
            total += local_unmasked[t];
#pragma unroll
            for (int k = 0; k < kRowScoreTop; ++k) {
                const float value = local_best[t][k];
                const unsigned id = local_id[t][k];
                if (id == UINT32_MAX) continue;
#pragma unroll
                for (int j = 0; j < kRowScoreTop; ++j) {
                    if (ranks_before(value, id, merged[j], merged_id[j])) {
                        for (int m = kRowScoreTop - 1; m > j; --m) {
                            merged[m] = merged[m - 1];
                            merged_id[m] = merged_id[m - 1];
                        }
                        merged[j] = value;
                        merged_id[j] = id;
                        break;
                    }
                }
            }
        }
        block_unmasked = total;
        block_max = merged[0];
        for (int k = 0; k < kRowScoreTop; ++k) block_id[k] = merged_id[k];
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
    }
    __syncthreads();
    if (*status != 0) return;

    const float max = block_max;
    double total_z = 0.0;
    double total_s = 0.0;
    if (local_z[tid] > 0.0 && isfinite(local_max[tid])) {
        const double delta = (double)local_max[tid] - (double)max;
        const double scale = exp(delta);
        total_z = local_z[tid] * scale;
        total_s = scale * (local_s[tid] + delta * local_z[tid]);
    }
    partial_z[tid] = total_z;
    partial_s[tid] = total_s;
    __syncthreads();
    if (tid == 0) {
        double z_total = 0.0;
        double s_total = 0.0;
        for (int t = 0; t < blockDim.x; ++t) {
            z_total += partial_z[t];
            s_total += partial_s[t];
        }
        const double normalizer = log(z_total);
        const double entropy = normalizer - s_total / z_total;
        const int top_count = block_unmasked < kRowScoreTop ? block_unmasked : kRowScoreTop;
        *count = (unsigned)top_count;
        summary[0] = (float)((double)x[selected] - (double)max - normalizer);
        summary[1] = (float)entropy;
        summary[2] = (float)((double)max - (double)x[selected]);
        for (int k = 0; k < top_count; ++k) {
            ids[k] = block_id[k];
            const int index = (int)block_id[k];
            lp[k] = (float)((double)x[index] - (double)max - normalizer);
        }
        for (int k = top_count; k < kRowScoreTop; ++k) {
            ids[k] = 0;
            lp[k] = 0.0f;
        }
    }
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
        row_score_fused_kernel<<<1, kRowScoreThreads, 0, (cudaStream_t)stream>>>(
            (const float *)a->x, a->n, (unsigned)a->selected, (unsigned *)a->out,
            (float *)a->out + 5, (float *)a->out + 10, (unsigned *)a->out + 13,
            (unsigned *)a->out + 14);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) { return INFERENCE_CUDA_NATIVE_EXCEPTION; }
}
