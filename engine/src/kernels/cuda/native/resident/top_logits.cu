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
 * and a bounded top-five report. `-inf` is an intentional mask; NaN/+inf are refused. */
__global__ void row_score_kernel(const float *x, int n, unsigned selected,
                                 unsigned *ids, float *lp, float *summary,
                                 unsigned *count, unsigned *status) {
    *status = 0;
    float best[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    unsigned best_id[5] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    int unmasked = 0;
    for (int i = 0; i < n; ++i) {
        const float value = x[i];
        if (isnan(value) || value == INFINITY) { *status = 1; return; }
        if (!isfinite(value)) continue;
        ++unmasked;
        for (int k = 0; k < 5; ++k) {
            if (value > best[k]) {
                for (int j = 4; j > k; --j) { best[j] = best[j-1]; best_id[j] = best_id[j-1]; }
                best[k] = value; best_id[k] = (unsigned)i; break;
            }
        }
    }
    if (unmasked < 2) { *status = 2; return; }
    if (selected >= (unsigned)n) { *status = 3; return; }
    if (!isfinite(x[selected])) { *status = 4; return; }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const float value = x[i];
        if (isfinite(value)) sum += exp((double)value - (double)best[0]);
    }
    const double normalizer = log(sum);
    double entropy = 0.0;
    for (int i = 0; i < n; ++i) {
        const float value = x[i];
        if (!isfinite(value)) continue;
        const double lp_i = (double)value - (double)best[0] - normalizer;
        entropy -= exp(lp_i) * lp_i;
    }
    const int top_count = unmasked < 5 ? unmasked : 5;
    *count = (unsigned)top_count;
    for (int k = 0; k < top_count; ++k) {
        ids[k] = best_id[k];
        lp[k] = (float)((double)best[k] - (double)best[0] - normalizer);
    }
    for (int k = top_count; k < 5; ++k) {
        ids[k] = 0;
        lp[k] = 0.0f;
    }
    summary[0] = (float)((double)x[selected] - (double)best[0] - normalizer);
    summary[1] = (float)entropy;
    summary[2] = (float)((double)best[0] - (double)x[selected]);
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
        row_score_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(
            (const float *)a->x, a->n, (unsigned)a->selected, (unsigned *)a->out,
            (float *)a->out + 5, (float *)a->out + 10, (unsigned *)a->out + 13,
            (unsigned *)a->out + 14);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) { return INFERENCE_CUDA_NATIVE_EXCEPTION; }
}
