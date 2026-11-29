/* Lossless certified quantized greedy head screening on an explicit stream. */
#include <cuda_runtime.h>

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/cert_head_screen.h"

namespace {

using State = inference_cuda_cert_head_screen_state;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr unsigned kMaxGridBlocks = 65535u;

bool aligned(const void *p, size_t a) { return (uintptr_t)p % a == 0; }

bool apart(const void *a, size_t ab, const void *b, size_t bb) {
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x <= y ? ab <= y - x : bb <= x - y;
}

bool mul_overflow(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return true;
    *out = a * b;
    return false;
}

__device__ unsigned long long double_to_ordered(double d) {
    const unsigned long long bits =
        static_cast<unsigned long long>(__double_as_longlong(d));
    return (bits & 0x8000000000000000ULL) != 0ULL
               ? ~bits
               : (bits ^ 0x8000000000000000ULL);
}

__device__ double ordered_to_double(unsigned long long ordered) {
    const unsigned long long bits = (ordered & 0x8000000000000000ULL) != 0ULL
                                        ? (ordered ^ 0x8000000000000000ULL)
                                        : ~ordered;
    return __longlong_as_double(static_cast<long long>(bits));
}

/* Stage 0: computes sound upper bounds on ||x||_2 and ||x||_1 in f64, flags
 * non-finite inputs or norm overflow, and resets state and cand_count so
 * callers need not pre-zero scratch buffers. */
__global__ void cert_head_screen_norms_kernel(const float *x, size_t hidden,
                                              State *state, uint32_t *cand_count) {
    __shared__ double shared_sq[kWarps];
    __shared__ double shared_abs[kWarps];
    __shared__ unsigned shared_bad[kWarps];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    double sq_sum = 0.0;
    double abs_sum = 0.0;
    bool bad = false;

    for (size_t j = (size_t)threadIdx.x; j < hidden; j += (size_t)kThreads) {
        const float xv = x[j];
        if (!isfinite(xv)) {
            bad = true;
        } else {
            const double d = (double)xv;
            sq_sum += d * d;
            abs_sum += fabs(d);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq_sum += __shfl_down_sync(0xffffffffu, sq_sum, offset);
        abs_sum += __shfl_down_sync(0xffffffffu, abs_sum, offset);
    }
    const unsigned warp_bad = __any_sync(0xffffffffu, bad) ? 1u : 0u;

    if (lane == 0) {
        shared_sq[warp] = sq_sum;
        shared_abs[warp] = abs_sum;
        shared_bad[warp] = warp_bad;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        double total_sq = 0.0;
        double total_abs = 0.0;
        unsigned any_bad = 0u;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total_sq += shared_sq[w];
            total_abs += shared_abs[w];
            any_bad |= shared_bad[w];
        }

        const double slack = ((double)hidden + 4.0) * DBL_EPSILON;
        const double x_l2 =
            (total_sq == 0.0) ? 0.0 : (sqrt(total_sq) * (1.0 + slack) + DBL_MIN);
        const double x_l1 =
            (total_abs == 0.0) ? 0.0 : (total_abs * (1.0 + slack) + DBL_MIN);

        if (!isfinite(x_l2) || !isfinite(x_l1)) {
            any_bad = 1u;
        }

        state->best_lb_bits = double_to_ordered(-INFINITY);
        state->x_l2 = (any_bad != 0u) ? 0.0 : x_l2;
        state->x_l1 = (any_bad != 0u) ? 0.0 : x_l1;
        state->non_finite = any_bad;
        state->pad = 0u;
        *cand_count = 0u;
    }
}

/* Stage 1: evaluates per-row screened dot products and sound [lower, upper]
 * intervals in f64 (one warp per vocabulary row), updating state->best_lb_bits
 * with one atomicMax per block. */
__global__ void cert_head_screen_bounds_kernel(const int8_t *w_q,
                                               const float *row_scale,
                                               const double *err_l2,
                                               const double *err_linf,
                                               const float *x,
                                               double *bounds_out,
                                               State *state,
                                               size_t vocab,
                                               size_t hidden) {
    __shared__ double shared_lb[kWarps];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t warp_global = (size_t)blockIdx.x * (size_t)kWarps + (size_t)warp;
    const size_t total_warps = (size_t)gridDim.x * (size_t)kWarps;

    const bool input_bad = (state->non_finite != 0u);
    if (input_bad) {
        if (lane == 0) {
            for (size_t v = warp_global; v < vocab; v += total_warps) {
                bounds_out[2 * v] = -INFINITY;
                bounds_out[2 * v + 1] = INFINITY;
            }
        }
        return;
    }

    const double x_l2 = state->x_l2;
    const double x_l1 = state->x_l1;
    const double slack = ((double)hidden + 4.0) * DBL_EPSILON;
    const double rounding_scale = 4.0 * slack;

    double warp_best_lb = -INFINITY;

    for (size_t v = warp_global; v < vocab; v += total_warps) {
        const double scale = (double)row_scale[v];
        const double e_l2 = err_l2[v];
        const double e_linf = err_linf[v];
        const bool row_bad = !isfinite(scale) || scale < 0.0 || !isfinite(e_l2) ||
                             e_l2 < 0.0 || !isfinite(e_linf) || e_linf < 0.0;

        double q_dot = 0.0;
        if (!row_bad && scale != 0.0) {
            const int8_t *row_q = w_q + v * hidden;
            for (size_t j = (size_t)lane; j < hidden; j += 32) {
                q_dot += (double)row_q[j] * (double)x[j];
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                q_dot += __shfl_down_sync(0xffffffffu, q_dot, offset);
            }
        }

        if (lane == 0) {
            if (row_bad) {
                bounds_out[2 * v] = -INFINITY;
                bounds_out[2 * v + 1] = INFINITY;
                atomicOr(&state->non_finite, 1u);
            } else {
                const double approx = (scale == 0.0) ? 0.0 : scale * q_dot;
                const double bound_l2 = e_l2 * x_l2;
                const double bound_linf = e_linf * x_l1;
                const double quant_bound = fmin(bound_l2, bound_linf);
                const double row_max_bound = scale * 127.0;
                const double rounding_eps =
                    rounding_scale * row_max_bound * x_l1 + 4.0 * DBL_EPSILON * fabs(approx);
                const double margin = quant_bound + rounding_eps;
                const double lower = approx - margin;
                const double upper = approx + margin;
                if (!isfinite(lower) || !isfinite(upper)) {
                    bounds_out[2 * v] = -INFINITY;
                    bounds_out[2 * v + 1] = INFINITY;
                    atomicOr(&state->non_finite, 1u);
                } else {
                    bounds_out[2 * v] = lower;
                    bounds_out[2 * v + 1] = upper;
                    if (lower > warp_best_lb) {
                        warp_best_lb = lower;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        shared_lb[warp] = warp_best_lb;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        double block_best_lb = -INFINITY;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (shared_lb[w] > block_best_lb) {
                block_best_lb = shared_lb[w];
            }
        }
        if (isfinite(block_best_lb)) {
            atomicMax(&state->best_lb_bits, double_to_ordered(block_best_lb));
        }
    }
}

/* Stage 2: compacts every row with upper[v] >= best_lb (or all rows if
 * non_finite was flagged) into cand_ids up to max_candidates, while counting
 * the full surviving set in cand_count so callers detect overflow cleanly. */
__global__ void cert_head_screen_filter_kernel(const double *bounds_out,
                                               const State *state,
                                               uint32_t *cand_ids,
                                               uint32_t *cand_count,
                                               size_t vocab,
                                               size_t max_candidates) {
    const bool any_bad = (state->non_finite != 0u);
    const double best_lb = ordered_to_double(state->best_lb_bits);
    const int lane = threadIdx.x & 31;
    const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;

    for (size_t base = (size_t)blockIdx.x * (size_t)blockDim.x; base < vocab; base += stride) {
        const size_t v = base + (size_t)threadIdx.x;
        bool keep = false;
        if (v < vocab) {
            const double upper = bounds_out[2 * v + 1];
            keep = any_bad || !(upper < best_lb);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (mask != 0u) {
            uint32_t warp_base = 0u;
            if (lane == 0) {
                warp_base = atomicAdd(cand_count, (uint32_t)__popc(mask));
            }
            warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
            if (keep) {
                const uint32_t lane_mask = (1u << lane) - 1u;
                const uint32_t slot = warp_base + (uint32_t)__popc(mask & lane_mask);
                if ((size_t)slot < max_candidates) {
                    cand_ids[slot] = (uint32_t)v;
                }
            }
        }
    }
}

struct SpanCheck {
    const void *ptr;
    size_t bytes;
};

bool valid(const inference_cuda_cert_head_screen_args *args, void *stream) {
    if (args == NULL || stream == NULL) return false;
    if (args->w_q == NULL || args->row_scale == NULL || args->err_l2 == NULL ||
        args->err_linf == NULL || args->x == NULL || args->bounds_out == NULL ||
        args->state == NULL || args->cand_ids == NULL || args->cand_count == NULL) {
        return false;
    }
    if (args->vocab == 0 || args->vocab > INFERENCE_CUDA_CERT_HEAD_SCREEN_MAX_VOCAB ||
        args->hidden == 0 || args->hidden > INFERENCE_CUDA_CERT_HEAD_SCREEN_MAX_HIDDEN ||
        args->max_candidates == 0 ||
        args->max_candidates > INFERENCE_CUDA_CERT_HEAD_SCREEN_MAX_VOCAB) {
        return false;
    }
    if (!aligned(args->row_scale, 4) || !aligned(args->err_l2, 8) ||
        !aligned(args->err_linf, 8) || !aligned(args->x, 4) ||
        !aligned(args->bounds_out, 8) || !aligned(args->state, 8) ||
        !aligned(args->cand_ids, 4) || !aligned(args->cand_count, 4)) {
        return false;
    }

    size_t w_q_bytes = 0, scale_bytes = 0, err_bytes = 0, x_bytes = 0;
    size_t bounds_bytes = 0, cand_ids_bytes = 0;
    if (mul_overflow(args->vocab, args->hidden, &w_q_bytes) ||
        mul_overflow(args->vocab, sizeof(float), &scale_bytes) ||
        mul_overflow(args->vocab, sizeof(double), &err_bytes) ||
        mul_overflow(args->hidden, sizeof(float), &x_bytes) ||
        mul_overflow(args->vocab, 2 * sizeof(double), &bounds_bytes) ||
        mul_overflow(args->max_candidates, sizeof(uint32_t), &cand_ids_bytes)) {
        return false;
    }

    const SpanCheck outputs[4] = {
        {args->bounds_out, bounds_bytes},
        {args->state, INFERENCE_CUDA_CERT_HEAD_SCREEN_STATE_BYTES},
        {args->cand_ids, cand_ids_bytes},
        {args->cand_count, sizeof(uint32_t)},
    };
    const SpanCheck inputs[5] = {
        {args->w_q, w_q_bytes},
        {args->row_scale, scale_bytes},
        {args->err_l2, err_bytes},
        {args->err_linf, err_bytes},
        {args->x, x_bytes},
    };

    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (!apart(outputs[i].ptr, outputs[i].bytes, outputs[j].ptr, outputs[j].bytes)) {
                return false;
            }
        }
        for (int j = 0; j < 5; ++j) {
            if (!apart(outputs[i].ptr, outputs[i].bytes, inputs[j].ptr, inputs[j].bytes)) {
                return false;
            }
        }
    }
    return true;
}

unsigned capped_grid(size_t blocks) {
    if (blocks == 0) return 1u;
    return blocks > (size_t)kMaxGridBlocks ? kMaxGridBlocks : (unsigned)blocks;
}

}  // namespace

extern "C" int inference_cuda_cert_head_screen_launch(
    const inference_cuda_cert_head_screen_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(args, stream)) return INFERENCE_CUDA_INVALID_ARGUMENT;

        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        State *state = static_cast<State *>(args->state);
        double *bounds_out = static_cast<double *>(args->bounds_out);
        uint32_t *cand_ids = static_cast<uint32_t *>(args->cand_ids);
        uint32_t *cand_count = static_cast<uint32_t *>(args->cand_count);

        Failure failure;
        cert_head_screen_norms_kernel<<<1u, kThreads, 0, s>>>(
            static_cast<const float *>(args->x), args->hidden, state, cand_count);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);

        if (failure.ok()) {
            const unsigned bounds_grid =
                capped_grid((args->vocab + (size_t)kWarps - 1) / (size_t)kWarps);
            cert_head_screen_bounds_kernel<<<bounds_grid, kThreads, 0, s>>>(
                static_cast<const int8_t *>(args->w_q),
                static_cast<const float *>(args->row_scale),
                static_cast<const double *>(args->err_l2),
                static_cast<const double *>(args->err_linf),
                static_cast<const float *>(args->x),
                bounds_out,
                state,
                args->vocab,
                args->hidden);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }

        if (failure.ok()) {
            const unsigned filter_grid =
                capped_grid((args->vocab + (size_t)kThreads - 1) / (size_t)kThreads);
            cert_head_screen_filter_kernel<<<filter_grid, kThreads, 0, s>>>(
                bounds_out, state, cand_ids, cand_count, args->vocab, args->max_candidates);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }

        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
