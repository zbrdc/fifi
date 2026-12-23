/* Mamba-2 decode-step kernels: see mamba_step.h for the contract. The
 * arithmetic mirrors forward/mamba.rs exactly — sequential F32 rounding
 * per multiply and add, the threshold-20 softplus, the two-branch SiLU —
 * so a gate run can diff the device output against the host step. */
#include "mamba_step.h"
#include "device.h"

#include <atomic>
#include <cmath>
#include <cstdint>

namespace {

constexpr unsigned kStepThreads = 128;

/* The host silu of forward/mamba.rs: x >= 0 uses 1/(1+exp(-x)); x < 0 uses
 * exp(x)/(1+exp(x)), which is overflow-safe for large negative x. */
__device__ __forceinline__ float silu_device(float x) {
    if (x >= 0.0f) {
        return __fmul_rn(x, __frcp_rn(__fadd_rn(1.0f, expf(-x))));
    }
    const float ex = expf(x);
    return __fmul_rn(x, __fdiv_rn(ex, __fadd_rn(1.0f, ex)));
}

__global__ void conv1d_step_kernel(
    float *conv_state, const float *xbc, const float *weight,
    const float *bias, float *out, unsigned int *nonfinite,
    size_t conv_dim, size_t kernel) {
    const size_t stride = blockDim.x * gridDim.x;
    for (size_t ch = blockIdx.x * blockDim.x + threadIdx.x; ch < conv_dim;
         ch += stride) {
        float *state = conv_state + ch * kernel;
        for (size_t i = 0; i + 1 < kernel; ++i)
            state[i] = state[i + 1];
        state[kernel - 1] = xbc[ch];
        const float *w = weight + ch * kernel;
        float sum = 0.0f;
        for (size_t i = 0; i < kernel; ++i)
            sum = __fadd_rn(sum, __fmul_rn(state[i], w[i]));
        sum = __fadd_rn(sum, bias[ch]);
        const float value = silu_device(sum);
        if (!isfinite(value))
            atomicOr(nonfinite, 1u);
        else
            out[ch] = value;
    }
}

__global__ void ssm_step_kernel(
    float *ssm_state, const float *x, const float *b, const float *c,
    const float *dt, const float *dt_bias, const float *a_log,
    const float *d, float *out, unsigned int *nonfinite,
    size_t num_heads, size_t head_dim, size_t state_size, size_t n_groups,
    float time_step_min) {
    const size_t stride = blockDim.x * gridDim.x;
    const size_t total = num_heads * head_dim;
    const size_t heads_per_group = num_heads / n_groups;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += stride) {
        const size_t h = i / head_dim;
        const size_t dim = i % head_dim;
        /* Per-head scalars; every thread of a head recomputes them, which
         * keeps the kernel dependency-free at the cost of three exp calls. */
        const float raw = __fadd_rn(dt[h], dt_bias[h]);
        const float sp = raw > 20.0f ? raw : logf(__fadd_rn(1.0f, expf(raw)));
        const float step = fmaxf(sp, time_step_min);
        const float a = -expf(a_log[h]);
        const float decay = expf(__fmul_rn(step, a));
        const size_t group = h / heads_per_group;
        float *state = ssm_state + i * state_size;
        const float *bg = b + group * state_size;
        const float *cg = c + group * state_size;
        const float xi = x[i];
        float y = 0.0f;
        for (size_t n = 0; n < state_size; ++n) {
            const float updated =
                __fadd_rn(__fmul_rn(state[n], decay),
                          __fmul_rn(__fmul_rn(step, bg[n]), xi));
            state[n] = updated;
            y = __fadd_rn(y, __fmul_rn(updated, cg[n]));
        }
        const float value = __fadd_rn(y, __fmul_rn(d[h], xi));
        if (!isfinite(value))
            atomicOr(nonfinite, 1u);
        else
            out[i] = value;
    }
}

bool step_usable(const void *p, size_t bytes, size_t need) {
    return p != nullptr && bytes >= need &&
           reinterpret_cast<uintptr_t>(p) % alignof(float) == 0;
}

unsigned grid_for(size_t count) {
    const size_t blocks = (count + kStepThreads - 1) / kStepThreads;
    return static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
}

}  // namespace

extern "C" int inference_cuda_mamba_conv1d_step_launch(
    float *conv_state, size_t conv_state_bytes,
    const float *xbc, size_t xbc_bytes,
    const float *weight, size_t weight_bytes,
    const float *bias, size_t bias_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t conv_dim, size_t conv_kernel,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (conv_dim == 0 || conv_kernel == 0 ||
            !step_usable(conv_state, conv_state_bytes, conv_dim * conv_kernel * sizeof(float)) ||
            !step_usable(xbc, xbc_bytes, conv_dim * sizeof(float)) ||
            !step_usable(weight, weight_bytes, conv_dim * conv_kernel * sizeof(float)) ||
            !step_usable(bias, bias_bytes, conv_dim * sizeof(float)) ||
            !step_usable(out, out_bytes, conv_dim * sizeof(float)) ||
            nonfinite == nullptr)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        failure.record(cudaMemsetAsync(nonfinite, 0, 4, s),
                       INFERENCE_CUDA_STAGE_COPY);
        if (failure.ok())
            conv1d_step_kernel<<<grid_for(conv_dim), kStepThreads, 0, s>>>(
                conv_state, xbc, weight, bias, out, nonfinite, conv_dim,
                conv_kernel);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

extern "C" int inference_cuda_mamba_ssm_step_launch(
    float *ssm_state, size_t ssm_state_bytes,
    const float *x, size_t x_bytes,
    const float *b, size_t b_bytes,
    const float *c, size_t c_bytes,
    const float *dt, size_t dt_bytes,
    const float *dt_bias, size_t dt_bias_bytes,
    const float *a_log, size_t a_log_bytes,
    const float *d, size_t d_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t num_heads, size_t head_dim, size_t state_size, size_t n_groups,
    float time_step_min,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        const size_t total = num_heads * head_dim;
        if (num_heads == 0 || head_dim == 0 || state_size == 0 ||
            n_groups == 0 || num_heads % n_groups != 0 ||
            !step_usable(ssm_state, ssm_state_bytes,
                         total * state_size * sizeof(float)) ||
            !step_usable(x, x_bytes, total * sizeof(float)) ||
            !step_usable(b, b_bytes, n_groups * state_size * sizeof(float)) ||
            !step_usable(c, c_bytes, n_groups * state_size * sizeof(float)) ||
            !step_usable(dt, dt_bytes, num_heads * sizeof(float)) ||
            !step_usable(dt_bias, dt_bias_bytes, num_heads * sizeof(float)) ||
            !step_usable(a_log, a_log_bytes, num_heads * sizeof(float)) ||
            !step_usable(d, d_bytes, num_heads * sizeof(float)) ||
            !step_usable(out, out_bytes, total * sizeof(float)) ||
            nonfinite == nullptr || !std::isfinite(time_step_min))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        failure.record(cudaMemsetAsync(nonfinite, 0, 4, s),
                       INFERENCE_CUDA_STAGE_COPY);
        if (failure.ok())
            ssm_step_kernel<<<grid_for(total), kStepThreads, 0, s>>>(
                ssm_state, x, b, c, dt, dt_bias, a_log, d, out, nonfinite,
                num_heads, head_dim, state_size, n_groups, time_step_min);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

namespace {

__global__ void gated_norm_kernel(
    const float *scan, const float *gate, const float *weight, float *out,
    unsigned int *nonfinite, size_t total, size_t group_size, float eps) {
    const size_t groups = total / group_size;
    const size_t stride = blockDim.x * gridDim.x;
    for (size_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups;
         g += stride) {
        float *o = out + g * group_size;
        const float *s = scan + g * group_size;
        const float *gt = gate + g * group_size;
        const float *w = weight + g * group_size;
        float variance = 0.0f;
        for (size_t i = 0; i < group_size; ++i) {
            o[i] = __fmul_rn(s[i], silu_device(gt[i]));
            variance = __fadd_rn(variance, __fmul_rn(o[i], o[i]));
        }
        variance = __fadd_rn(__fdiv_rn(variance, static_cast<float>(group_size)), eps);
        const float scale = __frsqrt_rn(variance);
        for (size_t i = 0; i < group_size; ++i) {
            const float value = __fmul_rn(__fmul_rn(o[i], scale), w[i]);
            if (!isfinite(value)) {
                atomicOr(nonfinite, 1u);
                return;
            }
            o[i] = value;
        }
    }
}

__global__ void residual_kernel(
    const float *y, const float *residual, float *out,
    unsigned int *nonfinite, size_t total) {
    const size_t stride = blockDim.x * gridDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += stride) {
        const float value = __fadd_rn(y[i], residual[i]);
        if (!isfinite(value))
            atomicOr(nonfinite, 1u);
        else
            out[i] = value;
    }
}

}  // namespace

extern "C" int inference_cuda_mamba_gated_norm_launch(
    const float *scan, size_t scan_bytes,
    const float *gate, size_t gate_bytes,
    const float *weight, size_t weight_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t total, size_t group_size, float eps,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (total == 0 || group_size == 0 || total % group_size != 0 ||
            !std::isfinite(eps) ||
            !step_usable(scan, scan_bytes, total * sizeof(float)) ||
            !step_usable(gate, gate_bytes, total * sizeof(float)) ||
            !step_usable(weight, weight_bytes, total * sizeof(float)) ||
            !step_usable(out, out_bytes, total * sizeof(float)) ||
            nonfinite == nullptr)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        failure.record(cudaMemsetAsync(nonfinite, 0, 4, s),
                       INFERENCE_CUDA_STAGE_COPY);
        if (failure.ok())
            gated_norm_kernel<<<grid_for(total / group_size), kStepThreads, 0, s>>>(
                scan, gate, weight, out, nonfinite, total, group_size, eps);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

extern "C" int inference_cuda_mamba_residual_launch(
    const float *y, size_t y_bytes,
    const float *residual, size_t residual_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t total,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (total == 0 ||
            !step_usable(y, y_bytes, total * sizeof(float)) ||
            !step_usable(residual, residual_bytes, total * sizeof(float)) ||
            !step_usable(out, out_bytes, total * sizeof(float)) ||
            nonfinite == nullptr)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        failure.record(cudaMemsetAsync(nonfinite, 0, 4, s),
                       INFERENCE_CUDA_STAGE_COPY);
        if (failure.ok())
            residual_kernel<<<grid_for(total), kStepThreads, 0, s>>>(
                y, residual, out, nonfinite, total);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

/* ---- Fast zero-memset Mamba-2 kernels (engine-wide) ---- */
namespace {

constexpr unsigned kWarp = 32;
constexpr unsigned kFastWarps = 4;
constexpr unsigned kFastThreads = kWarp * kFastWarps;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__host__ __device__ __forceinline__ bool is_aligned_16(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

bool nf_usable(const unsigned int *p) {
    return p != nullptr &&
           (reinterpret_cast<uintptr_t>(p) % alignof(unsigned int)) == 0;
}

bool ptr_apart(const void *a, size_t ab, const void *b, size_t bb) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? ab <= (y - x) : bb <= (x - y);
}

__global__ void conv1d_step_k4_kernel(
    float *__restrict__ conv_state, const float *__restrict__ xbc,
    const float *__restrict__ weight, const float *__restrict__ bias,
    float *__restrict__ out, unsigned int *__restrict__ nonfinite,
    size_t conv_dim) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t ch = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         ch < conv_dim; ch += stride) {
        const size_t base = ch * 4;
        const float s0 = conv_state[base + 1];
        const float s1 = conv_state[base + 2];
        const float s2 = conv_state[base + 3];
        const float s3 = xbc[ch];
        conv_state[base + 0] = s0;
        conv_state[base + 1] = s1;
        conv_state[base + 2] = s2;
        conv_state[base + 3] = s3;
        float sum = fmaf(s0, weight[base + 0],
                         fmaf(s1, weight[base + 1],
                              fmaf(s2, weight[base + 2],
                                   fmaf(s3, weight[base + 3], bias[ch]))));
        const float value = silu_device(sum);
        if (!isfinite(value))
            atomicOr(nonfinite, 1u);
        else
            out[ch] = value;
    }
}

/* One warp (32 lanes) per (head, dim) row; 4 warps per block.
 * Lane 0 computes per-head step/decay/d once and broadcasts via __shfl_sync.
 * Vectorized float4 path handles any state_size divisible by 4 when aligned. */
template <bool kVec4, bool kFuseGate>
__global__ void ssm_step_fast_kernel(
    float *__restrict__ ssm_state, const float *__restrict__ x,
    const float *__restrict__ b, const float *__restrict__ c,
    const float *__restrict__ dt, const float *__restrict__ dt_bias,
    const float *__restrict__ a_log, const float *__restrict__ d,
    const float *__restrict__ gate, float *__restrict__ out,
    unsigned int *__restrict__ nonfinite,
    size_t num_heads, size_t head_dim, size_t state_size, size_t n_groups,
    float time_step_min) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp_in_block = threadIdx.x >> 5;
    const size_t total = num_heads * head_dim;
    const size_t row_stride = static_cast<size_t>(gridDim.x) * kFastWarps;
    for (size_t row =
             static_cast<size_t>(blockIdx.x) * kFastWarps + warp_in_block;
         row < total; row += row_stride) {
        const size_t h = row / head_dim;
        const size_t heads_per_group = num_heads / n_groups;
        const size_t group = h / heads_per_group;

        float step = 0.0f;
        float decay = 0.0f;
        float dh = 0.0f;
        float xi = 0.0f;
        if (lane == 0) {
            const float raw = dt[h] + dt_bias[h];
            const float sp = raw > 20.0f ? raw : logf(1.0f + expf(raw));
            step = fmaxf(sp, time_step_min);
            const float a = -expf(a_log[h]);
            decay = expf(step * a);
            dh = d[h];
            xi = x[row];
        }
        step = __shfl_sync(0xffffffffu, step, 0);
        decay = __shfl_sync(0xffffffffu, decay, 0);
        dh = __shfl_sync(0xffffffffu, dh, 0);
        xi = __shfl_sync(0xffffffffu, xi, 0);
        const float step_xi = step * xi;

        float *state = ssm_state + row * state_size;
        const float *bg = b + group * state_size;
        const float *cg = c + group * state_size;
        float y = 0.0f;

        if (kVec4) {
            const size_t n4 = state_size >> 2;
            float4 *s4 = reinterpret_cast<float4 *>(state);
            const float4 *b4 = reinterpret_cast<const float4 *>(bg);
            const float4 *c4 = reinterpret_cast<const float4 *>(cg);
            for (size_t idx = lane; idx < n4; idx += kWarp) {
                float4 sv = s4[idx];
                const float4 bv = b4[idx];
                const float4 cv = c4[idx];
                sv.x = fmaf(sv.x, decay, step_xi * bv.x);
                sv.y = fmaf(sv.y, decay, step_xi * bv.y);
                sv.z = fmaf(sv.z, decay, step_xi * bv.z);
                sv.w = fmaf(sv.w, decay, step_xi * bv.w);
                s4[idx] = sv;
                y = fmaf(sv.x, cv.x, y);
                y = fmaf(sv.y, cv.y, y);
                y = fmaf(sv.z, cv.z, y);
                y = fmaf(sv.w, cv.w, y);
            }
        } else {
            for (size_t n = lane; n < state_size; n += kWarp) {
                const float updated = fmaf(state[n], decay, step_xi * bg[n]);
                state[n] = updated;
                y = fmaf(updated, cg[n], y);
            }
        }

        y = warp_sum(y);
        if (lane == 0) {
            float value = fmaf(dh, xi, y);
            if (kFuseGate) {
                value *= silu_device(gate[row]);
            }
            if (!isfinite(value))
                atomicOr(nonfinite, 1u);
            else
                out[row] = value;
        }
    }
}

/* One CTA (128 threads = 4 warps) per group; warp-shuffle + shared RMS sum. */
template <bool kApplyGate>
__global__ void gated_norm_fast_kernel(
    const float *scan, const float *__restrict__ gate,
    const float *__restrict__ weight, float *out,
    unsigned int *__restrict__ nonfinite,
    size_t group_size, float eps) {
    __shared__ float warp_sums[kFastWarps];
    const size_t g = blockIdx.x;
    const size_t base = g * group_size;
    const float *s = scan + base;
    const float *gt = kApplyGate ? (gate + base) : nullptr;
    const float *w = weight + base;
    float *o = out + base;

    float local = 0.0f;
    for (size_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float v = kApplyGate ? (s[i] * silu_device(gt[i])) : s[i];
        o[i] = v;
        local = fmaf(v, v, local);
    }
    local = warp_sum(local);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = local;
    __syncthreads();

    float total_sq = 0.0f;
    if (warp == 0) {
        total_sq = (lane < kFastWarps) ? warp_sums[lane] : 0.0f;
        total_sq = warp_sum(total_sq);
        if (lane == 0) {
            const float variance = total_sq / static_cast<float>(group_size) + eps;
            warp_sums[0] = __frsqrt_rn(variance);
        }
    }
    __syncthreads();

    const float scale = warp_sums[0];
    for (size_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float value = (o[i] * scale) * w[i];
        if (!isfinite(value)) {
            atomicOr(nonfinite, 1u);
        } else {
            o[i] = value;
        }
    }
}

__global__ void residual_fast_vec4_kernel(
    const float4 *y, const float4 *residual,
    float4 *out, unsigned int *__restrict__ nonfinite,
    size_t n4) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += stride) {
        const float4 a = y[i];
        const float4 b = residual[i];
        const float4 r = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
        if (!isfinite(r.x) || !isfinite(r.y) || !isfinite(r.z) || !isfinite(r.w))
            atomicOr(nonfinite, 1u);
        else
            out[i] = r;
    }
}

unsigned ssm_fast_grid(size_t total) {
    const size_t blocks = (total + kFastWarps - 1) / kFastWarps;
    return static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
}

}  // namespace

extern "C" int inference_cuda_mamba_conv1d_step_fast_launch(
    float *conv_state, size_t conv_state_bytes,
    const float *xbc, size_t xbc_bytes,
    const float *weight, size_t weight_bytes,
    const float *bias, size_t bias_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t conv_dim, size_t conv_kernel,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (conv_dim == 0 || conv_kernel == 0)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (conv_dim > SIZE_MAX / sizeof(float) ||
            conv_kernel > (SIZE_MAX / sizeof(float)) / conv_dim)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t state_bytes = conv_dim * conv_kernel * sizeof(float);
        const size_t vec_bytes = conv_dim * sizeof(float);
        if (!step_usable(conv_state, conv_state_bytes, state_bytes) ||
            !step_usable(xbc, xbc_bytes, vec_bytes) ||
            !step_usable(weight, weight_bytes, state_bytes) ||
            !step_usable(bias, bias_bytes, vec_bytes) ||
            !step_usable(out, out_bytes, vec_bytes) ||
            !nf_usable(nonfinite))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!ptr_apart(conv_state, state_bytes, xbc, vec_bytes) ||
            !ptr_apart(conv_state, state_bytes, weight, state_bytes) ||
            !ptr_apart(conv_state, state_bytes, bias, vec_bytes) ||
            !ptr_apart(conv_state, state_bytes, out, vec_bytes) ||
            !ptr_apart(out, vec_bytes, xbc, vec_bytes) ||
            !ptr_apart(out, vec_bytes, weight, state_bytes) ||
            !ptr_apart(out, vec_bytes, bias, vec_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), conv_state, state_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), out, vec_bytes))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (conv_kernel == 4) {
            conv1d_step_k4_kernel<<<grid_for(conv_dim), kStepThreads, 0, s>>>(
                conv_state, xbc, weight, bias, out, nonfinite, conv_dim);
        } else {
            conv1d_step_kernel<<<grid_for(conv_dim), kStepThreads, 0, s>>>(
                conv_state, xbc, weight, bias, out, nonfinite, conv_dim,
                conv_kernel);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

extern "C" int inference_cuda_mamba_ssm_step_fast_launch(
    float *ssm_state, size_t ssm_state_bytes,
    const float *x, size_t x_bytes,
    const float *b, size_t b_bytes,
    const float *c, size_t c_bytes,
    const float *dt, size_t dt_bytes,
    const float *dt_bias, size_t dt_bias_bytes,
    const float *a_log, size_t a_log_bytes,
    const float *d, size_t d_bytes,
    const float *gate, size_t gate_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t num_heads, size_t head_dim, size_t state_size, size_t n_groups,
    float time_step_min,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (num_heads == 0 || head_dim == 0 || state_size == 0 ||
            n_groups == 0 || num_heads % n_groups != 0 ||
            !std::isfinite(time_step_min) || time_step_min < 0.0f)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (num_heads > SIZE_MAX / head_dim)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t total = num_heads * head_dim;
        if (total > SIZE_MAX / sizeof(float) ||
            state_size > (SIZE_MAX / sizeof(float)) / total ||
            n_groups > (SIZE_MAX / sizeof(float)) / state_size)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t state_bytes = total * state_size * sizeof(float);
        const size_t total_bytes = total * sizeof(float);
        const size_t group_bytes = n_groups * state_size * sizeof(float);
        const size_t head_bytes = num_heads * sizeof(float);
        if (!step_usable(ssm_state, ssm_state_bytes, state_bytes) ||
            !step_usable(x, x_bytes, total_bytes) ||
            !step_usable(b, b_bytes, group_bytes) ||
            !step_usable(c, c_bytes, group_bytes) ||
            !step_usable(dt, dt_bytes, head_bytes) ||
            !step_usable(dt_bias, dt_bias_bytes, head_bytes) ||
            !step_usable(a_log, a_log_bytes, head_bytes) ||
            !step_usable(d, d_bytes, head_bytes) ||
            !step_usable(out, out_bytes, total_bytes) ||
            !nf_usable(nonfinite))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const bool fuse_gate = (gate != nullptr);
        if (fuse_gate && !step_usable(gate, gate_bytes, total_bytes))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!ptr_apart(ssm_state, state_bytes, out, total_bytes) ||
            !ptr_apart(ssm_state, state_bytes, x, total_bytes) ||
            !ptr_apart(ssm_state, state_bytes, b, group_bytes) ||
            !ptr_apart(ssm_state, state_bytes, c, group_bytes) ||
            !ptr_apart(ssm_state, state_bytes, dt, head_bytes) ||
            !ptr_apart(ssm_state, state_bytes, dt_bias, head_bytes) ||
            !ptr_apart(ssm_state, state_bytes, a_log, head_bytes) ||
            !ptr_apart(ssm_state, state_bytes, d, head_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), ssm_state, state_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), out, total_bytes) ||
            (fuse_gate && !ptr_apart(ssm_state, state_bytes, gate, total_bytes)))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const bool vec4 = (state_size % 4 == 0) &&
                          is_aligned_16(ssm_state) &&
                          is_aligned_16(b) &&
                          is_aligned_16(c);
        const unsigned grid = ssm_fast_grid(total);
        if (vec4 && fuse_gate) {
            ssm_step_fast_kernel<true, true><<<grid, kFastThreads, 0, s>>>(
                ssm_state, x, b, c, dt, dt_bias, a_log, d, gate, out, nonfinite,
                num_heads, head_dim, state_size, n_groups, time_step_min);
        } else if (vec4) {
            ssm_step_fast_kernel<true, false><<<grid, kFastThreads, 0, s>>>(
                ssm_state, x, b, c, dt, dt_bias, a_log, d, nullptr, out,
                nonfinite, num_heads, head_dim, state_size, n_groups,
                time_step_min);
        } else if (fuse_gate) {
            ssm_step_fast_kernel<false, true><<<grid, kFastThreads, 0, s>>>(
                ssm_state, x, b, c, dt, dt_bias, a_log, d, gate, out, nonfinite,
                num_heads, head_dim, state_size, n_groups, time_step_min);
        } else {
            ssm_step_fast_kernel<false, false><<<grid, kFastThreads, 0, s>>>(
                ssm_state, x, b, c, dt, dt_bias, a_log, d, nullptr, out,
                nonfinite, num_heads, head_dim, state_size, n_groups,
                time_step_min);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

extern "C" int inference_cuda_mamba_gated_norm_fast_launch(
    const float *scan, size_t scan_bytes,
    const float *gate, size_t gate_bytes,
    const float *weight, size_t weight_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t total, size_t group_size, float eps,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (total == 0 || group_size == 0 || total % group_size != 0 ||
            !std::isfinite(eps) || eps <= 0.0f)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (total > SIZE_MAX / sizeof(float))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t bytes = total * sizeof(float);
        const bool apply_gate = (gate != nullptr);
        if (!step_usable(scan, scan_bytes, bytes) ||
            (apply_gate && !step_usable(gate, gate_bytes, bytes)) ||
            !step_usable(weight, weight_bytes, bytes) ||
            !step_usable(out, out_bytes, bytes) ||
            !nf_usable(nonfinite))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!ptr_apart(nonfinite, sizeof(unsigned int), out, bytes) ||
            !ptr_apart(out, bytes, weight, bytes) ||
            (out != scan && !ptr_apart(out, bytes, scan, bytes)) ||
            (apply_gate && !ptr_apart(out, bytes, gate, bytes)))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const size_t groups = total / group_size;
        if (groups > 65535)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (apply_gate) {
            gated_norm_fast_kernel<true>
                <<<static_cast<unsigned>(groups), kFastThreads, 0, s>>>(
                    scan, gate, weight, out, nonfinite, group_size, eps);
        } else {
            gated_norm_fast_kernel<false>
                <<<static_cast<unsigned>(groups), kFastThreads, 0, s>>>(
                    scan, nullptr, weight, out, nonfinite, group_size, eps);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

extern "C" int inference_cuda_mamba_residual_fast_launch(
    const float *y, size_t y_bytes,
    const float *residual, size_t residual_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t total,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (total == 0 || total > SIZE_MAX / sizeof(float))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t bytes = total * sizeof(float);
        if (!step_usable(y, y_bytes, bytes) ||
            !step_usable(residual, residual_bytes, bytes) ||
            !step_usable(out, out_bytes, bytes) ||
            !nf_usable(nonfinite))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!ptr_apart(nonfinite, sizeof(unsigned int), out, bytes) ||
            (out != y && !ptr_apart(out, bytes, y, bytes)) ||
            (out != residual && !ptr_apart(out, bytes, residual, bytes)))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        if ((total % 4 == 0) && is_aligned_16(y) && is_aligned_16(residual) &&
            is_aligned_16(out)) {
            const size_t n4 = total >> 2;
            residual_fast_vec4_kernel<<<grid_for(n4), kStepThreads, 0, s>>>(
                reinterpret_cast<const float4 *>(y),
                reinterpret_cast<const float4 *>(residual),
                reinterpret_cast<float4 *>(out), nonfinite, n4);
        } else {
            residual_kernel<<<grid_for(total), kStepThreads, 0, s>>>(
                y, residual, out, nonfinite, total);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

/* ---------- Batched Mamba-2 prefill kernels (zero-memset, pure GPU HBM/SRAM) ---------- */

namespace {

constexpr size_t kConvTileT = 16;
constexpr int kGrpWarps = 8;
constexpr int kGrpThreads = kGrpWarps * kWarp;
constexpr int kSsmTileT = 8;

/* 2D-tiled k=4 causal depthwise conv1d prefill: breaks the n_rows serial chain into
 * independent kConvTileT-row tiles using proj halo rows (full SM occupancy, coalesced).
 * When ty_blocks > 1 (write_state == 0), conv_state is strictly read-only here and
 * updated afterward by conv1d_prefill_k4_commit_state_kernel to prevent inter-CTA races. */
__global__ void conv1d_prefill_k4_tiled_kernel(
    float *__restrict__ conv_state,
    const float *__restrict__ proj,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float *__restrict__ conv_out,
    unsigned int *__restrict__ nonfinite,
    size_t n_rows, size_t conv_dim, size_t inner_size, size_t proj_dim,
    int write_state) {
    const size_t t0 = static_cast<size_t>(blockIdx.y) * kConvTileT;
    if (t0 >= n_rows) return;
    const size_t t1 = (t0 + kConvTileT < n_rows) ? (t0 + kConvTileT) : n_rows;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    bool bad = false;

    for (size_t ch = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         ch < conv_dim; ch += stride) {
        const size_t base = ch * 4;
        float s0 = 0.0f, s1, s2, s3;
        if (t0 == 0) {
            s0 = conv_state[base + 0];
            s1 = conv_state[base + 1];
            s2 = conv_state[base + 2];
            s3 = conv_state[base + 3];
        } else {
            /* t0 >= kConvTileT = 16 >= 3, so all 3 halo rows live in proj (no conv_state read). */
            s1 = proj[(t0 - 3) * proj_dim + inner_size + ch];
            s2 = proj[(t0 - 2) * proj_dim + inner_size + ch];
            s3 = proj[(t0 - 1) * proj_dim + inner_size + ch];
        }
        const float w0 = weight[base + 0];
        const float w1 = weight[base + 1];
        const float w2 = weight[base + 2];
        const float w3 = weight[base + 3];
        const float b = bias[ch];
        for (size_t t = t0; t < t1; ++t) {
            const float x = proj[t * proj_dim + inner_size + ch];
            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = x;
            const float sum = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(s3, w3, b))));
            const float val = silu_device(sum);
            if (!isfinite(val))
                bad = true;
            else
                conv_out[t * conv_dim + ch] = val;
        }
        if (write_state != 0 && t1 == n_rows) {
            conv_state[base + 0] = s0;
            conv_state[base + 1] = s1;
            conv_state[base + 2] = s2;
            conv_state[base + 3] = s3;
        }
    }
    if (bad) atomicOr(nonfinite, 1u);
}

/* Updates conv_state from the last 4 rows of proj after multi-CTA conv1d_prefill_k4_tiled_kernel
 * completes (n_rows > kConvTileT >= 4 guaranteed by launcher). */
__global__ void conv1d_prefill_k4_commit_state_kernel(
    float *__restrict__ conv_state,
    const float *__restrict__ proj,
    size_t n_rows, size_t conv_dim, size_t inner_size, size_t proj_dim) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t ch = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         ch < conv_dim; ch += stride) {
        const size_t base = ch * 4;
        const size_t col = inner_size + ch;
        conv_state[base + 0] = proj[(n_rows - 4) * proj_dim + col];
        conv_state[base + 1] = proj[(n_rows - 3) * proj_dim + col];
        conv_state[base + 2] = proj[(n_rows - 2) * proj_dim + col];
        conv_state[base + 3] = proj[(n_rows - 1) * proj_dim + col];
    }
}

__global__ void conv1d_prefill_k4_kernel(
    float *__restrict__ conv_state,
    const float *__restrict__ proj,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float *__restrict__ conv_out,
    unsigned int *__restrict__ nonfinite,
    size_t n_rows, size_t conv_dim, size_t inner_size, size_t proj_dim) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t ch = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         ch < conv_dim; ch += stride) {
        const size_t base = ch * 4;
        float s0 = conv_state[base + 0];
        float s1 = conv_state[base + 1];
        float s2 = conv_state[base + 2];
        float s3 = conv_state[base + 3];
        const float w0 = weight[base + 0];
        const float w1 = weight[base + 1];
        const float w2 = weight[base + 2];
        const float w3 = weight[base + 3];
        const float b = bias[ch];
        bool bad = false;
        for (size_t t = 0; t < n_rows; ++t) {
            const float x = proj[t * proj_dim + inner_size + ch];
            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = x;
            const float sum = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(s3, w3, b))));
            const float val = silu_device(sum);
            if (!isfinite(val))
                bad = true;
            else
                conv_out[t * conv_dim + ch] = val;
        }
        conv_state[base + 0] = s0;
        conv_state[base + 1] = s1;
        conv_state[base + 2] = s2;
        conv_state[base + 3] = s3;
        if (bad) atomicOr(nonfinite, 1u);
    }
}

__global__ void conv1d_prefill_kernel(
    float *__restrict__ conv_state,
    const float *__restrict__ proj,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float *__restrict__ conv_out,
    unsigned int *__restrict__ nonfinite,
    size_t n_rows, size_t conv_dim, size_t conv_kernel,
    size_t inner_size, size_t proj_dim) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t ch = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         ch < conv_dim; ch += stride) {
        float *state = conv_state + ch * conv_kernel;
        const float *w = weight + ch * conv_kernel;
        const float b = bias[ch];
        bool bad = false;
        for (size_t t = 0; t < n_rows; ++t) {
            for (size_t i = 0; i + 1 < conv_kernel; ++i) state[i] = state[i + 1];
            state[conv_kernel - 1] = proj[t * proj_dim + inner_size + ch];
            float sum = b;
            for (size_t i = 0; i < conv_kernel; ++i) sum = fmaf(state[i], w[i], sum);
            const float val = silu_device(sum);
            if (!isfinite(val))
                bad = true;
            else
                conv_out[t * conv_dim + ch] = val;
        }
        if (bad) atomicOr(nonfinite, 1u);
    }
}

/* 1 warp per (head, head_dim) row, 4 warps/CTA; ssm_state lives in float4 registers
 * across all n_rows tokens (kVec4PerLane=1 => state_size=128, 2 => state_size=256).
 * Reads/writes ssm_state ONCE per prefill and precomputes a = -expf(a_log[h]) once. */
template <int kVec4PerLane, bool kFuseGate>
__global__ void ssm_prefill_reg_kernel(
    float *__restrict__ ssm_state,
    const float *__restrict__ conv_out,
    const float *__restrict__ proj,
    const float *__restrict__ dt_bias,
    const float *__restrict__ a_log,
    const float *__restrict__ d,
    float *__restrict__ out,
    unsigned int *__restrict__ nonfinite,
    size_t n_rows, size_t num_heads, size_t head_dim, size_t n_groups,
    size_t inner_size, size_t conv_dim, size_t proj_dim,
    float time_step_min) {
    constexpr size_t kStateSize = static_cast<size_t>(kVec4PerLane) * kWarp * 4u;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const size_t total = num_heads * head_dim;
    const size_t row_stride = static_cast<size_t>(gridDim.x) * kFastWarps;
    const size_t heads_per_group = num_heads / n_groups;
    const size_t grouped = n_groups * kStateSize;

    for (size_t row = static_cast<size_t>(blockIdx.x) * kFastWarps + warp;
         row < total; row += row_stride) {
        const size_t h = row / head_dim;
        const size_t group = h / heads_per_group;

        float4 *s4 = reinterpret_cast<float4 *>(ssm_state + row * kStateSize);
        float4 st[kVec4PerLane];
        #pragma unroll
        for (int k = 0; k < kVec4PerLane; ++k) st[k] = s4[lane + k * kWarp];

        float dt_b = 0.0f;
        float a_neg = 0.0f;
        float dh = 0.0f;
        if (lane == 0) {
            dt_b = dt_bias[h];
            a_neg = -expf(a_log[h]);
            dh = d[h];
        }
        dt_b = __shfl_sync(0xffffffffu, dt_b, 0);
        a_neg = __shfl_sync(0xffffffffu, a_neg, 0);
        dh = __shfl_sync(0xffffffffu, dh, 0);

        bool bad = false;
        const size_t dt_col = inner_size + conv_dim + h;
        const size_t b_col = inner_size + group * kStateSize;
        const size_t c_col = inner_size + grouped + group * kStateSize;

        for (size_t t = 0; t < n_rows; ++t) {
            const float *c_row = conv_out + t * conv_dim;
            const float *p_row = proj + t * proj_dim;
            float step = 0.0f;
            float decay = 0.0f;
            float xi = 0.0f;
            if (lane == 0) {
                const float raw = p_row[dt_col] + dt_b;
                const float sp = raw > 20.0f ? raw : logf(1.0f + expf(raw));
                step = fmaxf(sp, time_step_min);
                decay = expf(step * a_neg);
                xi = c_row[row];
            }
            step = __shfl_sync(0xffffffffu, step, 0);
            decay = __shfl_sync(0xffffffffu, decay, 0);
            xi = __shfl_sync(0xffffffffu, xi, 0);
            const float step_xi = step * xi;

            const float4 *b4 = reinterpret_cast<const float4 *>(c_row + b_col);
            const float4 *c4 = reinterpret_cast<const float4 *>(c_row + c_col);
            float y = 0.0f;
            #pragma unroll
            for (int k = 0; k < kVec4PerLane; ++k) {
                const size_t idx = lane + k * kWarp;
                const float4 bv = b4[idx];
                const float4 cv = c4[idx];
                st[k].x = fmaf(st[k].x, decay, step_xi * bv.x);
                st[k].y = fmaf(st[k].y, decay, step_xi * bv.y);
                st[k].z = fmaf(st[k].z, decay, step_xi * bv.z);
                st[k].w = fmaf(st[k].w, decay, step_xi * bv.w);
                y = fmaf(st[k].x, cv.x, y);
                y = fmaf(st[k].y, cv.y, y);
                y = fmaf(st[k].z, cv.z, y);
                y = fmaf(st[k].w, cv.w, y);
            }
            y = warp_sum(y);
            if (lane == 0) {
                float val = fmaf(dh, xi, y);
                if (kFuseGate) val *= silu_device(p_row[row]);
                if (!isfinite(val))
                    bad = true;
                else
                    out[t * inner_size + row] = val;
            }
        }

        #pragma unroll
        for (int k = 0; k < kVec4PerLane; ++k) s4[lane + k * kWarp] = st[k];
        if (bad) atomicOr(nonfinite, 1u);
    }
}

/* Group-shared B/C tiled Mamba-2 prefill: 1 CTA per (group, p), up to kGrpWarps heads
 * share coalesced float4 B/C tiles in __shared__ memory (eliminates heads_per_group-way
 * global B/C re-reads while keeping ssm_state strictly in float4 registers). */
template <int kVec4PerLane, bool kFuseGate>
__global__ void ssm_prefill_grp_shared_kernel(
    float *__restrict__ ssm_state,
    const float *__restrict__ conv_out,
    const float *__restrict__ proj,
    const float *__restrict__ dt_bias,
    const float *__restrict__ a_log,
    const float *__restrict__ d,
    float *__restrict__ out,
    unsigned int *__restrict__ nonfinite,
    size_t n_rows, size_t num_heads, size_t head_dim, size_t n_groups,
    size_t inner_size, size_t conv_dim, size_t proj_dim,
    float time_step_min) {
    constexpr int kVec4s = kVec4PerLane * kWarp;
    constexpr size_t kStateSize = static_cast<size_t>(kVec4s) * 4u;
    __shared__ float4 b_sh[kSsmTileT][kVec4s];
    __shared__ float4 c_sh[kSsmTileT][kVec4s];

    const unsigned tx = threadIdx.x;
    const unsigned lane = tx & 31u;
    const unsigned warp = tx >> 5;
    const size_t heads_per_group = num_heads / n_groups;
    const size_t group = static_cast<size_t>(blockIdx.x) / head_dim;
    const size_t p = static_cast<size_t>(blockIdx.x) % head_dim;
    const size_t grouped = n_groups * kStateSize;
    const size_t b_col = inner_size + group * kStateSize;
    const size_t c_col = inner_size + grouped + group * kStateSize;

    const bool active = warp < heads_per_group;
    const size_t h = group * heads_per_group + warp;
    const size_t row = h * head_dim + p;
    const size_t dt_col = inner_size + conv_dim + h;

    float4 *s4 = active ? reinterpret_cast<float4 *>(ssm_state + row * kStateSize) : nullptr;
    float4 st[kVec4PerLane];
    float dt_b = 0.0f;
    float a_neg = 0.0f;
    float dh = 0.0f;
    if (active) {
        #pragma unroll
        for (int k = 0; k < kVec4PerLane; ++k) st[k] = s4[lane + k * kWarp];
        if (lane == 0) {
            dt_b = dt_bias[h];
            a_neg = -expf(a_log[h]);
            dh = d[h];
        }
        dt_b = __shfl_sync(0xffffffffu, dt_b, 0);
        a_neg = __shfl_sync(0xffffffffu, a_neg, 0);
        dh = __shfl_sync(0xffffffffu, dh, 0);
    }

    bool bad = false;
    for (size_t t0 = 0; t0 < n_rows; t0 += kSsmTileT) {
        const size_t chunk = (t0 + kSsmTileT < n_rows) ? kSsmTileT : (n_rows - t0);
        const int total_vec = static_cast<int>(chunk) * kVec4s;
        for (int i = static_cast<int>(tx); i < total_vec; i += kGrpThreads) {
            const int ti = i / kVec4s;
            const int vi = i - ti * kVec4s;
            const float *c_row = conv_out + (t0 + static_cast<size_t>(ti)) * conv_dim;
            b_sh[ti][vi] = reinterpret_cast<const float4 *>(c_row + b_col)[vi];
            c_sh[ti][vi] = reinterpret_cast<const float4 *>(c_row + c_col)[vi];
        }
        __syncthreads();

        if (active) {
            for (size_t ti = 0; ti < chunk; ++ti) {
                const size_t t = t0 + ti;
                const float *c_row = conv_out + t * conv_dim;
                const float *p_row = proj + t * proj_dim;
                float step = 0.0f;
                float decay = 0.0f;
                float xi = 0.0f;
                if (lane == 0) {
                    const float raw = p_row[dt_col] + dt_b;
                    const float sp = raw > 20.0f ? raw : logf(1.0f + expf(raw));
                    step = fmaxf(sp, time_step_min);
                    decay = expf(step * a_neg);
                    xi = c_row[row];
                }
                step = __shfl_sync(0xffffffffu, step, 0);
                decay = __shfl_sync(0xffffffffu, decay, 0);
                xi = __shfl_sync(0xffffffffu, xi, 0);
                const float step_xi = step * xi;

                float y = 0.0f;
                #pragma unroll
                for (int k = 0; k < kVec4PerLane; ++k) {
                    const int vi = static_cast<int>(lane) + k * kWarp;
                    const float4 bv = b_sh[ti][vi];
                    const float4 cv = c_sh[ti][vi];
                    st[k].x = fmaf(st[k].x, decay, step_xi * bv.x);
                    st[k].y = fmaf(st[k].y, decay, step_xi * bv.y);
                    st[k].z = fmaf(st[k].z, decay, step_xi * bv.z);
                    st[k].w = fmaf(st[k].w, decay, step_xi * bv.w);
                    y = fmaf(st[k].x, cv.x, y);
                    y = fmaf(st[k].y, cv.y, y);
                    y = fmaf(st[k].z, cv.z, y);
                    y = fmaf(st[k].w, cv.w, y);
                }
                y = warp_sum(y);
                if (lane == 0) {
                    float val = fmaf(dh, xi, y);
                    if (kFuseGate) val *= silu_device(p_row[row]);
                    if (!isfinite(val))
                        bad = true;
                    else
                        out[t * inner_size + row] = val;
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        #pragma unroll
        for (int k = 0; k < kVec4PerLane; ++k) s4[lane + k * kWarp] = st[k];
        if (bad) atomicOr(nonfinite, 1u);
    }
}

template <bool kApplyGate>
__global__ void gated_norm_prefill_reg_kernel(
    const float *scan,
    const float *__restrict__ proj,
    const float *__restrict__ weight,
    float *out,
    unsigned int *__restrict__ nonfinite,
    size_t inner_size, size_t group_size, size_t proj_dim, float eps) {
    /* group_size <= kFastThreads * 4 = 512: hold values in registers, single HBM write. */
    __shared__ float warp_sums[kFastWarps];
    const size_t g = blockIdx.x;
    const size_t t = blockIdx.y;
    const size_t col_base = g * group_size;
    const float *s = scan + t * inner_size + col_base;
    const float *gt = kApplyGate ? (proj + t * proj_dim + col_base) : nullptr;
    const float *w = weight + col_base;
    float *o = out + t * inner_size + col_base;

    float vals[4];
    float local = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const size_t i = static_cast<size_t>(threadIdx.x) + static_cast<size_t>(r) * kFastThreads;
        if (i < group_size) {
            const float v = kApplyGate ? (s[i] * silu_device(gt[i])) : s[i];
            vals[r] = v;
            local = fmaf(v, v, local);
        } else {
            vals[r] = 0.0f;
        }
    }
    local = warp_sum(local);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = local;
    __syncthreads();

    if (warp == 0) {
        float total_sq = (lane < kFastWarps) ? warp_sums[lane] : 0.0f;
        total_sq = warp_sum(total_sq);
        if (lane == 0) {
            warp_sums[0] = __frsqrt_rn(total_sq / static_cast<float>(group_size) + eps);
        }
    }
    __syncthreads();

    const float scale = warp_sums[0];
    bool bad = false;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const size_t i = static_cast<size_t>(threadIdx.x) + static_cast<size_t>(r) * kFastThreads;
        if (i < group_size) {
            const float val = (vals[r] * scale) * w[i];
            if (!isfinite(val))
                bad = true;
            else
                o[i] = val;
        }
    }
    if (bad) atomicOr(nonfinite, 1u);
}

template <bool kApplyGate>
__global__ void gated_norm_prefill_kernel(
    const float *scan,
    const float *__restrict__ proj,
    const float *__restrict__ weight,
    float *out,
    unsigned int *__restrict__ nonfinite,
    size_t inner_size, size_t group_size, size_t proj_dim, float eps) {
    __shared__ float warp_sums[kFastWarps];
    const size_t g = blockIdx.x;
    const size_t t = blockIdx.y;
    const size_t col_base = g * group_size;
    const float *s = scan + t * inner_size + col_base;
    const float *gt = kApplyGate ? (proj + t * proj_dim + col_base) : nullptr;
    const float *w = weight + col_base;
    float *o = out + t * inner_size + col_base;

    float local = 0.0f;
    for (size_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float v = kApplyGate ? (s[i] * silu_device(gt[i])) : s[i];
        o[i] = v;
        local = fmaf(v, v, local);
    }
    local = warp_sum(local);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = local;
    __syncthreads();

    if (warp == 0) {
        float total_sq = (lane < kFastWarps) ? warp_sums[lane] : 0.0f;
        total_sq = warp_sum(total_sq);
        if (lane == 0) {
            warp_sums[0] = __frsqrt_rn(total_sq / static_cast<float>(group_size) + eps);
        }
    }
    __syncthreads();

    const float scale = warp_sums[0];
    bool bad = false;
    for (size_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float val = (o[i] * scale) * w[i];
        if (!isfinite(val))
            bad = true;
        else
            o[i] = val;
    }
    if (bad) atomicOr(nonfinite, 1u);
}

}  // namespace

extern "C" int inference_cuda_mamba_conv1d_prefill_launch(
    float *conv_state, size_t conv_state_bytes,
    const float *proj, size_t proj_bytes,
    const float *weight, size_t weight_bytes,
    const float *bias, size_t bias_bytes,
    float *conv_out, size_t conv_out_bytes,
    unsigned int *nonfinite,
    size_t n_rows, size_t conv_dim, size_t conv_kernel,
    size_t inner_size, size_t proj_dim,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (n_rows == 0 || conv_dim == 0 || conv_kernel == 0 || proj_dim == 0 ||
            inner_size > proj_dim || conv_dim > proj_dim - inner_size)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (conv_dim > SIZE_MAX / sizeof(float) ||
            conv_kernel > (SIZE_MAX / sizeof(float)) / conv_dim ||
            n_rows > (SIZE_MAX / sizeof(float)) / conv_dim ||
            n_rows > (SIZE_MAX / sizeof(float)) / proj_dim)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t state_bytes = conv_dim * conv_kernel * sizeof(float);
        const size_t vec_bytes = conv_dim * sizeof(float);
        const size_t p_bytes = n_rows * proj_dim * sizeof(float);
        const size_t o_bytes = n_rows * conv_dim * sizeof(float);
        if (!step_usable(conv_state, conv_state_bytes, state_bytes) ||
            !step_usable(proj, proj_bytes, p_bytes) ||
            !step_usable(weight, weight_bytes, state_bytes) ||
            !step_usable(bias, bias_bytes, vec_bytes) ||
            !step_usable(conv_out, conv_out_bytes, o_bytes) ||
            !nf_usable(nonfinite))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!ptr_apart(conv_state, state_bytes, proj, p_bytes) ||
            !ptr_apart(conv_state, state_bytes, weight, state_bytes) ||
            !ptr_apart(conv_state, state_bytes, bias, vec_bytes) ||
            !ptr_apart(conv_state, state_bytes, conv_out, o_bytes) ||
            !ptr_apart(conv_out, o_bytes, proj, p_bytes) ||
            !ptr_apart(conv_out, o_bytes, weight, state_bytes) ||
            !ptr_apart(conv_out, o_bytes, bias, vec_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), conv_state, state_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), conv_out, o_bytes))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (conv_kernel == 4) {
            const size_t ty_blocks = (n_rows + kConvTileT - 1) / kConvTileT;
            if (n_rows > 1 && ty_blocks <= 65535) {
                const unsigned gx = grid_for(conv_dim);
                const dim3 grid(gx, static_cast<unsigned>(ty_blocks));
                const int write_inline = (ty_blocks == 1) ? 1 : 0;
                conv1d_prefill_k4_tiled_kernel<<<grid, kStepThreads, 0, s>>>(
                    conv_state, proj, weight, bias, conv_out, nonfinite,
                    n_rows, conv_dim, inner_size, proj_dim, write_inline);
                if (!write_inline) {
                    const cudaError_t first_err = cudaGetLastError();
                    if (first_err != cudaSuccess) {
                        failure.record(first_err, INFERENCE_CUDA_STAGE_LAUNCH);
                        report_stage(out_stage, failure.stage);
                        return static_cast<int>(failure.err);
                    }
                    conv1d_prefill_k4_commit_state_kernel<<<gx, kStepThreads, 0, s>>>(
                        conv_state, proj, n_rows, conv_dim, inner_size, proj_dim);
                }
            } else {
                conv1d_prefill_k4_kernel<<<grid_for(conv_dim), kStepThreads, 0, s>>>(
                    conv_state, proj, weight, bias, conv_out, nonfinite,
                    n_rows, conv_dim, inner_size, proj_dim);
            }
        } else {
            conv1d_prefill_kernel<<<grid_for(conv_dim), kStepThreads, 0, s>>>(
                conv_state, proj, weight, bias, conv_out, nonfinite,
                n_rows, conv_dim, conv_kernel, inner_size, proj_dim);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

extern "C" int inference_cuda_mamba_ssm_prefill_launch(
    float *ssm_state, size_t ssm_state_bytes,
    const float *conv_out, size_t conv_out_bytes,
    const float *proj, size_t proj_bytes,
    const float *dt_bias, size_t dt_bias_bytes,
    const float *a_log, size_t a_log_bytes,
    const float *d, size_t d_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t n_rows, size_t num_heads, size_t head_dim,
    size_t state_size, size_t n_groups,
    size_t conv_dim, size_t proj_dim,
    float time_step_min, int fuse_gate,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (n_rows == 0 || num_heads == 0 || head_dim == 0 || n_groups == 0 ||
            (state_size != 128 && state_size != 256) ||
            num_heads % n_groups != 0 ||
            !std::isfinite(time_step_min) || time_step_min < 0.0f)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (num_heads > SIZE_MAX / head_dim || n_groups > SIZE_MAX / state_size)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t inner_size = num_heads * head_dim;
        const size_t grouped = n_groups * state_size;
        if (grouped > SIZE_MAX / 2 || inner_size > SIZE_MAX - 2 * grouped)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t min_conv_dim = inner_size + 2 * grouped;
        if (conv_dim < min_conv_dim || inner_size % 4 != 0 || conv_dim % 4 != 0)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (inner_size > proj_dim || conv_dim > proj_dim - inner_size ||
            num_heads > proj_dim - inner_size - conv_dim)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (inner_size > (SIZE_MAX / sizeof(float)) / state_size ||
            n_rows > (SIZE_MAX / sizeof(float)) / inner_size ||
            n_rows > (SIZE_MAX / sizeof(float)) / conv_dim ||
            n_rows > (SIZE_MAX / sizeof(float)) / proj_dim)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t state_bytes = inner_size * state_size * sizeof(float);
        const size_t c_bytes = n_rows * conv_dim * sizeof(float);
        const size_t p_bytes = n_rows * proj_dim * sizeof(float);
        const size_t o_bytes = n_rows * inner_size * sizeof(float);
        const size_t head_bytes = num_heads * sizeof(float);
        if (!step_usable(ssm_state, ssm_state_bytes, state_bytes) ||
            !step_usable(conv_out, conv_out_bytes, c_bytes) ||
            !step_usable(proj, proj_bytes, p_bytes) ||
            !step_usable(dt_bias, dt_bias_bytes, head_bytes) ||
            !step_usable(a_log, a_log_bytes, head_bytes) ||
            !step_usable(d, d_bytes, head_bytes) ||
            !step_usable(out, out_bytes, o_bytes) ||
            !nf_usable(nonfinite) ||
            !is_aligned_16(ssm_state) || !is_aligned_16(conv_out))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!ptr_apart(ssm_state, state_bytes, out, o_bytes) ||
            !ptr_apart(ssm_state, state_bytes, conv_out, c_bytes) ||
            !ptr_apart(ssm_state, state_bytes, proj, p_bytes) ||
            !ptr_apart(ssm_state, state_bytes, dt_bias, head_bytes) ||
            !ptr_apart(ssm_state, state_bytes, a_log, head_bytes) ||
            !ptr_apart(ssm_state, state_bytes, d, head_bytes) ||
            !ptr_apart(out, o_bytes, conv_out, c_bytes) ||
            !ptr_apart(out, o_bytes, proj, p_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), ssm_state, state_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), out, o_bytes))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const bool fg = (fuse_gate != 0);
        const size_t heads_per_group = num_heads / n_groups;
        const size_t grp_grid = n_groups * head_dim;
        const bool use_grp_shared = (heads_per_group >= 2 && heads_per_group <= kGrpWarps &&
                                     grp_grid >= 64 && grp_grid <= 65535);
        if (use_grp_shared) {
            const unsigned ggrid = static_cast<unsigned>(grp_grid);
            if (state_size == 128 && fg) {
                ssm_prefill_grp_shared_kernel<1, true><<<ggrid, kGrpThreads, 0, s>>>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out, nonfinite,
                    n_rows, num_heads, head_dim, n_groups,
                    inner_size, conv_dim, proj_dim, time_step_min);
            } else if (state_size == 128) {
                ssm_prefill_grp_shared_kernel<1, false><<<ggrid, kGrpThreads, 0, s>>>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out, nonfinite,
                    n_rows, num_heads, head_dim, n_groups,
                    inner_size, conv_dim, proj_dim, time_step_min);
            } else if (fg) {
                ssm_prefill_grp_shared_kernel<2, true><<<ggrid, kGrpThreads, 0, s>>>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out, nonfinite,
                    n_rows, num_heads, head_dim, n_groups,
                    inner_size, conv_dim, proj_dim, time_step_min);
            } else {
                ssm_prefill_grp_shared_kernel<2, false><<<ggrid, kGrpThreads, 0, s>>>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out, nonfinite,
                    n_rows, num_heads, head_dim, n_groups,
                    inner_size, conv_dim, proj_dim, time_step_min);
            }
        } else {
            const unsigned grid = ssm_fast_grid(inner_size);
            if (state_size == 128 && fg) {
                ssm_prefill_reg_kernel<1, true><<<grid, kFastThreads, 0, s>>>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out, nonfinite,
                    n_rows, num_heads, head_dim, n_groups,
                    inner_size, conv_dim, proj_dim, time_step_min);
            } else if (state_size == 128) {
                ssm_prefill_reg_kernel<1, false><<<grid, kFastThreads, 0, s>>>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out, nonfinite,
                    n_rows, num_heads, head_dim, n_groups,
                    inner_size, conv_dim, proj_dim, time_step_min);
            } else if (fg) {
                ssm_prefill_reg_kernel<2, true><<<grid, kFastThreads, 0, s>>>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out, nonfinite,
                    n_rows, num_heads, head_dim, n_groups,
                    inner_size, conv_dim, proj_dim, time_step_min);
            } else {
                ssm_prefill_reg_kernel<2, false><<<grid, kFastThreads, 0, s>>>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out, nonfinite,
                    n_rows, num_heads, head_dim, n_groups,
                    inner_size, conv_dim, proj_dim, time_step_min);
            }
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

extern "C" int inference_cuda_mamba_gated_norm_prefill_launch(
    const float *scan, size_t scan_bytes,
    const float *proj, size_t proj_bytes,
    const float *weight, size_t weight_bytes,
    float *out, size_t out_bytes,
    unsigned int *nonfinite,
    size_t n_rows, size_t inner_size, size_t group_size, size_t proj_dim,
    float eps, int apply_gate,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (n_rows == 0 || inner_size == 0 || group_size == 0 ||
            inner_size % group_size != 0 ||
            (inner_size / group_size) > 65535 || n_rows > 65535 ||
            !std::isfinite(eps) || eps <= 0.0f)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const bool ag = (apply_gate != 0);
        if (ag && proj_dim < inner_size)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (inner_size > SIZE_MAX / sizeof(float) ||
            n_rows > (SIZE_MAX / sizeof(float)) / inner_size ||
            (ag && n_rows > (SIZE_MAX / sizeof(float)) / proj_dim))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t io_bytes = n_rows * inner_size * sizeof(float);
        const size_t w_bytes = inner_size * sizeof(float);
        const size_t p_bytes = ag ? (n_rows * proj_dim * sizeof(float)) : 0;
        if (!step_usable(scan, scan_bytes, io_bytes) ||
            !step_usable(weight, weight_bytes, w_bytes) ||
            !step_usable(out, out_bytes, io_bytes) ||
            !nf_usable(nonfinite) ||
            (ag && !step_usable(proj, proj_bytes, p_bytes)))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!ptr_apart(nonfinite, sizeof(unsigned int), out, io_bytes) ||
            !ptr_apart(out, io_bytes, weight, w_bytes) ||
            (out != scan && !ptr_apart(out, io_bytes, scan, io_bytes)) ||
            (ag && !ptr_apart(out, io_bytes, proj, p_bytes)))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const dim3 grid(static_cast<unsigned>(inner_size / group_size),
                        static_cast<unsigned>(n_rows));
        if (group_size <= static_cast<size_t>(kFastThreads) * 4u) {
            if (ag) {
                gated_norm_prefill_reg_kernel<true><<<grid, kFastThreads, 0, s>>>(
                    scan, proj, weight, out, nonfinite,
                    inner_size, group_size, proj_dim, eps);
            } else {
                gated_norm_prefill_reg_kernel<false><<<grid, kFastThreads, 0, s>>>(
                    scan, nullptr, weight, out, nonfinite,
                    inner_size, group_size, proj_dim, eps);
            }
        } else if (ag) {
            gated_norm_prefill_kernel<true><<<grid, kFastThreads, 0, s>>>(
                scan, proj, weight, out, nonfinite,
                inner_size, group_size, proj_dim, eps);
        } else {
            gated_norm_prefill_kernel<false><<<grid, kFastThreads, 0, s>>>(
                scan, nullptr, weight, out, nonfinite,
                inner_size, group_size, proj_dim, eps);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}

/* ---------- Chunked TF32 Tensor Core Mamba-2 SSD prefill (sm_80+, Q=64) ---------- */

namespace {

constexpr int kSsdQ = 64;
constexpr int kSsdP = 64;
constexpr int kSsdLd = 65;    /* +1 stride padding for ssd_chunk_states_kernel (2 CTAs/SM) */
constexpr int kSsdOutLd = 64; /* unpadded so 2 * (49,920 + 1,024) = 101,888 B <= 102,400 B (2 CTAs/SM) */
constexpr int kSsdMaxChunks = 8;
constexpr int kSsdThreads = 256;
constexpr size_t kSsdOutSmemBytes = (3 * kSsdQ * kSsdOutLd + 3 * kSsdQ) * sizeof(float);

/* Computes expf(g_hi - g_lo) for non-positive monotonic prefix sums without
 * turning (-inf) - (-inf) into NaN (real NaNs still propagate). */
__device__ __forceinline__ float ssd_exp_diff(float g_hi, float g_lo) {
    if (isinf(g_hi) && isinf(g_lo) && g_hi < 0.0f && g_lo < 0.0f) return 0.0f;
    return expf(g_hi - g_lo);
}

__device__ __forceinline__ uint32_t ssd_f32_to_tf32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    (void)x;
    return 0u;
#endif
}

__device__ __forceinline__ void ssd_mma_m16n8k8_tf32_acc(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

/* Kernel 1: per-chunk monotonic log-decay prefix sum + S_chunk = X_tilde^T @ B_tilde
 * Grid: (n_chunks_batch, num_heads), Block: 256 threads (8 warps: 4 M x 2 N).
 * Static SMEM: 34,048 B (+1,024 B/CTA overhead => 2 CTAs/SM on sm_86/sm_89). */
template <int kVec4PerLane>
__global__ void ssd_chunk_states_kernel(
    const float *__restrict__ conv_out,
    const float *__restrict__ proj,
    const float *__restrict__ dt_bias,
    const float *__restrict__ a_log,
    float *__restrict__ s_chunk,
    float *__restrict__ g_all,
    size_t row_base, size_t n_rows,
    size_t num_heads, size_t n_groups,
    size_t inner_size, size_t conv_dim, size_t proj_dim,
    float time_step_min) {
    constexpr int kStateSize = kVec4PerLane * 128;
    __shared__ float x_sh[kSsdQ * kSsdLd];
    __shared__ float b_sh[kSsdQ * kSsdLd];
    __shared__ float dt_sh[kSsdQ];
    __shared__ float g_sh[kSsdQ];
    __shared__ float exp_end_sh[kSsdQ];

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int warp_m = warp >> 1;  /* 0..3 => p0 = warp_m * 16 */
    const int warp_n = warp & 1;   /* 0..1 => n0 = warp_n * 32 */
    const int p0 = warp_m * 16;
    const int n0 = warp_n * 32;

    const size_t c = static_cast<size_t>(blockIdx.x);
    const size_t h = static_cast<size_t>(blockIdx.y);
    const size_t t_base = row_base + c * kSsdQ;
    const size_t q_len = (t_base + kSsdQ <= n_rows) ? kSsdQ : (n_rows - t_base);
    const size_t heads_per_group = num_heads / n_groups;
    const size_t group = h / heads_per_group;
    const size_t b_col = inner_size + group * kStateSize;
    const size_t dt_col = inner_size + conv_dim + h;

    /* Step 1: compute dt and per-step log-decay d_i <= 0 (0 for padded rows). */
    if (tx < kSsdQ) {
        if (static_cast<size_t>(tx) < q_len) {
            const float dt_b = dt_bias[h];
            const float a_neg = -expf(a_log[h]);
            const float raw = proj[(t_base + static_cast<size_t>(tx)) * proj_dim + dt_col] + dt_b;
            const float sp = raw > 20.0f ? raw : logf(1.0f + expf(raw));
            const float step = fmaxf(sp, time_step_min);
            dt_sh[tx] = step;
            exp_end_sh[tx] = step * a_neg;
        } else {
            dt_sh[tx] = 0.0f;
            exp_end_sh[tx] = 0.0f;
        }
    }
    __syncthreads();

    /* Step 2: deterministic 1-warp inclusive prefix sum over non-positive decays. */
    if (tx < 32) {
        float v0 = exp_end_sh[tx];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float n = __shfl_up_sync(0xffffffffu, v0, off);
            if (tx >= off) v0 += n;
        }
        g_sh[tx] = v0;
        const float carry = __shfl_sync(0xffffffffu, v0, 31);
        float v1 = exp_end_sh[tx + 32];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float n = __shfl_up_sync(0xffffffffu, v1, off);
            if (tx >= off) v1 += n;
        }
        g_sh[tx + 32] = carry + v1;
    }
    __syncthreads();

    if (tx < kSsdQ) {
        const float g_i = g_sh[tx];
        const float g_end = g_sh[kSsdQ - 1];
        g_all[(c * num_heads + h) * kSsdQ + static_cast<size_t>(tx)] = g_i;
        exp_end_sh[tx] = (static_cast<size_t>(tx) < q_len)
                             ? ((static_cast<size_t>(tx) == q_len - 1) ? 1.0f : ssd_exp_diff(g_end, g_i))
                             : 0.0f;
    }
    __syncthreads();

    /* Step 3: load X_tilde[t, p] = dt[t] * X[t, p] into x_sh via coalesced float4. */
    const size_t x_col = h * kSsdP;
    for (int i = tx; i < (kSsdQ * kSsdP) / 4; i += kSsdThreads) {
        const int ti = i >> 4;
        const int pi = (i & 15) << 2;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (static_cast<size_t>(ti) < q_len) {
            const float s = dt_sh[ti];
            const float4 raw = *reinterpret_cast<const float4 *>(
                conv_out + (t_base + static_cast<size_t>(ti)) * conv_dim + x_col + pi);
            v.x = raw.x * s;
            v.y = raw.y * s;
            v.z = raw.z * s;
            v.w = raw.w * s;
        }
        const int dst = ti * kSsdLd + pi;
        x_sh[dst + 0] = v.x;
        x_sh[dst + 1] = v.y;
        x_sh[dst + 2] = v.z;
        x_sh[dst + 3] = v.w;
    }

    /* Step 4: loop N in halves of 64; compute S_chunk[c, h, p, n] = X_tilde^T @ B_tilde. */
    float *s_out = s_chunk + (c * num_heads + h) * (kSsdP * kStateSize);
    for (int n_base = 0; n_base < kStateSize; n_base += 64) {
        for (int i = tx; i < (kSsdQ * 64) / 4; i += kSsdThreads) {
            const int ti = i >> 4;
            const int ni = (i & 15) << 2;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (static_cast<size_t>(ti) < q_len) {
                const float e = exp_end_sh[ti];
                const float4 raw = *reinterpret_cast<const float4 *>(
                    conv_out + (t_base + static_cast<size_t>(ti)) * conv_dim + b_col + n_base + ni);
                v.x = raw.x * e;
                v.y = raw.y * e;
                v.z = raw.z * e;
                v.w = raw.w * e;
            }
            const int dst = ti * kSsdLd + ni;
            b_sh[dst + 0] = v.x;
            b_sh[dst + 1] = v.y;
            b_sh[dst + 2] = v.z;
            b_sh[dst + 3] = v.w;
        }
        __syncthreads();

        float acc[4][4] = {};
        #pragma unroll
        for (int k0 = 0; k0 < kSsdQ; k0 += 8) {
            const int rk0 = k0 + tid;
            const int rk1 = rk0 + 4;
            const int pa0 = p0 + group_id;
            const int pa1 = pa0 + 8;
            const uint32_t a0 = ssd_f32_to_tf32(x_sh[rk0 * kSsdLd + pa0]);
            const uint32_t a1 = ssd_f32_to_tf32(x_sh[rk0 * kSsdLd + pa1]);
            const uint32_t a2 = ssd_f32_to_tf32(x_sh[rk1 * kSsdLd + pa0]);
            const uint32_t a3 = ssd_f32_to_tf32(x_sh[rk1 * kSsdLd + pa1]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nc = n0 + nt * 8 + group_id;
                const uint32_t b0 = ssd_f32_to_tf32(b_sh[rk0 * kSsdLd + nc]);
                const uint32_t b1 = ssd_f32_to_tf32(b_sh[rk1 * kSsdLd + nc]);
                ssd_mma_m16n8k8_tf32_acc(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0, a1, a2, a3, b0, b1);
            }
        }

        const int r0 = p0 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = n_base + n0 + nt * 8 + 2 * tid;
            *reinterpret_cast<float2 *>(s_out + r0 * kStateSize + c0) =
                make_float2(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<float2 *>(s_out + r1 * kStateSize + c0) =
                make_float2(acc[nt][2], acc[nt][3]);
        }
        __syncthreads();
    }
}

/* Kernel 2: inter-chunk recurrent scan in-place over <= kSsdMaxChunks chunks.
 * 1 warp per (h, p) row, 4 warps/CTA; converts S_chunk[c] -> S_in[c] and updates ssm_state. */
template <int kVec4PerLane>
__global__ void ssd_inter_chunk_scan_kernel(
    float *__restrict__ ssm_state,
    float *__restrict__ s_chunk,
    const float *__restrict__ g_all,
    size_t n_chunks_batch, size_t num_heads) {
    constexpr size_t kStateSize = static_cast<size_t>(kVec4PerLane) * kWarp * 4u;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const size_t total_rows = num_heads * kSsdP;
    const size_t row = static_cast<size_t>(blockIdx.x) * kFastWarps + warp;
    if (row >= total_rows) return;

    const size_t h = row / kSsdP;
    const size_t p = row % kSsdP;
    const size_t chunk_stride = num_heads * kSsdP * kStateSize;

    float4 *s_final = reinterpret_cast<float4 *>(ssm_state + row * kStateSize);
    float4 prev[kVec4PerLane];
    #pragma unroll
    for (int k = 0; k < kVec4PerLane; ++k) prev[k] = s_final[lane + k * kWarp];

    for (size_t c = 0; c < n_chunks_batch; ++c) {
        float decay = 0.0f;
        if (lane == 0) decay = expf(g_all[(c * num_heads + h) * kSsdQ + (kSsdQ - 1)]);
        decay = __shfl_sync(0xffffffffu, decay, 0);

        float4 *sc4 = reinterpret_cast<float4 *>(
            s_chunk + c * chunk_stride + (h * kSsdP + p) * kStateSize);
        #pragma unroll
        for (int k = 0; k < kVec4PerLane; ++k) {
            const size_t idx = lane + k * kWarp;
            const float4 cur = sc4[idx];
            sc4[idx] = prev[k];
            prev[k].x = fmaf(prev[k].x, decay, cur.x);
            prev[k].y = fmaf(prev[k].y, decay, cur.y);
            prev[k].z = fmaf(prev[k].z, decay, cur.z);
            prev[k].w = fmaf(prev[k].w, decay, cur.w);
        }
    }

    #pragma unroll
    for (int k = 0; k < kVec4PerLane; ++k) s_final[lane + k * kWarp] = prev[k];
}

/* Kernel 3: fused intra-chunk CB @ X_tilde + inter-chunk (exp(g)*C) @ S_in^T + skip/gate epilogue.
 * Grid: (n_chunks_batch, num_heads), Block: 256 threads (8 warps: 4 M x 2 N).
 * Dynamic SMEM: 49,920 B (+1,024 B/CTA overhead => 2 CTAs/SM on sm_86/sm_89). */
template <int kVec4PerLane, bool kFuseGate>
__global__ void ssd_chunk_output_kernel(
    const float *__restrict__ conv_out,
    const float *__restrict__ proj,
    const float *__restrict__ dt_bias,
    const float *__restrict__ d,
    const float *__restrict__ s_in,
    const float *__restrict__ g_all,
    float *__restrict__ out,
    unsigned int *__restrict__ nonfinite,
    size_t row_base, size_t n_rows,
    size_t num_heads, size_t n_groups,
    size_t inner_size, size_t conv_dim, size_t proj_dim,
    float time_step_min) {
    constexpr int kStateSize = kVec4PerLane * 128;
    extern __shared__ float smem[];
    float *buf0 = smem;
    float *buf1 = buf0 + kSsdQ * kSsdOutLd;
    float *buf2 = buf1 + kSsdQ * kSsdOutLd;
    float *g_sh = buf2 + kSsdQ * kSsdOutLd;
    float *dt_sh = g_sh + kSsdQ;
    float *exp_g_sh = dt_sh + kSsdQ;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int p0 = warp_m * 16;
    const int n0 = warp_n * 32;

    const size_t c = static_cast<size_t>(blockIdx.x);
    const size_t h = static_cast<size_t>(blockIdx.y);
    const size_t t_base = row_base + c * kSsdQ;
    const size_t q_len = (t_base + kSsdQ <= n_rows) ? kSsdQ : (n_rows - t_base);
    const size_t heads_per_group = num_heads / n_groups;
    const size_t group = h / heads_per_group;
    const size_t b_col = inner_size + group * kStateSize;
    const size_t c_col = inner_size + n_groups * kStateSize + group * kStateSize;
    const size_t dt_col = inner_size + conv_dim + h;

    if (tx < kSsdQ) {
        const float gi = g_all[(c * num_heads + h) * kSsdQ + static_cast<size_t>(tx)];
        g_sh[tx] = gi;
        if (static_cast<size_t>(tx) < q_len) {
            const float raw = proj[(t_base + static_cast<size_t>(tx)) * proj_dim + dt_col] + dt_bias[h];
            const float sp = raw > 20.0f ? raw : logf(1.0f + expf(raw));
            dt_sh[tx] = fmaxf(sp, time_step_min);
            exp_g_sh[tx] = expf(gi);
        } else {
            dt_sh[tx] = 0.0f;
            exp_g_sh[tx] = 0.0f;
        }
    }
    __syncthreads();

    /* Stage A: CB[i, j] = (C[i] . B[j]) * exp(g[i] - g[j]) for i >= j, accumulated in registers. */
    float cb_acc[4][4] = {};
    for (int n_base = 0; n_base < kStateSize; n_base += 64) {
        for (int i = tx; i < (kSsdQ * 64) / 4; i += kSsdThreads) {
            const int ti = i >> 4;
            const int ni = (i & 15) << 2;
            float4 cv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (static_cast<size_t>(ti) < q_len) {
                const float *row_p = conv_out + (t_base + static_cast<size_t>(ti)) * conv_dim;
                cv = *reinterpret_cast<const float4 *>(row_p + c_col + n_base + ni);
                bv = *reinterpret_cast<const float4 *>(row_p + b_col + n_base + ni);
            }
            const int dst = ti * kSsdOutLd + ni;
            buf0[dst + 0] = cv.x;
            buf0[dst + 1] = cv.y;
            buf0[dst + 2] = cv.z;
            buf0[dst + 3] = cv.w;
            buf1[dst + 0] = bv.x;
            buf1[dst + 1] = bv.y;
            buf1[dst + 2] = bv.z;
            buf1[dst + 3] = bv.w;
        }
        __syncthreads();

        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 8) {
            const int ck0 = k0 + tid;
            const int ck1 = ck0 + 4;
            const int r0 = p0 + group_id;
            const int r1 = r0 + 8;
            const uint32_t a0 = ssd_f32_to_tf32(buf0[r0 * kSsdOutLd + ck0]);
            const uint32_t a1 = ssd_f32_to_tf32(buf0[r1 * kSsdOutLd + ck0]);
            const uint32_t a2 = ssd_f32_to_tf32(buf0[r0 * kSsdOutLd + ck1]);
            const uint32_t a3 = ssd_f32_to_tf32(buf0[r1 * kSsdOutLd + ck1]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int j = n0 + nt * 8 + group_id;
                const uint32_t b0 = ssd_f32_to_tf32(buf1[j * kSsdOutLd + ck0]);
                const uint32_t b1 = ssd_f32_to_tf32(buf1[j * kSsdOutLd + ck1]);
                ssd_mma_m16n8k8_tf32_acc(
                    cb_acc[nt][0], cb_acc[nt][1], cb_acc[nt][2], cb_acc[nt][3],
                    a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int r0 = p0 + group_id;
    const int r1 = r0 + 8;
    const float gr0 = g_sh[r0];
    const float gr1 = g_sh[r1];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int j0 = n0 + nt * 8 + 2 * tid;
        const int j1 = j0 + 1;
        const float gj0 = g_sh[j0];
        const float gj1 = g_sh[j1];
        const float w00 = (static_cast<size_t>(r0) < q_len && r0 >= j0)
                              ? (r0 == j0 ? 1.0f : ssd_exp_diff(gr0, gj0)) : 0.0f;
        const float w01 = (static_cast<size_t>(r0) < q_len && r0 >= j1)
                              ? (r0 == j1 ? 1.0f : ssd_exp_diff(gr0, gj1)) : 0.0f;
        const float w10 = (static_cast<size_t>(r1) < q_len && r1 >= j0)
                              ? (r1 == j0 ? 1.0f : ssd_exp_diff(gr1, gj0)) : 0.0f;
        const float w11 = (static_cast<size_t>(r1) < q_len && r1 >= j1)
                              ? (r1 == j1 ? 1.0f : ssd_exp_diff(gr1, gj1)) : 0.0f;
        buf2[r0 * kSsdOutLd + j0] = cb_acc[nt][0] * w00;
        buf2[r0 * kSsdOutLd + j1] = cb_acc[nt][1] * w01;
        buf2[r1 * kSsdOutLd + j0] = cb_acc[nt][2] * w10;
        buf2[r1 * kSsdOutLd + j1] = cb_acc[nt][3] * w11;
    }

    /* Stage B: load X_tilde into buf0 and accumulate Y_diag = CB @ X_tilde into y_acc. */
    const size_t x_col = h * kSsdP;
    for (int i = tx; i < (kSsdQ * kSsdP) / 4; i += kSsdThreads) {
        const int ti = i >> 4;
        const int pi = (i & 15) << 2;
        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (static_cast<size_t>(ti) < q_len) {
            const float s = dt_sh[ti];
            const float4 raw = *reinterpret_cast<const float4 *>(
                conv_out + (t_base + static_cast<size_t>(ti)) * conv_dim + x_col + pi);
            xv.x = raw.x * s;
            xv.y = raw.y * s;
            xv.z = raw.z * s;
            xv.w = raw.w * s;
        }
        const int dst = ti * kSsdOutLd + pi;
        buf0[dst + 0] = xv.x;
        buf0[dst + 1] = xv.y;
        buf0[dst + 2] = xv.z;
        buf0[dst + 3] = xv.w;
    }
    __syncthreads();

    float y_acc[4][4] = {};
    #pragma unroll
    for (int k0 = 0; k0 < kSsdQ; k0 += 8) {
        const int ck0 = k0 + tid;
        const int ck1 = ck0 + 4;
        const uint32_t a0 = ssd_f32_to_tf32(buf2[r0 * kSsdOutLd + ck0]);
        const uint32_t a1 = ssd_f32_to_tf32(buf2[r1 * kSsdOutLd + ck0]);
        const uint32_t a2 = ssd_f32_to_tf32(buf2[r0 * kSsdOutLd + ck1]);
        const uint32_t a3 = ssd_f32_to_tf32(buf2[r1 * kSsdOutLd + ck1]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int pc = n0 + nt * 8 + group_id;
            const uint32_t b0 = ssd_f32_to_tf32(buf0[ck0 * kSsdOutLd + pc]);
            const uint32_t b1 = ssd_f32_to_tf32(buf0[ck1 * kSsdOutLd + pc]);
            ssd_mma_m16n8k8_tf32_acc(
                y_acc[nt][0], y_acc[nt][1], y_acc[nt][2], y_acc[nt][3],
                a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();

    /* Stage C: accumulate Y_off = (exp(g) * C) @ S_in^T directly into y_acc. */
    const float *s_base = s_in + (c * num_heads + h) * (kSsdP * kStateSize);
    for (int n_base = 0; n_base < kStateSize; n_base += 64) {
        for (int i = tx; i < (kSsdQ * 64) / 4; i += kSsdThreads) {
            const int ri = i >> 4;
            const int ni = (i & 15) << 2;
            float4 cv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (static_cast<size_t>(ri) < q_len) {
                const float eg = exp_g_sh[ri];
                const float4 raw = *reinterpret_cast<const float4 *>(
                    conv_out + (t_base + static_cast<size_t>(ri)) * conv_dim + c_col + n_base + ni);
                cv.x = raw.x * eg;
                cv.y = raw.y * eg;
                cv.z = raw.z * eg;
                cv.w = raw.w * eg;
            }
            const float4 sv = *reinterpret_cast<const float4 *>(
                s_base + ri * kStateSize + n_base + ni);
            const int dst = ri * kSsdOutLd + ni;
            buf0[dst + 0] = cv.x;
            buf0[dst + 1] = cv.y;
            buf0[dst + 2] = cv.z;
            buf0[dst + 3] = cv.w;
            buf1[dst + 0] = sv.x;
            buf1[dst + 1] = sv.y;
            buf1[dst + 2] = sv.z;
            buf1[dst + 3] = sv.w;
        }
        __syncthreads();

        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 8) {
            const int ck0 = k0 + tid;
            const int ck1 = ck0 + 4;
            const uint32_t a0 = ssd_f32_to_tf32(buf0[r0 * kSsdOutLd + ck0]);
            const uint32_t a1 = ssd_f32_to_tf32(buf0[r1 * kSsdOutLd + ck0]);
            const uint32_t a2 = ssd_f32_to_tf32(buf0[r0 * kSsdOutLd + ck1]);
            const uint32_t a3 = ssd_f32_to_tf32(buf0[r1 * kSsdOutLd + ck1]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int pc = n0 + nt * 8 + group_id;
                const uint32_t b0 = ssd_f32_to_tf32(buf1[pc * kSsdOutLd + ck0]);
                const uint32_t b1 = ssd_f32_to_tf32(buf1[pc * kSsdOutLd + ck1]);
                ssd_mma_m16n8k8_tf32_acc(
                    y_acc[nt][0], y_acc[nt][1], y_acc[nt][2], y_acc[nt][3],
                    a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    /* Stage D: fused skip (D[h] * x) and optional SiLU(gate) epilogue from registers. */
    const float dh = d[h];
    bool bad = false;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int pc0 = n0 + nt * 8 + 2 * tid;
        const int pc1 = pc0 + 1;
        if (static_cast<size_t>(r0) < q_len) {
            const size_t t = t_base + static_cast<size_t>(r0);
            const float *cr = conv_out + t * conv_dim + x_col;
            const float *pr = kFuseGate ? (proj + t * proj_dim + x_col) : nullptr;
            float *orow = out + t * inner_size + x_col;
            float v0 = fmaf(dh, cr[pc0], y_acc[nt][0]);
            float v1 = fmaf(dh, cr[pc1], y_acc[nt][1]);
            if (kFuseGate) {
                v0 *= silu_device(pr[pc0]);
                v1 *= silu_device(pr[pc1]);
            }
            if (!isfinite(v0)) bad = true; else orow[pc0] = v0;
            if (!isfinite(v1)) bad = true; else orow[pc1] = v1;
        }
        if (static_cast<size_t>(r1) < q_len) {
            const size_t t = t_base + static_cast<size_t>(r1);
            const float *cr = conv_out + t * conv_dim + x_col;
            const float *pr = kFuseGate ? (proj + t * proj_dim + x_col) : nullptr;
            float *orow = out + t * inner_size + x_col;
            float v0 = fmaf(dh, cr[pc0], y_acc[nt][2]);
            float v1 = fmaf(dh, cr[pc1], y_acc[nt][3]);
            if (kFuseGate) {
                v0 *= silu_device(pr[pc0]);
                v1 *= silu_device(pr[pc1]);
            }
            if (!isfinite(v0)) bad = true; else orow[pc0] = v0;
            if (!isfinite(v1)) bad = true; else orow[pc1] = v1;
        }
    }
    if (bad) atomicOr(nonfinite, 1u);
}

template <int kVec4PerLane, bool kFuseGate>
cudaError_t ensure_ssd_out_smem(int dev) {
    static std::atomic<uint64_t> configured{0};
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
    if (bit != 0ULL && (configured.load(std::memory_order_acquire) & bit) != 0ULL) {
        return cudaSuccess;
    }
    const cudaError_t err = cudaFuncSetAttribute(
        ssd_chunk_output_kernel<kVec4PerLane, kFuseGate>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSsdOutSmemBytes));
    if (err == cudaSuccess && bit != 0ULL) {
        configured.fetch_or(bit, std::memory_order_release);
    }
    return err;
}

template <int kVec4PerLane, bool kFuseGate>
void launch_ssd_batch(
    float *ssm_state,
    const float *conv_out,
    const float *proj,
    const float *dt_bias,
    const float *a_log,
    const float *d,
    float *out,
    float *s_scratch,
    float *g_scratch,
    unsigned int *nonfinite,
    size_t row_base,
    size_t n_chunks_batch,
    size_t n_rows,
    size_t num_heads,
    size_t n_groups,
    size_t inner_size,
    size_t conv_dim,
    size_t proj_dim,
    float time_step_min,
    cudaStream_t s) {
    const dim3 chunk_grid(static_cast<unsigned>(n_chunks_batch),
                          static_cast<unsigned>(num_heads));
    ssd_chunk_states_kernel<kVec4PerLane><<<chunk_grid, kSsdThreads, 0, s>>>(
        conv_out, proj, dt_bias, a_log, s_scratch, g_scratch,
        row_base, n_rows, num_heads, n_groups,
        inner_size, conv_dim, proj_dim, time_step_min);
    const unsigned scan_grid = ssm_fast_grid(num_heads * kSsdP);
    ssd_inter_chunk_scan_kernel<kVec4PerLane><<<scan_grid, kFastThreads, 0, s>>>(
        ssm_state, s_scratch, g_scratch, n_chunks_batch, num_heads);
    ssd_chunk_output_kernel<kVec4PerLane, kFuseGate>
        <<<chunk_grid, kSsdThreads, kSsdOutSmemBytes, s>>>(
            conv_out, proj, dt_bias, d, s_scratch, g_scratch, out, nonfinite,
            row_base, n_rows, num_heads, n_groups,
            inner_size, conv_dim, proj_dim, time_step_min);
}

}  // namespace

extern "C" int inference_cuda_mamba_ssd_prefill_launch(
    float *ssm_state, size_t ssm_state_bytes,
    const float *conv_out, size_t conv_out_bytes,
    const float *proj, size_t proj_bytes,
    const float *dt_bias, size_t dt_bias_bytes,
    const float *a_log, size_t a_log_bytes,
    const float *d, size_t d_bytes,
    float *out, size_t out_bytes,
    float *s_scratch, size_t s_scratch_bytes,
    float *g_scratch, size_t g_scratch_bytes,
    unsigned int *nonfinite,
    size_t n_rows, size_t num_heads, size_t head_dim,
    size_t state_size, size_t n_groups,
    size_t conv_dim, size_t proj_dim,
    float time_step_min, int fuse_gate,
    void *stream, int *out_stage) {
    Failure failure;
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (n_rows == 0 || num_heads == 0 || num_heads > 65535 ||
            head_dim != kSsdP || n_groups == 0 ||
            (state_size != 128 && state_size != 256) ||
            num_heads % n_groups != 0 ||
            !std::isfinite(time_step_min) || time_step_min < 0.0f)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (num_heads > SIZE_MAX / head_dim || n_groups > SIZE_MAX / state_size)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t inner_size = num_heads * head_dim;
        const size_t grouped = n_groups * state_size;
        if (grouped > SIZE_MAX / 2 || inner_size > SIZE_MAX - 2 * grouped)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t min_conv_dim = inner_size + 2 * grouped;
        if (conv_dim < min_conv_dim || inner_size % 4 != 0 || conv_dim % 4 != 0)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (inner_size > proj_dim || conv_dim > proj_dim - inner_size ||
            num_heads > proj_dim - inner_size - conv_dim)
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (inner_size > (SIZE_MAX / sizeof(float)) / state_size ||
            n_rows > (SIZE_MAX / sizeof(float)) / inner_size ||
            n_rows > (SIZE_MAX / sizeof(float)) / conv_dim ||
            n_rows > (SIZE_MAX / sizeof(float)) / proj_dim ||
            kSsdMaxChunks > (SIZE_MAX / sizeof(float)) / (num_heads * kSsdQ) ||
            state_size > (SIZE_MAX / sizeof(float)) / (kSsdMaxChunks * num_heads * kSsdQ))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        const size_t state_bytes = inner_size * state_size * sizeof(float);
        const size_t c_bytes = n_rows * conv_dim * sizeof(float);
        const size_t p_bytes = n_rows * proj_dim * sizeof(float);
        const size_t o_bytes = n_rows * inner_size * sizeof(float);
        const size_t head_bytes = num_heads * sizeof(float);
        const size_t s_scr_bytes = static_cast<size_t>(kSsdMaxChunks) * num_heads *
                                   static_cast<size_t>(kSsdQ) * state_size * sizeof(float);
        const size_t g_scr_bytes = static_cast<size_t>(kSsdMaxChunks) * num_heads *
                                   static_cast<size_t>(kSsdQ) * sizeof(float);
        if (!step_usable(ssm_state, ssm_state_bytes, state_bytes) ||
            !step_usable(conv_out, conv_out_bytes, c_bytes) ||
            !step_usable(proj, proj_bytes, p_bytes) ||
            !step_usable(dt_bias, dt_bias_bytes, head_bytes) ||
            !step_usable(a_log, a_log_bytes, head_bytes) ||
            !step_usable(d, d_bytes, head_bytes) ||
            !step_usable(out, out_bytes, o_bytes) ||
            !step_usable(s_scratch, s_scratch_bytes, s_scr_bytes) ||
            !step_usable(g_scratch, g_scratch_bytes, g_scr_bytes) ||
            !nf_usable(nonfinite) ||
            !is_aligned_16(ssm_state) || !is_aligned_16(conv_out) ||
            !is_aligned_16(s_scratch) || !is_aligned_16(g_scratch))
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        if (!ptr_apart(ssm_state, state_bytes, out, o_bytes) ||
            !ptr_apart(ssm_state, state_bytes, conv_out, c_bytes) ||
            !ptr_apart(ssm_state, state_bytes, proj, p_bytes) ||
            !ptr_apart(ssm_state, state_bytes, dt_bias, head_bytes) ||
            !ptr_apart(ssm_state, state_bytes, a_log, head_bytes) ||
            !ptr_apart(ssm_state, state_bytes, d, head_bytes) ||
            !ptr_apart(ssm_state, state_bytes, s_scratch, s_scr_bytes) ||
            !ptr_apart(ssm_state, state_bytes, g_scratch, g_scr_bytes) ||
            !ptr_apart(s_scratch, s_scr_bytes, g_scratch, g_scr_bytes) ||
            !ptr_apart(s_scratch, s_scr_bytes, out, o_bytes) ||
            !ptr_apart(s_scratch, s_scr_bytes, conv_out, c_bytes) ||
            !ptr_apart(s_scratch, s_scr_bytes, proj, p_bytes) ||
            !ptr_apart(s_scratch, s_scr_bytes, dt_bias, head_bytes) ||
            !ptr_apart(s_scratch, s_scr_bytes, a_log, head_bytes) ||
            !ptr_apart(s_scratch, s_scr_bytes, d, head_bytes) ||
            !ptr_apart(g_scratch, g_scr_bytes, out, o_bytes) ||
            !ptr_apart(g_scratch, g_scr_bytes, conv_out, c_bytes) ||
            !ptr_apart(g_scratch, g_scr_bytes, proj, p_bytes) ||
            !ptr_apart(g_scratch, g_scr_bytes, dt_bias, head_bytes) ||
            !ptr_apart(g_scratch, g_scr_bytes, a_log, head_bytes) ||
            !ptr_apart(g_scratch, g_scr_bytes, d, head_bytes) ||
            !ptr_apart(out, o_bytes, conv_out, c_bytes) ||
            !ptr_apart(out, o_bytes, proj, p_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), ssm_state, state_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), out, o_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), s_scratch, s_scr_bytes) ||
            !ptr_apart(nonfinite, sizeof(unsigned int), g_scratch, g_scr_bytes))
            return INFERENCE_CUDA_INVALID_ARGUMENT;

        int dev = 0;
        int major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            major < 8)
            return INFERENCE_CUDA_INVALID_ARGUMENT;

        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage))
            return static_cast<int>(sticky);

        const bool fg = (fuse_gate != 0);
        cudaError_t attr_err = cudaSuccess;
        if (state_size == 128 && fg)
            attr_err = ensure_ssd_out_smem<1, true>(dev);
        else if (state_size == 128)
            attr_err = ensure_ssd_out_smem<1, false>(dev);
        else if (fg)
            attr_err = ensure_ssd_out_smem<2, true>(dev);
        else
            attr_err = ensure_ssd_out_smem<2, false>(dev);
        if (attr_err != cudaSuccess) {
            failure.record(attr_err, INFERENCE_CUDA_STAGE_LAUNCH);
            report_stage(out_stage, failure.stage);
            return static_cast<int>(failure.err);
        }

        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const size_t total_chunks = (n_rows + kSsdQ - 1) / kSsdQ;
        for (size_t c0 = 0; c0 < total_chunks; c0 += kSsdMaxChunks) {
            const size_t rem = total_chunks - c0;
            const size_t batch = rem < kSsdMaxChunks ? rem : kSsdMaxChunks;
            const size_t row_base = c0 * kSsdQ;
            if (state_size == 128 && fg) {
                launch_ssd_batch<1, true>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out,
                    s_scratch, g_scratch, nonfinite, row_base, batch, n_rows,
                    num_heads, n_groups, inner_size, conv_dim, proj_dim,
                    time_step_min, s);
            } else if (state_size == 128) {
                launch_ssd_batch<1, false>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out,
                    s_scratch, g_scratch, nonfinite, row_base, batch, n_rows,
                    num_heads, n_groups, inner_size, conv_dim, proj_dim,
                    time_step_min, s);
            } else if (fg) {
                launch_ssd_batch<2, true>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out,
                    s_scratch, g_scratch, nonfinite, row_base, batch, n_rows,
                    num_heads, n_groups, inner_size, conv_dim, proj_dim,
                    time_step_min, s);
            } else {
                launch_ssd_batch<2, false>(
                    ssm_state, conv_out, proj, dt_bias, a_log, d, out,
                    s_scratch, g_scratch, nonfinite, row_base, batch, n_rows,
                    num_heads, n_groups, inner_size, conv_dim, proj_dim,
                    time_step_min, s);
            }
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                failure.record(err, INFERENCE_CUDA_STAGE_LAUNCH);
                report_stage(out_stage, failure.stage);
                return static_cast<int>(failure.err);
            }
        }
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        report_stage(out_stage, failure.stage);
        return failure.ok() ? INFERENCE_CUDA_NATIVE_EXCEPTION
                            : static_cast<int>(failure.err);
    }
}
