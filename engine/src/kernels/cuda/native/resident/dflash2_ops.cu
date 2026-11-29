/*
 * GPU-resident ops for the shared DFlash2 block drafter: grouped RMSNorm, NeoX half-split RoPE,
 * depthwise dynamic block convolution, ring-buffer KV append, f32 online-softmax GQA attention,
 * SwiGLU, column slice, and in-place vector add.
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/dflash2_ops.h"

namespace {

constexpr int kNormThreads = 128;
constexpr int kMaxHeadPerLane = 16; /* supports head_dim up to 32 * 16 = 512 */

bool aligned4(const void *p) { return ((uintptr_t)p & 3u) == 0; }

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

__global__ void dflash2_rmsnorm_kernel(const float *__restrict__ x, const float *__restrict__ w,
                                       float *__restrict__ y, int group_len, float eps) {
    const size_t group_idx = (size_t)blockIdx.x;
    const float *xg = x + group_idx * (size_t)group_len;
    float *yg = y + group_idx * (size_t)group_len;

    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < group_len; i += kNormThreads) {
        const float v = xg[i];
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int bit = 16; bit > 0; bit >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, bit);
    }
    __shared__ float warp_ss[kNormThreads / 32];
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    if (lane == 0) {
        warp_ss[warp] = ss;
    }
    __syncthreads();
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < kNormThreads / 32; ++wi) {
            total += warp_ss[wi];
        }
        inv_rms = rsqrtf(total / (float)group_len + eps);
    }
    __syncthreads();
    const float scale = inv_rms;
    for (int i = (int)threadIdx.x; i < group_len; i += kNormThreads) {
        yg[i] = xg[i] * scale * w[i];
    }
}

__global__ void dflash2_rope_kernel(float *__restrict__ x, int rows, int n_heads, int head_dim,
                                    int pos_start, float theta) {
    const int half = head_dim >> 1;
    const size_t total = (size_t)rows * (size_t)n_heads * (size_t)half;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int j = (int)(idx % (size_t)half);
    const size_t rh = idx / (size_t)half;
    const int h = (int)(rh % (size_t)n_heads);
    const int t = (int)(rh / (size_t)n_heads);

    const float angle = (float)(pos_start + t) * powf(theta, -(float)j / (float)half);
    float s, c;
    sincosf(angle, &s, &c);
    float *head = x + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    const float a = head[j];
    const float b = head[half + j];
    head[j] = a * c - b * s;
    head[half + j] = b * c + a * s;
}

__global__ void dflash2_conv_kernel(const float *__restrict__ x, const float *__restrict__ d,
                                    const float *__restrict__ base, float *__restrict__ out,
                                    int rows, int hidden, int ck, int group_size, int side,
                                    int accumulate) {
    const size_t total = (size_t)rows * (size_t)hidden;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int i = (int)(idx / (size_t)hidden);
    const int j = (int)(idx % (size_t)hidden);
    const int groups = hidden / group_size;
    const int d_stride = 2 * ck * groups;
    const int grp = j / group_size;
    const int max_tap = (ck - 1 < i) ? (ck - 1) : i;
    const float *di = d + (size_t)i * (size_t)d_stride;

    float v = 0.0f;
    for (int tap = 0; tap <= max_tap; ++tap) {
        const int k = ck * side + tap;
        const float w = base[(size_t)k * (size_t)hidden + (size_t)j] + di[k * groups + grp];
        v = fmaf(w, x[(size_t)(i - tap) * (size_t)hidden + (size_t)j], v);
    }
    if (accumulate != 0) {
        out[idx] += v;
    } else {
        out[idx] = v;
    }
}

__global__ void dflash2_kv_append_kernel(const float *__restrict__ src, float *__restrict__ ring,
                                         int n_new, int kv_width, int cap, int write_pos) {
    const size_t total = (size_t)n_new * (size_t)kv_width;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int r = (int)(idx / (size_t)kv_width);
    const int c = (int)(idx % (size_t)kv_width);
    const int dst_row = (write_pos + r) % cap;
    ring[(size_t)dst_row * (size_t)kv_width + (size_t)c] = src[idx];
}

__global__ void dflash2_attend_kernel(const float *__restrict__ q, const float *__restrict__ ctx_k,
                                      const float *__restrict__ ctx_v,
                                      const float *__restrict__ draft_k,
                                      const float *__restrict__ draft_v, float *__restrict__ out,
                                      int m, int ctx_len, int ring_start, int cap, int heads_q,
                                      int heads_kv, int head_dim, int causal, int sliding,
                                      int sliding_window) {
    const int qh_idx = (int)blockIdx.x;
    if (qh_idx >= m * heads_q) {
        return;
    }
    const int i = qh_idx / heads_q;
    const int h = qh_idx % heads_q;
    const int lane = (int)threadIdx.x;
    const int gqa = heads_q / heads_kv;
    const int kv_h = h / gqa;
    const int q_width = heads_q * head_dim;
    const int kv_width = heads_kv * head_dim;
    const int kv_off = kv_h * head_dim;
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    const float *q_head = q + (size_t)i * (size_t)q_width + (size_t)h * (size_t)head_dim;
    const int elems_per_lane = (head_dim + 31) >> 5;
    float q_reg[kMaxHeadPerLane];
    float o_reg[kMaxHeadPerLane];
    for (int e = 0; e < elems_per_lane; ++e) {
        const int d = lane + 32 * e;
        q_reg[e] = (d < head_dim) ? q_head[d] : 0.0f;
        o_reg[e] = 0.0f;
    }

    const int q_pos = ctx_len + i;
    const int total_kv = ctx_len + m;
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int j = 0; j < total_kv; ++j) {
        const int dist = (j >= q_pos) ? (j - q_pos) : (q_pos - j);
        if ((causal != 0 && j > q_pos) || (sliding != 0 && dist >= sliding_window)) {
            continue;
        }
        const float *k_row;
        const float *v_row;
        if (j < ctx_len) {
            const int slot = (ring_start + j) % cap;
            const size_t off = (size_t)slot * (size_t)kv_width + (size_t)kv_off;
            k_row = ctx_k + off;
            v_row = ctx_v + off;
        } else {
            const size_t off = (size_t)(j - ctx_len) * (size_t)kv_width + (size_t)kv_off;
            k_row = draft_k + off;
            v_row = draft_v + off;
        }
        float dot = 0.0f;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = lane + 32 * e;
            if (d < head_dim) {
                dot = fmaf(q_reg[e], k_row[d], dot);
            }
        }
        #pragma unroll
        for (int bit = 16; bit > 0; bit >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, bit);
        }
        const float s = dot * inv_sqrt_d;
        const float new_m = fmaxf(m_val, s);
        const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - new_m);
        const float p = expf(s - new_m);
        l_val = fmaf(l_val, alpha, p);
        m_val = new_m;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = lane + 32 * e;
            if (d < head_dim) {
                o_reg[e] = fmaf(o_reg[e], alpha, p * v_row[d]);
            }
        }
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float *o_head = out + (size_t)i * (size_t)q_width + (size_t)h * (size_t)head_dim;
    for (int e = 0; e < elems_per_lane; ++e) {
        const int d = lane + 32 * e;
        if (d < head_dim) {
            o_head[d] = o_reg[e] * inv_l;
        }
    }
}

__global__ void dflash2_swiglu_kernel(float *__restrict__ gate, const float *__restrict__ up,
                                      int n) {
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) {
        return;
    }
    const float g = gate[idx];
    gate[idx] = (g / (1.0f + expf(-g))) * up[idx];
}

__global__ void dflash2_slice_cols_kernel(const float *__restrict__ src, float *__restrict__ dst,
                                          int rows, int full_cols, int col_start, int chunk_cols) {
    const size_t total = (size_t)rows * (size_t)chunk_cols;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int r = (int)(idx / (size_t)chunk_cols);
    const int c = (int)(idx % (size_t)chunk_cols);
    dst[idx] = src[(size_t)r * (size_t)full_cols + (size_t)(col_start + c)];
}

__global__ void dflash2_add_inplace_kernel(float *__restrict__ dst, const float *__restrict__ src,
                                           int n) {
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) {
        return;
    }
    dst[idx] += src[idx];
}

int finish_launch(int *out_stage) {
    Failure failure;
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    report_stage(out_stage, failure.stage);
    return (int)failure.err;
}

}  // namespace

extern "C" int inference_cuda_dflash2_rmsnorm_launch(
    const inference_cuda_dflash2_rmsnorm_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->x == NULL || args->w == NULL ||
            args->y == NULL || args->rows <= 0 || args->width <= 0 || args->group_len <= 0 ||
            args->width % args->group_len != 0 || !(args->eps > 0.0f) || !aligned4(args->x) ||
            !aligned4(args->w) || !aligned4(args->y)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t xy_bytes = (size_t)args->rows * (size_t)args->width * sizeof(float);
        const size_t w_bytes = (size_t)args->group_len * sizeof(float);
        if (!apart(args->y, xy_bytes, args->w, w_bytes) ||
            (args->y != args->x && !apart(args->y, xy_bytes, args->x, xy_bytes))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const unsigned int groups =
            (unsigned int)((size_t)args->rows * ((size_t)args->width / (size_t)args->group_len));
        dflash2_rmsnorm_kernel<<<groups, kNormThreads, 0, (cudaStream_t)stream>>>(
            args->x, args->w, args->y, args->group_len, args->eps);
        return finish_launch(out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_dflash2_rope_launch(const inference_cuda_dflash2_rope_args *args,
                                                  void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->x == NULL || args->rows <= 0 ||
            args->n_heads <= 0 || args->head_dim <= 0 || (args->head_dim & 1) != 0 ||
            args->pos_start < 0 || !(args->theta > 0.0f) || !aligned4(args->x)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t total = (size_t)args->rows * (size_t)args->n_heads * (size_t)(args->head_dim >> 1);
        const unsigned int grid = (unsigned int)((total + 255u) / 256u);
        dflash2_rope_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            args->x, args->rows, args->n_heads, args->head_dim, args->pos_start, args->theta);
        return finish_launch(out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_dflash2_conv_launch(const inference_cuda_dflash2_conv_args *args,
                                                  void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->x == NULL || args->d == NULL ||
            args->base == NULL || args->out == NULL || args->rows <= 0 || args->hidden <= 0 ||
            args->ck <= 0 || args->group_size <= 0 || args->hidden % args->group_size != 0 ||
            (args->side != 0 && args->side != 1) ||
            (args->accumulate != 0 && args->accumulate != 1) || !aligned4(args->x) ||
            !aligned4(args->d) || !aligned4(args->base) || !aligned4(args->out)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t x_bytes = (size_t)args->rows * (size_t)args->hidden * sizeof(float);
        const size_t groups = (size_t)args->hidden / (size_t)args->group_size;
        const size_t d_bytes = (size_t)args->rows * 2u * (size_t)args->ck * groups * sizeof(float);
        const size_t base_bytes = 2u * (size_t)args->ck * (size_t)args->hidden * sizeof(float);
        if (!apart(args->out, x_bytes, args->x, x_bytes) ||
            !apart(args->out, x_bytes, args->d, d_bytes) ||
            !apart(args->out, x_bytes, args->base, base_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t total = (size_t)args->rows * (size_t)args->hidden;
        const unsigned int grid = (unsigned int)((total + 255u) / 256u);
        dflash2_conv_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            args->x, args->d, args->base, args->out, args->rows, args->hidden, args->ck,
            args->group_size, args->side, args->accumulate);
        return finish_launch(out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_dflash2_kv_append_launch(
    const inference_cuda_dflash2_kv_append_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->src == NULL || args->ring == NULL ||
            args->n_new <= 0 || args->kv_width <= 0 || args->cap <= 0 || args->write_pos < 0 ||
            args->write_pos >= args->cap || args->n_new > args->cap || !aligned4(args->src) ||
            !aligned4(args->ring)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t src_bytes = (size_t)args->n_new * (size_t)args->kv_width * sizeof(float);
        const size_t ring_bytes = (size_t)args->cap * (size_t)args->kv_width * sizeof(float);
        if (!apart(args->ring, ring_bytes, args->src, src_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t total = (size_t)args->n_new * (size_t)args->kv_width;
        const unsigned int grid = (unsigned int)((total + 255u) / 256u);
        dflash2_kv_append_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            args->src, args->ring, args->n_new, args->kv_width, args->cap, args->write_pos);
        return finish_launch(out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_dflash2_attend_launch(const inference_cuda_dflash2_attend_args *args,
                                                    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->q == NULL || args->ctx_k == NULL ||
            args->ctx_v == NULL || args->draft_k == NULL || args->draft_v == NULL ||
            args->out == NULL || args->m <= 0 || args->ctx_len < 0 || args->cap <= 0 ||
            args->ctx_len > args->cap || args->ring_start < 0 || args->ring_start >= args->cap ||
            args->heads_q <= 0 || args->heads_kv <= 0 || args->heads_q % args->heads_kv != 0 ||
            args->head_dim <= 0 || args->head_dim > 32 * kMaxHeadPerLane ||
            (args->causal != 0 && args->causal != 1) ||
            (args->sliding != 0 && args->sliding != 1) ||
            (args->sliding != 0 && args->sliding_window <= 0) || !aligned4(args->q) ||
            !aligned4(args->ctx_k) || !aligned4(args->ctx_v) || !aligned4(args->draft_k) ||
            !aligned4(args->draft_v) || !aligned4(args->out)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t q_bytes =
            (size_t)args->m * (size_t)args->heads_q * (size_t)args->head_dim * sizeof(float);
        const size_t ctx_bytes =
            (size_t)args->cap * (size_t)args->heads_kv * (size_t)args->head_dim * sizeof(float);
        const size_t dkv_bytes =
            (size_t)args->m * (size_t)args->heads_kv * (size_t)args->head_dim * sizeof(float);
        if (!apart(args->out, q_bytes, args->q, q_bytes) ||
            !apart(args->out, q_bytes, args->ctx_k, ctx_bytes) ||
            !apart(args->out, q_bytes, args->ctx_v, ctx_bytes) ||
            !apart(args->out, q_bytes, args->draft_k, dkv_bytes) ||
            !apart(args->out, q_bytes, args->draft_v, dkv_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const unsigned int grid = (unsigned int)((size_t)args->m * (size_t)args->heads_q);
        dflash2_attend_kernel<<<grid, 32, 0, (cudaStream_t)stream>>>(
            args->q, args->ctx_k, args->ctx_v, args->draft_k, args->draft_v, args->out, args->m,
            args->ctx_len, args->ring_start, args->cap, args->heads_q, args->heads_kv,
            args->head_dim, args->causal, args->sliding, args->sliding_window);
        return finish_launch(out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_dflash2_swiglu_launch(const inference_cuda_dflash2_swiglu_args *args,
                                                    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->gate == NULL || args->up == NULL ||
            args->n <= 0 || !aligned4(args->gate) || !aligned4(args->up)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t bytes = (size_t)args->n * sizeof(float);
        if (!apart(args->gate, bytes, args->up, bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const unsigned int grid = (unsigned int)(((size_t)args->n + 255u) / 256u);
        dflash2_swiglu_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(args->gate, args->up, args->n);
        return finish_launch(out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_dflash2_slice_cols_launch(
    const inference_cuda_dflash2_slice_cols_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->src == NULL || args->dst == NULL ||
            args->rows <= 0 || args->full_cols <= 0 || args->col_start < 0 ||
            args->chunk_cols <= 0 || args->col_start + args->chunk_cols > args->full_cols ||
            !aligned4(args->src) || !aligned4(args->dst)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t src_bytes = (size_t)args->rows * (size_t)args->full_cols * sizeof(float);
        const size_t dst_bytes = (size_t)args->rows * (size_t)args->chunk_cols * sizeof(float);
        if (!apart(args->dst, dst_bytes, args->src, src_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t total = (size_t)args->rows * (size_t)args->chunk_cols;
        const unsigned int grid = (unsigned int)((total + 255u) / 256u);
        dflash2_slice_cols_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            args->src, args->dst, args->rows, args->full_cols, args->col_start, args->chunk_cols);
        return finish_launch(out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_dflash2_add_inplace_launch(
    const inference_cuda_dflash2_add_inplace_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->dst == NULL || args->src == NULL ||
            args->n <= 0 || !aligned4(args->dst) || !aligned4(args->src)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t bytes = (size_t)args->n * sizeof(float);
        if (!apart(args->dst, bytes, args->src, bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const unsigned int grid = (unsigned int)(((size_t)args->n + 255u) / 256u);
        dflash2_add_inplace_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            args->dst, args->src, args->n);
        return finish_launch(out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
