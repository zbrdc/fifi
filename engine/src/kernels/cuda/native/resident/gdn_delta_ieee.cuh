// Shared 4-way row-partitioned IEEE gated DeltaNet recurrence step for D=128.
// Both single-row (resident/gdn_delta.cu) and batched multi-row (resident/multi_row.cu) instantiate
// this exact helper so they share register-frugal execution (<= 64 regs, 0 spills, 66.7% SM86
// occupancy) and remain bitwise identical across single-stream and batched launches.
#ifndef INFERENCE_CUDA_RESIDENT_GDN_DELTA_IEEE_CUH
#define INFERENCE_CUDA_RESIDENT_GDN_DELTA_IEEE_CUH

#include <cuda_runtime.h>

namespace gdn_delta_ieee {

constexpr int kDim = 128;
constexpr int kPart = 4;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float softplus(float x) {
    return x > 20.f ? x : log1pf(expf(x));
}

template <int P = kPart>
__device__ __forceinline__ void step_d128(const float *__restrict__ c, const float *__restrict__ p,
                                          int z_off, int beta_off, int alpha_off,
                                          const float *__restrict__ a_vec,
                                          const float *__restrict__ dt_bias,
                                          const float *__restrict__ norm_w,
                                          float *__restrict__ st_base, float *__restrict__ out_row,
                                          int n_k_heads, int n_v_heads, float eps) {
    static_assert(kDim % P == 0, "P must divide kDim");
    constexpr int kRows = kDim / P;
    __shared__ float qs[kDim], ks[kDim], sh_vv[kDim];
    __shared__ float part_sk[P][kDim], part_o[P][kDim];
    __shared__ float red_q[4], red_k[4], red_o[4];
    __shared__ float sh_decay, sh_beta;

    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int ty = threadIdx.y;
    const int kh = h % n_k_heads;

    float qv = 0.f, kv = 0.f, silu_z = 0.f;
    if (ty == 0) {
        qv = c[kh * kDim + j];
        kv = c[(n_k_heads + kh) * kDim + j];
        sh_vv[j] = c[2 * n_k_heads * kDim + h * kDim + j];
        const float z = p[z_off + h * kDim + j];
        silu_z = z / (1.f + expf(-z));
        if (j == 0) {
            sh_decay = expf(softplus(p[alpha_off + h] + dt_bias[h]) * a_vec[h]);
            sh_beta = 1.f / (1.f + expf(-p[beta_off + h]));
        }
    }
    const float qv2 = warp_sum(qv * qv);
    const float kv2 = warp_sum(kv * kv);
    if (ty == 0 && (j & 31) == 0) {
        red_q[j >> 5] = qv2;
        red_k[j >> 5] = kv2;
    }
    __syncthreads();
    if (ty == 0) {
        const float qsum = warp_sum((j & 31) < 4 ? red_q[j & 31] : 0.f);
        const float ksum = warp_sum((j & 31) < 4 ? red_k[j & 31] : 0.f);
        qs[j] = qv * rsqrtf(qsum + eps) * rsqrtf((float)kDim);
        ks[j] = kv * rsqrtf(ksum + eps);
    }
    __syncthreads();

    // Load partitioned state only after transcendental temporaries complete so s[kRows] stays
    // inside 64 registers/thread with zero local-memory stack spills.
    const float decay = sh_decay;
    const float beta = sh_beta;
    const int i0 = ty * kRows;
    float *__restrict__ st = st_base + (size_t)i0 * kDim;
    float s[kRows];
    float sk_loc = 0.f;
#pragma unroll
    for (int u = 0; u < kRows; ++u) {
        const float si = st[u * kDim + j] * decay;
        s[u] = si;
        sk_loc += si * ks[i0 + u];
    }
    part_sk[ty][j] = sk_loc;
    __syncthreads();

    float sk = part_sk[0][j];
#pragma unroll
    for (int q = 1; q < P; ++q) sk += part_sk[q][j];
    const float d = (sh_vv[j] - sk) * beta;

    float o_loc = 0.f;
#pragma unroll
    for (int u = 0; u < kRows; ++u) {
        const float si = s[u] + ks[i0 + u] * d;
        st[u * kDim + j] = si;
        o_loc += si * qs[i0 + u];
    }
    part_o[ty][j] = o_loc;
    __syncthreads();

    float o = 0.f;
    if (ty == 0) {
        o = part_o[0][j];
#pragma unroll
        for (int q = 1; q < P; ++q) o += part_o[q][j];
    }
    const float o2 = warp_sum(o * o);
    if (ty == 0 && (j & 31) == 0) red_o[j >> 5] = o2;
    __syncthreads();
    if (ty == 0) {
        const float osum = warp_sum((j & 31) < 4 ? red_o[j & 31] : 0.f);
        const float rstd = rsqrtf(osum / (float)kDim + eps);
        out_row[h * kDim + j] = o * rstd * norm_w[j] * silu_z;
    }
}

}  // namespace gdn_delta_ieee

#endif
