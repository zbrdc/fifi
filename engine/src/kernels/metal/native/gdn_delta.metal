// Gated DeltaNet recurrence on Metal (single-token decode and sequential multi-token scan).
//
// Per value head h in [0, n_v_heads) and token t in [0, m):
//   - Key head kh = grouped ? (h / (n_v_heads / n_k_heads)) : (h % n_k_heads).
//   - L2-normalize q and k with eps (q also scaled by 1 / sqrt(128)).
//   - Decay g = exp(softplus(alpha + dt_bias[h]) * a[h]), write strength beta = sigmoid(beta_logit).
//   - State S[h][128 key i][128 value j] (j fastest) updated in place:
//       S_decayed = S * g
//       pred[j]   = sum_i S_decayed[i, j] * k[i]
//       delta[j]  = (v[j] - pred[j]) * beta
//       S[i, j]   = S_decayed[i, j] + k[i] * delta[j]
//       o[j]      = sum_i S[i, j] * q[i]
//   - Gated RMSNorm output:
//       out[t][h][j] = (o[j] * rsqrt(mean(o^2) + eps) * norm_w[j]) * silu(z[t][h][j]).
//
// One threadgroup of 128 threads serves one value head (thread j owns value column j).

#include <metal_stdlib>
using namespace metal;

struct GdnDeltaParams {
  uint m;
  uint n_k_heads;
  uint n_v_heads;
  uint conv_ld;
  uint ld;
  uint z_off;
  uint beta_off;
  uint alpha_off;
  uint flags; // bit 0: grouped key heads
  float eps;
  uint _pad0;
  uint _pad1;
};

constant constexpr uint kDim = 128u;
constant constexpr uint kFlagGrouped = 1u << 0u;

static inline float reduce_sum_128(float val, uint tid, threadgroup float *partials) {
  const uint simd_lane = tid & 31u;
  const uint simd_id = tid >> 5u;
  val = simd_sum(val);
  if (simd_lane == 0u) {
    partials[simd_id] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = partials[0] + partials[1] + partials[2] + partials[3];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

static inline float softplus_f32(float x) {
  return (x > 20.0f) ? x : precise::log(1.0f + precise::exp(x));
}

kernel void gdn_delta(device const float *conv [[buffer(0)]],
                      device const float *proj [[buffer(1)]],
                      device const float *a [[buffer(2)]],
                      device const float *dt_bias [[buffer(3)]],
                      device const float *norm_w [[buffer(4)]],
                      device float *state [[buffer(5)]],
                      device float *out [[buffer(6)]],
                      constant GdnDeltaParams &p [[buffer(7)]],
                      uint j [[thread_index_in_threadgroup]],
                      uint h [[threadgroup_position_in_grid]]) {
  if (j >= kDim || h >= p.n_v_heads) return;

  const uint kh = ((p.flags & kFlagGrouped) != 0u) ? (h / (p.n_v_heads / p.n_k_heads))
                                                    : (h % p.n_k_heads);
  const float a_h = a[h];
  const float dt_h = dt_bias[h];
  const float nw_j = norm_w[j];
  const float inv_sqrt_d = precise::rsqrt(float(kDim));

  device float *s_head = state + size_t(h) * size_t(kDim) * size_t(kDim);

  threadgroup float sq[kDim];
  threadgroup float sk[kDim];
  threadgroup float partials[4];

  for (uint t = 0u; t < p.m; ++t) {
    const size_t conv_row = size_t(t) * size_t(p.conv_ld);
    const size_t proj_row = size_t(t) * size_t(p.ld);

    const float q_raw = conv[conv_row + size_t(kh) * kDim + j];
    const float k_raw = conv[conv_row + size_t(p.n_k_heads + kh) * kDim + j];
    const float v_j = conv[conv_row + size_t(2u * p.n_k_heads + h) * kDim + j];

    const float q_ss = reduce_sum_128(q_raw * q_raw, j, partials);
    const float k_ss = reduce_sum_128(k_raw * k_raw, j, partials);
    sq[j] = q_raw * precise::rsqrt(q_ss + p.eps) * inv_sqrt_d;
    sk[j] = k_raw * precise::rsqrt(k_ss + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta_logit = proj[proj_row + size_t(p.beta_off) + h];
    const float alpha_logit = proj[proj_row + size_t(p.alpha_off) + h];
    const float beta = precise::divide(1.0f, 1.0f + precise::exp(-beta_logit));
    const float decay = precise::exp(softplus_f32(alpha_logit + dt_h) * a_h);

    float pred_j = 0.0f;
    for (uint i = 0u; i < kDim; ++i) {
      const float s = s_head[size_t(i) * kDim + j] * decay;
      pred_j = fma(s, sk[i], pred_j);
    }

    const float delta_j = (v_j - pred_j) * beta;
    float o_j = 0.0f;
    for (uint i = 0u; i < kDim; ++i) {
      const size_t idx = size_t(i) * kDim + j;
      const float s = fma(sk[i], delta_j, s_head[idx] * decay);
      s_head[idx] = s;
      o_j = fma(s, sq[i], o_j);
    }

    const float o_ss = reduce_sum_128(o_j * o_j, j, partials);
    const float inv_rms = precise::rsqrt(precise::divide(o_ss, float(kDim)) + p.eps);
    const float z_j = proj[proj_row + size_t(p.z_off) + size_t(h) * kDim + j];
    const float silu_z = precise::divide(z_j, 1.0f + precise::exp(-z_j));
    out[(size_t(t) * size_t(p.n_v_heads) + size_t(h)) * kDim + j] = (o_j * inv_rms * nw_j) * silu_z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
