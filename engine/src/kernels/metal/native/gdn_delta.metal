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
//       out[t][h][j] = (o[j] * rsqrt(mean(o^2) + eps) * norm_w[j]) * gate(z[t][h][j]),
//     where gate(z) is silu(z) by default and sigmoid(z) when kFlagSigmoidGate is set.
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
  uint flags; // bit 0: grouped key heads, bit 1: sigmoid output gate (default silu)
  float eps;
  uint _pad0;
  uint _pad1;
};

constant constexpr uint kDim = 128u;
constant constexpr uint kFlagGrouped = 1u << 0u;
constant constexpr uint kFlagSigmoidGate = 1u << 1u;
constant constexpr uint kFlagAddEpsL2 = 1u << 2u;

struct GdnDeltaChannelParams {
  uint m;
  uint n_k_heads;
  uint n_v_heads;
  uint conv_ld;
  uint ld;
  uint z_off;
  uint beta_off;
  uint flags; // bit 0: grouped key heads, bit 1: sigmoid output gate, bit 2: add-eps L2 norm
  float eps;
  float norm_eps;
  uint _pad0;
  uint _pad1;
};

static inline float l2_denom_f32(float ss, float eps, uint flags) {
  return ((flags & kFlagAddEpsL2) != 0u) ? (ss + eps) : max(ss, eps * eps);
}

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

static inline float output_gate_f32(float z, uint flags) {
  const float num = ((flags & kFlagSigmoidGate) != 0u) ? 1.0f : z;
  return precise::divide(num, 1.0f + precise::exp(-z));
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
    const float gate_z = output_gate_f32(z_j, p.flags);
    out[(size_t(t) * size_t(p.n_v_heads) + size_t(h)) * kDim + j] = (o_j * inv_rms * nw_j) * gate_z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Register-resident tiled Gated DeltaNet recurrence: 4 threadgroups per value head (32 value cols
// per TG = 128 TGs for 32 heads, saturating all 40 M4 Max GPU cores). Each TG has 256 threads
// arranged as 32 value lanes (lx) x 8 key stripes (ly), holding 16 rows of S[128][128] in
// registers (s_reg[16]). Loads S once before the token loop and stores S once after it, cutting
// global state traffic by 33% on m=1 decode and by 96x on m=64 prefill.
// Writes un-normalized o[t][h][j] to `out`; followed immediately by `gdn_norm_gate` in place.
kernel void gdn_delta_tiled(device const float *conv [[buffer(0)]],
                            device const float *proj [[buffer(1)]],
                            device const float *a [[buffer(2)]],
                            device const float *dt_bias [[buffer(3)]],
                            device const float *norm_w [[buffer(4)]],
                            device float *state [[buffer(5)]],
                            device float *out [[buffer(6)]],
                            constant GdnDeltaParams &p [[buffer(7)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint tg_id [[threadgroup_position_in_grid]]) {
  (void)norm_w;
  const uint h = tg_id >> 2u;
  const uint tile = tg_id & 3u;
  if (h >= p.n_v_heads) return;

  const uint lx = tid & 31u;
  const uint ly = tid >> 5u;
  const uint j = tile * 32u + lx;
  const uint i_base = ly * 16u;

  const uint kh = ((p.flags & kFlagGrouped) != 0u) ? (h / (p.n_v_heads / p.n_k_heads))
                                                    : (h % p.n_k_heads);
  const float a_h = a[h];
  const float dt_h = dt_bias[h];
  const float inv_sqrt_d = precise::rsqrt(float(kDim));

  device float *s_head = state + size_t(h) * size_t(kDim) * size_t(kDim);

  float s_reg[16];
  for (uint r = 0u; r < 16u; ++r) {
    s_reg[r] = s_head[size_t(i_base + r) * kDim + size_t(j)];
  }

  threadgroup float sq[kDim];
  threadgroup float sk[kDim];
  threadgroup float tg_red[8][32];
  threadgroup float tg_delta[32];

  for (uint t = 0u; t < p.m; ++t) {
    const size_t conv_row = size_t(t) * size_t(p.conv_ld);
    const size_t proj_row = size_t(t) * size_t(p.ld);

    // Simdgroup 0 loads and L2-normalizes q and k across all 128 channels using pure simd_sum.
    if (ly == 0u) {
      device const float *q_ptr = conv + conv_row + size_t(kh) * kDim;
      device const float *k_ptr = conv + conv_row + size_t(p.n_k_heads + kh) * kDim;
      const float q0 = q_ptr[lx];
      const float q1 = q_ptr[lx + 32u];
      const float q2 = q_ptr[lx + 64u];
      const float q3 = q_ptr[lx + 96u];
      const float k0 = k_ptr[lx];
      const float k1 = k_ptr[lx + 32u];
      const float k2 = k_ptr[lx + 64u];
      const float k3 = k_ptr[lx + 96u];
      const float q_ss = simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3))));
      const float k_ss = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
      const float q_inv = precise::rsqrt(q_ss + p.eps) * inv_sqrt_d;
      const float k_inv = precise::rsqrt(k_ss + p.eps);
      sq[lx] = q0 * q_inv;
      sq[lx + 32u] = q1 * q_inv;
      sq[lx + 64u] = q2 * q_inv;
      sq[lx + 96u] = q3 * q_inv;
      sk[lx] = k0 * k_inv;
      sk[lx + 32u] = k1 * k_inv;
      sk[lx + 64u] = k2 * k_inv;
      sk[lx + 96u] = k3 * k_inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta_logit = proj[proj_row + size_t(p.beta_off) + h];
    const float alpha_logit = proj[proj_row + size_t(p.alpha_off) + h];
    const float beta = precise::divide(1.0f, 1.0f + precise::exp(-beta_logit));
    const float decay = precise::exp(softplus_f32(alpha_logit + dt_h) * a_h);

    float pred_part = 0.0f;
    for (uint r = 0u; r < 16u; ++r) {
      s_reg[r] = s_reg[r] * decay;
      pred_part = fma(s_reg[r], sk[i_base + r], pred_part);
    }
    tg_red[ly][lx] = pred_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ly == 0u) {
      const float pred_j = ((tg_red[0][lx] + tg_red[1][lx]) + (tg_red[2][lx] + tg_red[3][lx])) +
                           ((tg_red[4][lx] + tg_red[5][lx]) + (tg_red[6][lx] + tg_red[7][lx]));
      const float v_j = conv[conv_row + size_t(2u * p.n_k_heads + h) * kDim + size_t(j)];
      tg_delta[lx] = (v_j - pred_j) * beta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float delta_j = tg_delta[lx];
    float o_part = 0.0f;
    for (uint r = 0u; r < 16u; ++r) {
      const float s = fma(sk[i_base + r], delta_j, s_reg[r]);
      s_reg[r] = s;
      o_part = fma(s, sq[i_base + r], o_part);
    }
    tg_red[ly][lx] = o_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ly == 0u) {
      const float o_j = ((tg_red[0][lx] + tg_red[1][lx]) + (tg_red[2][lx] + tg_red[3][lx])) +
                        ((tg_red[4][lx] + tg_red[5][lx]) + (tg_red[6][lx] + tg_red[7][lx]));
      out[(size_t(t) * size_t(p.n_v_heads) + size_t(h)) * kDim + size_t(j)] = o_j;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint r = 0u; r < 16u; ++r) {
    s_head[size_t(i_base + r) * kDim + size_t(j)] = s_reg[r];
  }
}

// In-place gated RMSNorm over L2-hot `out[t][h][0..128]` produced by `gdn_delta_tiled`.
kernel void gdn_norm_gate(device const float *proj [[buffer(0)]],
                          device const float *norm_w [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant GdnDeltaParams &p [[buffer(3)]],
                          uint j [[thread_index_in_threadgroup]],
                          uint2 gid [[threadgroup_position_in_grid]]) {
  const uint h = gid.x;
  const uint t = gid.y;
  if (j >= kDim || h >= p.n_v_heads || t >= p.m) return;

  threadgroup float partials[4];
  const size_t o_idx = (size_t(t) * size_t(p.n_v_heads) + size_t(h)) * kDim + size_t(j);
  const float o_j = out[o_idx];
  const float o_ss = reduce_sum_128(o_j * o_j, j, partials);
  const float inv_rms = precise::rsqrt(precise::divide(o_ss, float(kDim)) + p.eps);
  const size_t proj_row = size_t(t) * size_t(p.ld);
  const float z_j = proj[proj_row + size_t(p.z_off) + size_t(h) * kDim + size_t(j)];
  const float gate_z = output_gate_f32(z_j, p.flags);
  out[o_idx] = (o_j * inv_rms * norm_w[j]) * gate_z;
}

// Register-resident tiled Gated DeltaNet recurrence with per-key-channel decay[t][h][i].
// Mirrors CUDA's gdn_scan_seq CHANNEL_DECAY form: 4 threadgroups per value head x 256 threads
// (32 value lanes x 8 key stripes, 16 state rows per thread). Threadgroup memory is 2,688 bytes.
// Writes un-normalized o[t][h][j] to `out`; followed immediately by `gdn_norm_gate_channels`.
kernel void gdn_delta_channels_tiled(device const float *conv [[buffer(0)]],
                                     device const float *proj [[buffer(1)]],
                                     device const float *decay [[buffer(2)]],
                                     device float *state [[buffer(3)]],
                                     device float *out [[buffer(4)]],
                                     constant GdnDeltaChannelParams &p [[buffer(5)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint tg_id [[threadgroup_position_in_grid]]) {
  const uint h = tg_id >> 2u;
  const uint tile = tg_id & 3u;
  if (h >= p.n_v_heads) return;

  const uint lx = tid & 31u;
  const uint ly = tid >> 5u;
  const uint j = tile * 32u + lx;
  const uint i_base = ly * 16u;

  const uint kh = ((p.flags & kFlagGrouped) != 0u) ? (h / (p.n_v_heads / p.n_k_heads))
                                                    : (h % p.n_k_heads);
  const float inv_sqrt_d = precise::rsqrt(float(kDim));

  device float *s_head = state + size_t(h) * size_t(kDim) * size_t(kDim);

  float s_reg[16];
  for (uint r = 0u; r < 16u; ++r) {
    s_reg[r] = s_head[size_t(i_base + r) * kDim + size_t(j)];
  }

  threadgroup float sq[kDim];
  threadgroup float sk[kDim];
  threadgroup float sdec[kDim];
  threadgroup float tg_red[8][32];
  threadgroup float tg_delta[32];

  for (uint t = 0u; t < p.m; ++t) {
    const size_t conv_row = size_t(t) * size_t(p.conv_ld);
    const size_t proj_row = size_t(t) * size_t(p.ld);

    if (ly == 0u) {
      device const float *q_ptr = conv + conv_row + size_t(kh) * kDim;
      device const float *k_ptr = conv + conv_row + size_t(p.n_k_heads + kh) * kDim;
      const float q0 = q_ptr[lx];
      const float q1 = q_ptr[lx + 32u];
      const float q2 = q_ptr[lx + 64u];
      const float q3 = q_ptr[lx + 96u];
      const float k0 = k_ptr[lx];
      const float k1 = k_ptr[lx + 32u];
      const float k2 = k_ptr[lx + 64u];
      const float k3 = k_ptr[lx + 96u];
      const float q_ss = simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3))));
      const float k_ss = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
      const float q_inv = precise::rsqrt(l2_denom_f32(q_ss, p.eps, p.flags)) * inv_sqrt_d;
      const float k_inv = precise::rsqrt(l2_denom_f32(k_ss, p.eps, p.flags));
      sq[lx] = q0 * q_inv;
      sq[lx + 32u] = q1 * q_inv;
      sq[lx + 64u] = q2 * q_inv;
      sq[lx + 96u] = q3 * q_inv;
      sk[lx] = k0 * k_inv;
      sk[lx + 32u] = k1 * k_inv;
      sk[lx + 64u] = k2 * k_inv;
      sk[lx + 96u] = k3 * k_inv;
    } else if (ly == 1u) {
      device const float *d_ptr = decay + (size_t(t) * size_t(p.n_v_heads) + size_t(h)) * kDim;
      sdec[lx] = d_ptr[lx];
      sdec[lx + 32u] = d_ptr[lx + 32u];
      sdec[lx + 64u] = d_ptr[lx + 64u];
      sdec[lx + 96u] = d_ptr[lx + 96u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta_logit = proj[proj_row + size_t(p.beta_off) + h];
    const float beta = precise::divide(1.0f, 1.0f + precise::exp(-beta_logit));

    float pred_part = 0.0f;
    for (uint r = 0u; r < 16u; ++r) {
      s_reg[r] = s_reg[r] * sdec[i_base + r];
      pred_part = fma(s_reg[r], sk[i_base + r], pred_part);
    }
    tg_red[ly][lx] = pred_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ly == 0u) {
      const float pred_j = ((tg_red[0][lx] + tg_red[1][lx]) + (tg_red[2][lx] + tg_red[3][lx])) +
                           ((tg_red[4][lx] + tg_red[5][lx]) + (tg_red[6][lx] + tg_red[7][lx]));
      const float v_j = conv[conv_row + size_t(2u * p.n_k_heads + h) * kDim + size_t(j)];
      tg_delta[lx] = (v_j - pred_j) * beta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float delta_j = tg_delta[lx];
    float o_part = 0.0f;
    for (uint r = 0u; r < 16u; ++r) {
      const float s = fma(sk[i_base + r], delta_j, s_reg[r]);
      s_reg[r] = s;
      o_part = fma(s, sq[i_base + r], o_part);
    }
    tg_red[ly][lx] = o_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ly == 0u) {
      const float o_j = ((tg_red[0][lx] + tg_red[1][lx]) + (tg_red[2][lx] + tg_red[3][lx])) +
                        ((tg_red[4][lx] + tg_red[5][lx]) + (tg_red[6][lx] + tg_red[7][lx]));
      out[(size_t(t) * size_t(p.n_v_heads) + size_t(h)) * kDim + size_t(j)] = o_j;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint r = 0u; r < 16u; ++r) {
    s_head[size_t(i_base + r) * kDim + size_t(j)] = s_reg[r];
  }
}

// In-place gated RMSNorm using p.norm_eps over out[t][h][0..128] from gdn_delta_channels_tiled.
kernel void gdn_norm_gate_channels(device const float *proj [[buffer(0)]],
                                   device const float *norm_w [[buffer(1)]],
                                   device float *out [[buffer(2)]],
                                   constant GdnDeltaChannelParams &p [[buffer(3)]],
                                   uint j [[thread_index_in_threadgroup]],
                                   uint2 gid [[threadgroup_position_in_grid]]) {
  const uint h = gid.x;
  const uint t = gid.y;
  if (j >= kDim || h >= p.n_v_heads || t >= p.m) return;

  threadgroup float partials[4];
  const size_t o_idx = (size_t(t) * size_t(p.n_v_heads) + size_t(h)) * kDim + size_t(j);
  const float o_j = out[o_idx];
  const float o_ss = reduce_sum_128(o_j * o_j, j, partials);
  const float inv_rms = precise::rsqrt(precise::divide(o_ss, float(kDim)) + p.norm_eps);
  const size_t proj_row = size_t(t) * size_t(p.ld);
  const float z_j = proj[proj_row + size_t(p.z_off) + size_t(h) * kDim + size_t(j)];
  const float gate_z = output_gate_f32(z_j, p.flags);
  out[o_idx] = (o_j * inv_rms * norm_w[j]) * gate_z;
}
