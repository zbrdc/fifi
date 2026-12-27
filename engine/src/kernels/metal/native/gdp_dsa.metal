// Shared resident Gated DeltaProduct (GDP) Householder and DSA sparse GQA kernels on Metal.
// Mirrors CUDA `resident/block_ops.cu` ops 28 (`GDP_STEP`), 29 (`DSA_APPEND_SCORE`), and
// 34 (`DSA_GQA`).
//
// MSL lacks `fp64`, so delta-rule dots, per-head RMSNorm, and DSA indexer dots accumulate in `f32`.
// MSL lacks `log1p`, so `softplus_f32` matches `gdn_delta.metal`.
// Parameter struct layouts mirror the `#[repr(C)]` definitions in `resident/gdp_dsa.rs`.

#include <metal_stdlib>
using namespace metal;

struct GdpConvParams {
  uint conv_dim;
};

struct GdpDeltaParams {
  uint qk_heads;
  uint d;
  uint v_heads;
  uint dv;
  uint householders;
  uint has_decay_min;
  float eps;
  float decay_min;
};

struct DsaAppendParams {
  uint pos;
  uint kv_width;
  uint dsa_hd;
};

struct DsaScoreParams {
  uint rows;
  uint dsa_heads;
  uint dsa_hd;
  float weight_scale;
};

struct DsaGqaParams {
  uint count;
  uint use_selected;
  uint heads;
  uint kv_heads;
  uint hd;
  float attn_scale;
};

constant constexpr uint kGdpThreads = 64u;
constant constexpr uint kGdpWarps = kGdpThreads / 32u;
constant constexpr uint kDsaThreads = 128u;
constant constexpr uint kDsaWarps = kDsaThreads / 32u;

static inline float lane_sum(float v) {
  for (ushort mask = 16u; mask != 0u; mask >>= 1u) {
    v += simd_shuffle_xor(v, mask);
  }
  return v;
}

static inline float sigmoid_f(float x) {
  return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

static inline float softplus_f32(float x) {
  return (x > 20.0f) ? x : precise::log(1.0f + precise::exp(x));
}

kernel void gdp_conv(device const float *raw [[buffer(0)]],
                     device const float *conv_w [[buffer(1)]],
                     device float *conv_state [[buffer(2)]],
                     device float *mixed [[buffer(3)]],
                     constant GdpConvParams &p [[buffer(4)]],
                     uint ch [[thread_position_in_grid]]) {
  if (ch >= p.conv_dim) return;
  device float *hist = conv_state + size_t(ch) * 3u;
  device const float *taps = conv_w + size_t(ch) * 4u;
  const float x = raw[ch];
  const float val = taps[0] * hist[0] + taps[1] * hist[1] + taps[2] * hist[2] + taps[3] * x;
  hist[0] = hist[1];
  hist[1] = hist[2];
  hist[2] = x;
  mixed[ch] = val * sigmoid_f(val);
}

// One threadgroup of 64 threads per value head; thread `tid` owns rows `j = tid, tid + 64, ...`.
// Dynamic threadgroup buffer `smem` holds `[d]` (`q_norm`) | `[householders * d]` (`k_norm`) |
// `[dv]` (`head_out`), rounded up to a 16-byte multiple on the host.
kernel void gdp_delta(device const float *mixed [[buffer(0)]],
                      device const float *alpha [[buffer(1)]],
                      device const float *beta_logits [[buffer(2)]],
                      device const float *gate [[buffer(3)]],
                      device const float *a_w [[buffer(4)]],
                      device const float *dt_bias [[buffer(5)]],
                      device const float *norm_w [[buffer(6)]],
                      device float *rec_state [[buffer(7)]],
                      device float *out [[buffer(8)]],
                      constant GdpDeltaParams &p [[buffer(9)]],
                      threadgroup float *smem [[threadgroup(0)]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint2 gid [[threadgroup_position_in_grid]]) {
  const uint head = gid.y;
  if (head >= p.v_heads) return;

  threadgroup float warp_buf[kGdpWarps];
  threadgroup float *q_norm = smem;
  threadgroup float *k_norm = smem + p.d;
  threadgroup float *head_out = k_norm + p.householders * p.d;

  const uint q_dim = p.qk_heads * p.d;
  const uint v_base = q_dim + q_dim * p.householders;

  if (tid == 0u) {
    const float q_scale = precise::rsqrt(float(p.d));
    float sq = 0.0f;
    device const float *qs = mixed + size_t(head) * size_t(p.d);
    for (uint i = 0u; i < p.d; ++i) {
      sq += qs[i] * qs[i];
    }
    const float qs_inv = precise::divide(q_scale, precise::sqrt(sq + 1e-6f));
    for (uint i = 0u; i < p.d; ++i) {
      q_norm[i] = qs[i] * qs_inv;
    }
    for (uint st = 0u; st < p.householders; ++st) {
      device const float *ks = mixed + size_t(q_dim) +
                               size_t(st * p.qk_heads + head) * size_t(p.d);
      float ksq = 0.0f;
      for (uint i = 0u; i < p.d; ++i) {
        ksq += ks[i] * ks[i];
      }
      const float ks_inv = precise::rsqrt(ksq + 1e-6f);
      threadgroup float *kd = k_norm + st * p.d;
      for (uint i = 0u; i < p.d; ++i) {
        kd[i] = ks[i] * ks_inv;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float log_decay = a_w[head] * softplus_f32(alpha[head] + dt_bias[head]);
  if (p.has_decay_min != 0u) {
    log_decay = fmax(log_decay, p.decay_min);
  }
  const float decay = precise::exp(log_decay);

  for (uint j = tid; j < p.dv; j += kGdpThreads) {
    device float *row = rec_state + (size_t(head) * size_t(p.dv) + size_t(j)) * size_t(p.d);
    float out_j = 0.0f;
    for (uint st = 0u; st < p.householders; ++st) {
      const float st_decay = (st == 0u) ? decay : 1.0f;
      threadgroup const float *k = k_norm + st * p.d;
      const float v = mixed[size_t(v_base) + size_t(st * p.qk_heads + head) * size_t(p.dv) + j];
      const float beta = sigmoid_f(beta_logits[st * p.qk_heads + head]);
      float dot_k = 0.0f;
      for (uint i = 0u; i < p.d; ++i) {
        const float s_val = row[i] * st_decay;
        row[i] = s_val;
        dot_k += s_val * k[i];
      }
      const float delta = (v - dot_k) * beta;
      for (uint i = 0u; i < p.d; ++i) {
        row[i] += k[i] * delta;
      }
      if (st == p.householders - 1u) {
        float dot_q = 0.0f;
        for (uint i = 0u; i < p.d; ++i) {
          dot_q += row[i] * q_norm[i];
        }
        out_j = dot_q;
      }
    }
    const float g = gate[size_t(head) * size_t(p.dv) + j];
    head_out[j] = out_j * (g * sigmoid_f(g));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float sq_out = 0.0f;
  for (uint j = tid; j < p.dv; j += kGdpThreads) {
    const float v = head_out[j];
    sq_out += v * v;
  }
  const float warp_sq = lane_sum(sq_out);
  if ((tid & 31u) == 0u) {
    warp_buf[tid >> 5u] = warp_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = warp_buf[0] + warp_buf[1];
  const float inv = precise::rsqrt(precise::divide(total, float(p.dv)) + p.eps);
  for (uint j = tid; j < p.dv; j += kGdpThreads) {
    const size_t idx = size_t(head) * size_t(p.dv) + j;
    out[idx] = (head_out[j] * inv) * norm_w[idx];
  }
}

kernel void dsa_append(device const float *k [[buffer(0)]],
                       device const float *v [[buffer(1)]],
                       device const float *k_idx [[buffer(2)]],
                       device float *k_cache [[buffer(3)]],
                       device float *v_cache [[buffer(4)]],
                       device float *idx_cache [[buffer(5)]],
                       constant DsaAppendParams &p [[buffer(6)]],
                       uint i [[thread_position_in_grid]]) {
  if (i < p.kv_width) {
    const size_t off = size_t(p.pos) * size_t(p.kv_width) + size_t(i);
    k_cache[off] = k[i];
    v_cache[off] = v[i];
  }
  if (i < p.dsa_hd) {
    idx_cache[size_t(p.pos) * size_t(p.dsa_hd) + size_t(i)] = k_idx[i];
  }
}

kernel void dsa_score(device const float *q_idx [[buffer(0)]],
                      device const float *w_idx [[buffer(1)]],
                      device const float *idx_cache [[buffer(2)]],
                      device float *scores [[buffer(3)]],
                      constant DsaScoreParams &p [[buffer(4)]],
                      uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  device const float *key = idx_cache + size_t(row) * size_t(p.dsa_hd);
  float score = 0.0f;
  for (uint h = 0u; h < p.dsa_heads; ++h) {
    device const float *qh = q_idx + size_t(h) * size_t(p.dsa_hd);
    float dot = 0.0f;
    for (uint i = 0u; i < p.dsa_hd; ++i) {
      dot += qh[i] * key[i];
    }
    if (dot > 0.0f) {
      score += (w_idx[h] * p.weight_scale) * dot;
    }
  }
  scores[row] = score;
}

kernel void dsa_gqa(device const float *q [[buffer(0)]],
                    device const float *k_cache [[buffer(1)]],
                    device const float *v_cache [[buffer(2)]],
                    device const int *selected [[buffer(3)]],
                    device float *out [[buffer(4)]],
                    constant DsaGqaParams &p [[buffer(5)]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint2 gid [[threadgroup_position_in_grid]]) {
  const uint head = gid.y;
  if (head >= p.heads) return;

  const uint group = p.heads / p.kv_heads;
  const uint kv_head = head / group;
  const size_t kv_width = size_t(p.kv_heads) * size_t(p.hd);
  device const float *qh = q + size_t(head) * size_t(p.hd);

  threadgroup float warp_buf[kDsaWarps];
  float m_run = -INFINITY;
  float l_run = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const uint chunks = (p.hd + kDsaThreads - 1u) / kDsaThreads;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;

  for (uint slot = 0u; slot < p.count; ++slot) {
    const int row = (p.use_selected != 0u) ? selected[slot] : int(slot);
    device const float *kh = k_cache + size_t(row) * kv_width + size_t(kv_head) * size_t(p.hd);
    float dot = 0.0f;
    for (uint i = tid; i < p.hd; i += kDsaThreads) {
      dot += qh[i] * kh[i];
    }
    const float warp_dot = lane_sum(dot);
    if (lane == 0u) {
      warp_buf[warp] = warp_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float logit = ((warp_buf[0] + warp_buf[1]) + (warp_buf[2] + warp_buf[3])) * p.attn_scale;
    const float m_new = fmax(m_run, logit);
    const float alpha = (slot == 0u) ? 0.0f : precise::exp(m_run - m_new);
    const float p_w = precise::exp(logit - m_new);
    l_run = l_run * alpha + p_w;
    device const float *vh = v_cache + size_t(row) * kv_width + size_t(kv_head) * size_t(p.hd);
    for (uint c = 0u; c < chunks && c < 4u; ++c) {
      const uint d = tid + c * kDsaThreads;
      if (d < p.hd) {
        acc[c] = acc[c] * alpha + p_w * vh[d];
      }
    }
    m_run = m_new;
    // Wait until every thread reads `warp_buf` before the next slot overwrites it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv_l = precise::divide(1.0f, l_run);
  for (uint c = 0u; c < chunks && c < 4u; ++c) {
    const uint d = tid + c * kDsaThreads;
    if (d < p.hd) {
      out[size_t(head) * size_t(p.hd) + size_t(d)] = acc[c] * inv_l;
    }
  }
}
