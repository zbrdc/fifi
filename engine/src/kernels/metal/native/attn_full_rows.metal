// Non-causal full-row GQA attention over f32 Q and f16 K/V rows (matching Metal attn_prep linear
// layout) with an optional sigmoid output gate.
//
// Each SIMD group (32 threads) handles one (q_row, q_head) pair using an online FP32 softmax
// accumulator. Every thread holds head_dim / 32 (strided by 32) lanes of Q and the output
// accumulator in registers, so zero threadgroup memory is required.

#include <metal_stdlib>
using namespace metal;

constant uint kFlagGate = 1u << 0;

struct AttnFullRowsParams {
  uint m;
  uint n_head;
  uint n_kv_head;
  uint head_dim;
  uint q_off;
  uint gate_off;
  uint gate_step;
  uint k_off;
  uint v_off;
  uint out_off;
  uint ld_q;
  uint ld_gate;
  uint ld_k;
  uint ld_v;
  uint ld_out;
  uint flags;
  float scale;
  uint pad0;
  uint pad1;
  uint pad2;
};

static inline float attn_sigmoid(float x) {
  return 1.0f / (1.0f + precise::exp(-x));
}

kernel void attn_full_rows(
    device const float* q_buf [[buffer(0)]],
    device const float* gate_buf [[buffer(1)]],
    device const half* k_buf [[buffer(2)]],
    device const half* v_buf [[buffer(3)]],
    device float* out_buf [[buffer(4)]],
    constant AttnFullRowsParams& p [[buffer(5)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_per_tg [[simdgroups_per_threadgroup]]) {
  const uint pair = tg_id * simd_per_tg + simd_id;
  const uint total_pairs = p.m * p.n_head;
  if (pair >= total_pairs) {
    return;
  }

  const uint q_row = pair / p.n_head;
  const uint q_head = pair % p.n_head;
  const uint gqa_group = p.n_head / p.n_kv_head;
  const uint kv_head = q_head / gqa_group;
  const uint d = p.head_dim;

  device const float* q_ptr =
      q_buf + size_t(q_row) * size_t(p.ld_q) + size_t(p.q_off) + size_t(q_head) * size_t(d);
  device float* o_ptr =
      out_buf + size_t(q_row) * size_t(p.ld_out) + size_t(p.out_off) + size_t(q_head) * size_t(d);

  // Supports head_dim <= 256 (up to 8 lanes per thread in a 32-lane SIMD group).
  constexpr uint kMaxPerLane = 8u;
  float q_reg[kMaxPerLane];
  float acc[kMaxPerLane];
  uint n_elem = 0u;
  for (uint col = simd_lane; col < d; col += 32u) {
    q_reg[n_elem] = q_ptr[col] * p.scale;
    acc[n_elem] = 0.0f;
    n_elem++;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (uint key_row = 0u; key_row < p.m; ++key_row) {
    device const half* k_ptr =
        k_buf + size_t(key_row) * size_t(p.ld_k) + size_t(p.k_off) + size_t(kv_head) * size_t(d);
    device const half* v_ptr =
        v_buf + size_t(key_row) * size_t(p.ld_v) + size_t(p.v_off) + size_t(kv_head) * size_t(d);

    float partial = 0.0f;
    uint e = 0u;
    for (uint col = simd_lane; col < d; col += 32u) {
      partial = fma(q_reg[e], float(k_ptr[col]), partial);
      e++;
    }
    const float score = simd_sum(partial);
    const float m_new = max(m_i, score);
    const float alpha = (m_i == -INFINITY) ? 0.0f : precise::exp(m_i - m_new);
    const float weight = precise::exp(score - m_new);

    l_i = l_i * alpha + weight;
    e = 0u;
    for (uint col = simd_lane; col < d; col += 32u) {
      acc[e] = fma(weight, float(v_ptr[col]), acc[e] * alpha);
      e++;
    }
    m_i = m_new;
  }

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  const bool has_gate = (p.flags & kFlagGate) != 0u;
  device const float* g_ptr = nullptr;
  if (has_gate) {
    g_ptr = gate_buf + size_t(q_row) * size_t(p.ld_gate) + size_t(p.gate_off) +
            size_t(q_head) * size_t(p.gate_step);
  }

  uint e = 0u;
  for (uint col = simd_lane; col < d; col += 32u) {
    float val = acc[e] * inv_l;
    if (has_gate) {
      val *= attn_sigmoid(g_ptr[col]);
    }
    o_ptr[col] = val;
    e++;
  }
}
