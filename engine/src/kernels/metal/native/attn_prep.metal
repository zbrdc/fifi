// Rotary attention preparation on Metal: per-head optional RMSNorm of Q and K, NEOX half-split
// RoPE over the first n_rot dimensions at device position (*pos + t), f32 Q output, and fp16 K/V
// cache append (linear Position or Ring slot mode).
//
// Supports head_dim in {64, 128, 256}, gated ([q | gate]) or ungated ([q]) projections, optional
// Q/K RMSNorm weights, and optional YaRN inv_freq table.
//
// An out-of-range device position ORs mask 4 into status, writes quiet NaN to Q, and writes no
// KV cache rows.

#include <metal_stdlib>
using namespace metal;

struct AttnPrepParams {
  uint m;
  uint n_head;
  uint n_kv_head;
  uint head_dim;
  uint n_rot;
  uint ld;
  uint rows;
  uint ring;
  uint flags; // bit 0: has_gate, bit 1: has_q_norm, bit 2: has_k_norm, bit 3: has_inv_freq, bit 4: imm_pos
  float eps;
  float rope_base;
  int imm_pos;
};

constant constexpr uint kFlagGate = 1u << 0u;
constant constexpr uint kFlagQNorm = 1u << 1u;
constant constexpr uint kFlagKNorm = 1u << 2u;
constant constexpr uint kFlagInvFreq = 1u << 3u;
constant constexpr uint kFlagImmPos = 1u << 4u;
constant constexpr uint kStatusInvalidStepState = 4u;
constant constexpr uint kQuietNaNBits = 0x7fc00000u;
constant constexpr uint kMaxPos = 0x40000000u;

static inline float block_reduce_sum(float val, uint tid, uint threads, threadgroup float *partials) {
  const uint simd_lane = tid & 31u;
  const uint simd_id = tid >> 5u;
  const uint n_simds = threads >> 5u;
  val = simd_sum(val);
  if (simd_lane == 0u) {
    partials[simd_id] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0u; i < n_simds; ++i) {
    total += partials[i];
  }
  return total;
}

kernel void attn_prep(device const float *proj [[buffer(0)]],
                      device const float *q_norm [[buffer(1)]],
                      device const float *k_norm [[buffer(2)]],
                      device const float *inv_freq [[buffer(3)]],
                      device const int *pos [[buffer(4)]],
                      device half *k_cache [[buffer(5)]],
                      device half *v_cache [[buffer(6)]],
                      device float *q_out [[buffer(7)]],
                      device atomic_uint *status [[buffer(8)]],
                      constant AttnPrepParams &p [[buffer(9)]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint2 gid [[threadgroup_position_in_grid]]) {
  const uint head_slot = gid.x;
  const uint t = gid.y;
  if (tid >= p.head_dim || t >= p.m) return;

  const int p0 = ((p.flags & kFlagImmPos) != 0u) ? p.imm_pos : pos[0];
  const bool bad_pos =
      (p0 < 0) || (p.ring == 0u ? (uint(p0) + p.m > p.rows) : (uint(p0) >= kMaxPos));
  if (bad_pos) {
    if ((p.flags & kFlagImmPos) == 0u && head_slot == 0u && t == 0u && tid == 0u) {
      atomic_fetch_or_explicit(status, kStatusInvalidStepState, memory_order_relaxed);
    }
    if (head_slot < p.n_head) {
      const size_t q_off = (size_t(t) * size_t(p.n_head) + size_t(head_slot)) * size_t(p.head_dim);
      q_out[q_off + tid] = as_type<float>(kQuietNaNBits);
    }
    return;
  }

  const uint pos_t = uint(p0) + t;
  const uint cache_row = (p.ring != 0u) ? (pos_t % p.ring) : pos_t;
  const uint q_stride = ((p.flags & kFlagGate) != 0u) ? (2u * p.head_dim) : p.head_dim;
  const size_t row_base = size_t(t) * size_t(p.ld);

  // V head: straight copy to fp16 cache without norm or RoPE.
  if (head_slot >= p.n_head + p.n_kv_head) {
    const uint vh = head_slot - p.n_head - p.n_kv_head;
    if (vh >= p.n_kv_head) return;
    const size_t src = row_base + size_t(p.n_head) * size_t(q_stride)
                       + size_t(p.n_kv_head + vh) * size_t(p.head_dim) + size_t(tid);
    const size_t dst =
        (size_t(cache_row) * size_t(p.n_kv_head) + size_t(vh)) * size_t(p.head_dim) + size_t(tid);
    v_cache[dst] = half(proj[src]);
    return;
  }

  threadgroup float sh[256];
  threadgroup float partials[8];

  const bool is_q = head_slot < p.n_head;
  const uint h = is_q ? head_slot : (head_slot - p.n_head);
  const size_t src = is_q
                         ? (row_base + size_t(h) * size_t(q_stride) + size_t(tid))
                         : (row_base + size_t(p.n_head) * size_t(q_stride)
                            + size_t(h) * size_t(p.head_dim) + size_t(tid));
  float val = proj[src];

  const bool do_norm = is_q ? ((p.flags & kFlagQNorm) != 0u) : ((p.flags & kFlagKNorm) != 0u);
  if (do_norm) {
    const float sum_sq = block_reduce_sum(val * val, tid, p.head_dim, partials);
    const float inv_rms = precise::rsqrt(precise::divide(sum_sq, float(p.head_dim)) + p.eps);
    const float w = is_q ? q_norm[tid] : k_norm[tid];
    val = val * inv_rms * w;
  }

  sh[tid] = val;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_rot = p.n_rot >> 1u;
  float out_val = val;
  if (tid < p.n_rot) {
    const bool first_half = tid < half_rot;
    const uint pair = first_half ? tid : (tid - half_rot);
    const float freq = ((p.flags & kFlagInvFreq) != 0u)
                           ? inv_freq[pair]
                           : precise::exp(-precise::divide(float(2u * pair), float(p.n_rot))
                                          * precise::log(p.rope_base));
    // Two-float product + Cody-Waite mod 2*pi preserves phase precision at 512K/1M without fp64.
    const float p_f = float(pos_t);
    const float hi = p_f * freq;
    const float lo = fma(p_f, freq, -hi);
    const float k = rint(hi * 0.15915494309189535f);
    const float theta = fma(-k, -1.7484556e-7f, fma(-k, 6.2831854820251465f, hi) + lo);
    const float c = precise::cos(theta);
    const float s = precise::sin(theta);
    const float x0 = sh[pair];
    const float x1 = sh[pair + half_rot];
    out_val = first_half ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
  }

  if (is_q) {
    const size_t dst =
        (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.head_dim) + size_t(tid);
    q_out[dst] = out_val;
  } else {
    const size_t dst =
        (size_t(cache_row) * size_t(p.n_kv_head) + size_t(h)) * size_t(p.head_dim) + size_t(tid);
    k_cache[dst] = half(out_val);
  }
}
