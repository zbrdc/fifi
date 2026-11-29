// Causal GQA attention over fp16 KV caches on Metal (single-token decode and causal chunk
// prefill). Supports head_dim in {64, 128, 256}, any GQA ratio n_head % n_kv_head == 0, optional
// per-channel sigmoid output gate (from proj), optional per-head zero-value sink logits, and
// optional sliding window + ring cache addressing.
//
// One threadgroup of head_dim threads computes one (query_head, token) row via single-pass online
// softmax. An invalid device kv_len writes quiet NaN 0x7fc00000 to out without reading KV cache.

#include <metal_stdlib>
using namespace metal;

struct AttnDecodeParams {
  uint m;
  uint n_head;
  uint n_kv_head;
  uint head_dim;
  uint ld;
  uint cache_rows;
  uint window;
  uint ring;
  uint flags; // bit 0: has_gate, bit 1: has_sinks, bit 2: imm_kv_len
  float scale;
  int imm_kv_len;
  uint _pad1;
};

constant constexpr uint kFlagGate = 1u << 0u;
constant constexpr uint kFlagSinks = 1u << 1u;
constant constexpr uint kFlagImmKvLen = 1u << 2u;
constant constexpr uint kQuietNaNBits = 0x7fc00000u;
constant constexpr uint kMaxKvLen = 0x40000000u;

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
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

kernel void attn_decode(device const float *q [[buffer(0)]],
                        device const float *proj [[buffer(1)]],
                        device const half *k_cache [[buffer(2)]],
                        device const half *v_cache [[buffer(3)]],
                        device const int *kv_len [[buffer(4)]],
                        device const float *sinks [[buffer(5)]],
                        device float *out [[buffer(6)]],
                        constant AttnDecodeParams &p [[buffer(7)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 gid [[threadgroup_position_in_grid]]) {
  const uint h = gid.x;
  const uint t = gid.y;
  if (tid >= p.head_dim || h >= p.n_head || t >= p.m) return;

  const size_t out_off = (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.head_dim) + size_t(tid);
  const int kv_len_val = ((p.flags & kFlagImmKvLen) != 0u) ? p.imm_kv_len : kv_len[0];
  const bool bad_len = (kv_len_val < 1) || (uint(kv_len_val) >= kMaxKvLen)
                       || (p.ring == 0u && uint(kv_len_val) + p.m - 1u > p.cache_rows);
  if (bad_len) {
    out[out_off] = as_type<float>(kQuietNaNBits);
    return;
  }

  const uint end = uint(kv_len_val) + t;
  const uint start = (p.window != 0u && end > p.window) ? (end - p.window) : 0u;
  const uint group = p.n_head / p.n_kv_head;
  const uint kh = h / group;
  const float qd = q[out_off] * p.scale;

  threadgroup float partials[8];

  float m_max = ((p.flags & kFlagSinks) != 0u) ? sinks[h] : -INFINITY;
  float l_sum = ((p.flags & kFlagSinks) != 0u) ? 1.0f : 0.0f;
  float acc = 0.0f;

  for (uint pos = start; pos < end; ++pos) {
    const uint cell = (p.ring != 0u) ? (pos % p.ring) : pos;
    const size_t kv_off =
        (size_t(cell) * size_t(p.n_kv_head) + size_t(kh)) * size_t(p.head_dim) + size_t(tid);
    const float score = block_reduce_sum(qd * float(k_cache[kv_off]), tid, p.head_dim, partials);
    const float new_max = max(m_max, score);
    const float alpha = (m_max == -INFINITY) ? 0.0f : precise::exp(m_max - new_max);
    const float beta = precise::exp(score - new_max);
    acc = fma(beta, float(v_cache[kv_off]), acc * alpha);
    l_sum = fma(l_sum, alpha, beta);
    m_max = new_max;
  }

  float res = precise::divide(acc, l_sum);
  if ((p.flags & kFlagGate) != 0u) {
    const size_t gate_off = size_t(t) * size_t(p.ld) + size_t(h) * 2u * size_t(p.head_dim)
                            + size_t(p.head_dim) + size_t(tid);
    const float g = proj[gate_off];
    res *= precise::divide(1.0f, 1.0f + precise::exp(-g));
  }
  out[out_off] = res;
}
