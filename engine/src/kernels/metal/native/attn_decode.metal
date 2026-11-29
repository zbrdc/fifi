// Causal GQA attention over fp16 KV caches on Metal (single-token decode and causal chunk
// prefill). Supports head_dim in {64, 128, 256}, any GQA ratio n_head % n_kv_head == 0, optional
// per-channel sigmoid output gate (from proj), optional per-head zero-value sink logits, optional
// sliding window + ring cache addressing, and FlashDecoding split-KV parallelization across
// threadgroups (`attn_decode_split` + `attn_decode_reduce`).
//
// An invalid device kv_len writes quiet NaN 0x7fc00000 to out without reading KV cache.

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
  uint n_splits;
};

constant constexpr uint kFlagGate = 1u << 0u;
constant constexpr uint kFlagSinks = 1u << 1u;
constant constexpr uint kFlagImmKvLen = 1u << 2u;
constant constexpr uint kQuietNaNBits = 0x7fc00000u;
constant constexpr uint kMaxKvLen = 0x40000000u;
constant constexpr uint kKeyTile = 8u;

static inline bool is_bad_kv_len(constant AttnDecodeParams &p, int kv_len_val) {
  return (kv_len_val < 1) || (uint(kv_len_val) >= kMaxKvLen)
         || (p.ring == 0u && uint(kv_len_val) + p.m - 1u > p.cache_rows);
}

// Accumulates online-softmax statistics (m_max, l_sum, acc) over KV positions [s_start, s_end)
// using 8-key tiled reductions to cut threadgroup barrier and exp() overhead while keeping every
// threadgroup_memory read/write race-free.
static inline void attend_span(device const half *k_cache, device const half *v_cache,
                               constant AttnDecodeParams &p, uint kh, uint tid, uint s_start,
                               uint s_end, float qd, threadgroup float partials[kKeyTile][8],
                               thread float &m_max, thread float &l_sum, thread float &acc) {
  const uint simd_lane = tid & 31u;
  const uint simd_id = tid >> 5u;
  const uint n_simds = p.head_dim >> 5u;
  const size_t kv_stride = size_t(p.n_kv_head) * size_t(p.head_dim);
  const size_t head_off = size_t(kh) * size_t(p.head_dim) + size_t(tid);

  uint pos = s_start;
  for (; pos + kKeyTile <= s_end; pos += kKeyTile) {
    size_t offs[kKeyTile];
    for (uint j = 0u; j < kKeyTile; ++j) {
      const uint p_idx = pos + j;
      const uint cell = (p.ring != 0u) ? (p_idx % p.ring) : p_idx;
      offs[j] = size_t(cell) * kv_stride + head_off;
      const float partial = simd_sum(qd * float(k_cache[offs[j]]));
      if (simd_lane == 0u) {
        partials[j][simd_id] = partial;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc[kKeyTile];
    float bmax = -INFINITY;
    for (uint j = 0u; j < kKeyTile; ++j) {
      float total = 0.0f;
      for (uint i = 0u; i < n_simds; ++i) {
        total += partials[j][i];
      }
      sc[j] = total;
      bmax = max(bmax, total);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float new_max = max(m_max, bmax);
    const float alpha = (m_max == -INFINITY) ? 0.0f : precise::exp(m_max - new_max);
    float tile_acc = acc * alpha;
    float tile_l = l_sum * alpha;
    for (uint j = 0u; j < kKeyTile; ++j) {
      const float w = precise::exp(sc[j] - new_max);
      tile_acc = fma(w, float(v_cache[offs[j]]), tile_acc);
      tile_l += w;
    }
    acc = tile_acc;
    l_sum = tile_l;
    m_max = new_max;
  }

  for (; pos < s_end; ++pos) {
    const uint cell = (p.ring != 0u) ? (pos % p.ring) : pos;
    const size_t kv_off = size_t(cell) * kv_stride + head_off;
    const float partial = simd_sum(qd * float(k_cache[kv_off]));
    if (simd_lane == 0u) {
      partials[0][simd_id] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float score = 0.0f;
    for (uint i = 0u; i < n_simds; ++i) {
      score += partials[0][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float new_max = max(m_max, score);
    const float alpha = (m_max == -INFINITY) ? 0.0f : precise::exp(m_max - new_max);
    const float beta = precise::exp(score - new_max);
    acc = fma(beta, float(v_cache[kv_off]), acc * alpha);
    l_sum = fma(l_sum, alpha, beta);
    m_max = new_max;
  }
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

  const size_t out_off =
      (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.head_dim) + size_t(tid);
  const int kv_len_val = ((p.flags & kFlagImmKvLen) != 0u) ? p.imm_kv_len : kv_len[0];
  if (is_bad_kv_len(p, kv_len_val)) {
    out[out_off] = as_type<float>(kQuietNaNBits);
    return;
  }

  const uint end = uint(kv_len_val) + t;
  const uint start = (p.window != 0u && end > p.window) ? (end - p.window) : 0u;
  const uint group = p.n_head / p.n_kv_head;
  const uint kh = h / group;
  const float qd = q[out_off] * p.scale;

  threadgroup float partials[kKeyTile][8];

  float m_max = ((p.flags & kFlagSinks) != 0u) ? sinks[h] : -INFINITY;
  float l_sum = ((p.flags & kFlagSinks) != 0u) ? 1.0f : 0.0f;
  float acc = 0.0f;

  attend_span(k_cache, v_cache, p, kh, tid, start, end, qd, partials, m_max, l_sum, acc);

  float res = precise::divide(acc, l_sum);
  if ((p.flags & kFlagGate) != 0u) {
    const size_t gate_off = size_t(t) * size_t(p.ld) + size_t(h) * 2u * size_t(p.head_dim)
                            + size_t(p.head_dim) + size_t(tid);
    const float g = proj[gate_off];
    res *= precise::divide(1.0f, 1.0f + precise::exp(-g));
  }
  out[out_off] = res;
}

// Pass 1 of split-KV FlashDecoding: each threadgroup (h, t, s) processes one contiguous KV slice
// and writes [m_part, l_part, o_part[0..head_dim]] into `part`.
kernel void attn_decode_split(device const float *q [[buffer(0)]],
                              device const half *k_cache [[buffer(1)]],
                              device const half *v_cache [[buffer(2)]],
                              device const int *kv_len [[buffer(3)]],
                              device float *part [[buffer(4)]],
                              constant AttnDecodeParams &p [[buffer(5)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
  const uint h = gid.x;
  const uint t = gid.y;
  const uint s = gid.z;
  if (tid >= p.head_dim || h >= p.n_head || t >= p.m || s >= p.n_splits) return;

  const int kv_len_val = ((p.flags & kFlagImmKvLen) != 0u) ? p.imm_kv_len : kv_len[0];
  if (is_bad_kv_len(p, kv_len_val)) return;

  const uint end = uint(kv_len_val) + t;
  const uint start = (p.window != 0u && end > p.window) ? (end - p.window) : 0u;
  const uint span = end - start;
  const uint chunk = (span + p.n_splits - 1u) / p.n_splits;
  const uint s_start = min(start + s * chunk, end);
  const uint s_end = min(s_start + chunk, end);

  const size_t part_stride = size_t(p.head_dim) + 2u;
  const size_t part_base =
      ((size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.n_splits) + size_t(s)) * part_stride;

  if (s_start >= s_end) {
    if (tid == 0u) {
      part[part_base + 0u] = -INFINITY;
      part[part_base + 1u] = 0.0f;
    }
    part[part_base + 2u + size_t(tid)] = 0.0f;
    return;
  }

  const size_t q_off =
      (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.head_dim) + size_t(tid);
  const uint group = p.n_head / p.n_kv_head;
  const uint kh = h / group;
  const float qd = q[q_off] * p.scale;

  threadgroup float partials[kKeyTile][8];

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float acc = 0.0f;

  attend_span(k_cache, v_cache, p, kh, tid, s_start, s_end, qd, partials, m_max, l_sum, acc);

  if (tid == 0u) {
    part[part_base + 0u] = m_max;
    part[part_base + 1u] = l_sum;
  }
  part[part_base + 2u + size_t(tid)] = acc;
}

// Pass 2 of split-KV FlashDecoding: merges the `n_splits` partial accumulators (plus optional
// per-head zero-value sink logit), divides by total softmax denominator, and applies optional gate.
kernel void attn_decode_reduce(device const float *part [[buffer(0)]],
                               device const float *proj [[buffer(1)]],
                               device const int *kv_len [[buffer(2)]],
                               device const float *sinks [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               constant AttnDecodeParams &p [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint2 gid [[threadgroup_position_in_grid]]) {
  const uint h = gid.x;
  const uint t = gid.y;
  if (tid >= p.head_dim || h >= p.n_head || t >= p.m) return;

  const size_t out_off =
      (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.head_dim) + size_t(tid);
  const int kv_len_val = ((p.flags & kFlagImmKvLen) != 0u) ? p.imm_kv_len : kv_len[0];
  if (is_bad_kv_len(p, kv_len_val)) {
    out[out_off] = as_type<float>(kQuietNaNBits);
    return;
  }

  const size_t part_stride = size_t(p.head_dim) + 2u;
  const size_t row_base =
      (size_t(t) * size_t(p.n_head) + size_t(h)) * size_t(p.n_splits) * part_stride;

  const bool has_sinks = (p.flags & kFlagSinks) != 0u;
  float m_max = has_sinks ? sinks[h] : -INFINITY;
  for (uint s = 0u; s < p.n_splits; ++s) {
    const float ms = part[row_base + size_t(s) * part_stride + 0u];
    m_max = max(m_max, ms);
  }

  float l_sum = has_sinks ? precise::exp(sinks[h] - m_max) : 0.0f;
  float acc = 0.0f;
  for (uint s = 0u; s < p.n_splits; ++s) {
    const size_t base = row_base + size_t(s) * part_stride;
    const float ls = part[base + 1u];
    if (ls > 0.0f) {
      const float ms = part[base + 0u];
      const float w = precise::exp(ms - m_max);
      l_sum = fma(ls, w, l_sum);
      acc = fma(part[base + 2u + size_t(tid)], w, acc);
    }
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
